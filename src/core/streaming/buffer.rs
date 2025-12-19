//! 流式音频缓冲区
//!
//! 实现高性能的流式音频缓冲区管理

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, AtomicU64, Ordering};
use std::time::{Duration, Instant};
use tokio::sync::Mutex;
use tracing::{debug, info, warn, error};

use crate::infrastructure::error::{Result, FunASRError};

/// 缓冲区配置
#[derive(Debug, Clone)]
pub struct BufferConfig {
    /// 缓冲区大小（样本数）
    pub buffer_size: usize,
    /// 最小可用空间（样本数）
    pub min_available: usize,
    /// 最大可写空间（样本数）
    pub max_writable: usize,
    /// 水位线阈值（0.0-1.0）
    pub watermark_low: f64,
    /// 高水位线阈值（0.0-1.0）
    pub watermark_high: f64,
    /// 缓冲区超时时间
    pub timeout_ms: u64,
    /// 是否启用预填充
    pub enable_prefill: bool,
    /// 预填充大小（样本数）
    pub prefill_size: usize,
}

impl Default for BufferConfig {
    fn default() -> Self {
        Self {
            buffer_size: 32768,  // 2秒 @ 16kHz
            min_available: 4096,  // 0.25秒
            max_writable: 8192,   // 0.5秒
            watermark_low: 0.25,
            watermark_high: 0.75,
            timeout_ms: 5000,
            enable_prefill: true,
            prefill_size: 16384, // 1秒
        }
    }
}

/// 缓冲区统计信息
#[derive(Debug, Clone, Default)]
pub struct BufferStats {
    /// 总写入样本数
    pub total_written: u64,
    /// 总读取样本数
    pub total_read: u64,
    /// 当前缓冲区占用率
    pub occupancy_rate: f64,
    /// 缓冲区溢出次数
    pub overflow_count: u64,
    /// 缓冲区下溢次数
    pub underflow_count: u64,
    /// 平均写入延迟（微秒）
    pub avg_write_latency_us: f64,
    /// 平均读取延迟（微秒）
    pub avg_read_latency_us: f64,
    /// 最大延迟（微秒）
    pub max_latency_us: u64,
}

/// 流式缓冲区
#[derive(Debug)]
pub struct StreamBuffer {
    /// 配置
    config: BufferConfig,
    /// 内部缓冲区
    buffer: Arc<Mutex<VecDeque<f32>>>,
    /// 写入位置
    write_pos: AtomicUsize,
    /// 读取位置
    read_pos: AtomicUsize,
    /// 可用样本数
    available: AtomicUsize,
    /// 统计信息
    stats: Arc<Mutex<BufferStats>>,
    /// 最后写入时间
    last_write: Arc<Mutex<Option<Instant>>>,
    /// 最后读取时间
    last_read: Arc<Mutex<Option<Instant>>>,
    /// 缓冲区状态
    state: Arc<Mutex<BufferState>>,
}

/// 缓冲区状态
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BufferState {
    Empty,
    Normal,
    Full,
    Overflow,
    Underflow,
}

impl StreamBuffer {
    /// 创建新的流式缓冲区
    pub fn new(config: BufferConfig) -> Result<Self> {
        let mut buffer = Self {
            config: config.clone(),
            buffer: Arc::new(Mutex::new(VecDeque::with_capacity(config.buffer_size))),
            write_pos: AtomicUsize::new(0),
            read_pos: AtomicUsize::new(0),
            available: AtomicUsize::new(0),
            stats: Arc::new(Mutex::new(BufferStats::default())),
            last_write: Arc::new(Mutex::new(None)),
            last_read: Arc::new(Mutex::new(None)),
            state: Arc::new(Mutex::new(BufferState::Empty)),
        };

        // 预填充缓冲区
        if config.enable_prefill {
            buffer.prefill_silence()?;
        }

        info!("Created stream buffer with {} samples capacity", config.buffer_size);
        Ok(buffer)
    }

    /// 写入音频数据
    pub async fn write(&self, data: &[f32]) -> Result<usize> {
        let start_time = Instant::now();
        let mut remaining_data = data;

        loop {
            let mut buffer_guard = self.buffer.lock().await;
            let current_size = buffer_guard.len();

            // 检查是否有足够空间
            let available_space = self.config.buffer_size - current_size;
            let writable = available_space.min(remaining_data.len());

            if writable == 0 {
                drop(buffer_guard);
                self.handle_overflow().await?;
                continue; // 重试写入
            }

            // 写入数据
            let data_to_write = &remaining_data[..writable];
            buffer_guard.extend(data_to_write.iter().copied());
            drop(buffer_guard);

            // 更新状态
            self.update_write_stats(writable, start_time.elapsed()).await;

            debug!("Written {} samples to stream buffer", writable);

            // 如果还有数据未写入，继续处理
            if writable < remaining_data.len() {
                remaining_data = &remaining_data[writable..];
                continue;
            }

            return Ok(writable);
        }
    }

    /// 读取音频数据
    pub async fn read(&self, max_samples: usize) -> Result<Vec<f32>> {
        let start_time = Instant::now();

        let mut buffer_guard = self.buffer.lock().await;
        let current_size = buffer_guard.len();

        let readable = current_size.min(max_samples);

        if readable == 0 {
            drop(buffer_guard);
            self.handle_underflow().await?;
            return Ok(Vec::new()); // 返回空数据
        }

        // 读取数据
        let result: Vec<f32> = buffer_guard.drain(..readable).collect();
        drop(buffer_guard);

        // 更新状态
        self.update_read_stats(readable, start_time.elapsed()).await;

        debug!("Read {} samples from stream buffer", readable);
        Ok(result)
    }

    /// 非阻塞读取
    pub async fn try_read(&self, max_samples: usize) -> Result<Option<Vec<f32>>> {
        let mut buffer_guard = self.buffer.lock().await;
        let current_size = buffer_guard.len();

        if current_size == 0 {
            return Ok(None);
        }

        let readable = current_size.min(max_samples);
        let result: Vec<f32> = buffer_guard.drain(..readable).collect();
        drop(buffer_guard);

        self.update_read_stats(readable, Duration::from_millis(0)).await;
        Ok(Some(result))
    }

    /// 获取可用样本数
    pub fn available(&self) -> usize {
        self.available.load(Ordering::Relaxed)
    }

    /// 获取缓冲区占用率
    pub async fn occupancy_rate(&self) -> f64 {
        let buffer_guard = self.buffer.lock().await;
        buffer_guard.len() as f64 / self.config.buffer_size as f64
    }

    /// 检查是否可写
    pub async fn can_write(&self, required_samples: usize) -> bool {
        let buffer_guard = self.buffer.lock().await;
        let available_space = self.config.buffer_size - buffer_guard.len();
        available_space >= required_samples
    }

    /// 检查是否可读
    pub async fn can_read(&self, min_samples: usize) -> bool {
        let buffer_guard = self.buffer.lock().await;
        buffer_guard.len() >= min_samples
    }

    /// 等待可写
    pub async fn wait_writable(&self, required_samples: usize) -> Result<()> {
        let timeout = Duration::from_millis(self.config.timeout_ms);
        let start = Instant::now();

        while start.elapsed() < timeout {
            if self.can_write(required_samples).await {
                return Ok(());
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }

        Err(FunASRError::AudioError("Timeout waiting for writable buffer".to_string()))
    }

    /// 等待可读
    pub async fn wait_readable(&self, min_samples: usize) -> Result<()> {
        let timeout = Duration::from_millis(self.config.timeout_ms);
        let start = Instant::now();

        while start.elapsed() < timeout {
            if self.can_read(min_samples).await {
                return Ok(());
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }

        Err(FunASRError::AudioError("Timeout waiting for readable buffer".to_string()))
    }

    /// 清空缓冲区
    pub async fn clear(&self) -> Result<()> {
        let mut buffer_guard = self.buffer.lock().await;
        buffer_guard.clear();
        drop(buffer_guard);

        self.available.store(0, Ordering::Relaxed);
        self.update_state(BufferState::Empty).await;

        debug!("Stream buffer cleared");
        Ok(())
    }

    /// 预填充静音数据
    fn prefill_silence(&self) -> Result<()> {
        let silence_data = vec![0.0f32; self.config.prefill_size];
        let mut buffer_guard = self.buffer.blocking_lock();
        buffer_guard.extend(silence_data);
        self.available.store(buffer_guard.len(), Ordering::Relaxed);
        drop(buffer_guard);

        info!("Prefilled buffer with {} silence samples", self.config.prefill_size);
        Ok(())
    }

    /// 更新写入统计
    async fn update_write_stats(&self, written: usize, latency: Duration) {
        let mut stats = self.stats.lock().await;

        stats.total_written += written as u64;
        stats.avg_write_latency_us = (stats.avg_write_latency_us + latency.as_micros() as f64) / 2.0;

        let current_max = stats.max_latency_us as f64;
        let new_max = latency.as_micros() as f64;
        stats.max_latency_us = if new_max > current_max {
            latency.as_micros() as u64
        } else {
            stats.max_latency_us
        };

        // 更新最后写入时间
        *self.last_write.lock().await = Some(Instant::now());

        // 更新可用样本数
        self.available.fetch_add(written, Ordering::Relaxed);

        // 更新缓冲区状态
        let current_size = {
            let buffer_guard = self.buffer.lock().await;
            buffer_guard.len()
        };
        self.update_state_based_on_size(current_size).await;
    }

    /// 更新读取统计
    async fn update_read_stats(&self, read: usize, latency: Duration) {
        let mut stats = self.stats.lock().await;

        stats.total_read += read as u64;
        stats.avg_read_latency_us = (stats.avg_read_latency_us + latency.as_micros() as f64) / 2.0;

        let current_max = stats.max_latency_us as f64;
        let new_max = latency.as_micros() as f64;
        stats.max_latency_us = if new_max > current_max {
            latency.as_micros() as u64
        } else {
            stats.max_latency_us
        };

        // 更新最后读取时间
        *self.last_read.lock().await = Some(Instant::now());

        // 更新可用样本数
        let prev_available = self.available.fetch_sub(read, Ordering::Relaxed);

        // 更新缓冲区状态
        if prev_available == read {
            self.update_state(BufferState::Empty).await;
        } else {
            let new_size = prev_available - read;
            self.update_state_based_on_size(new_size).await;
        }
    }

    /// 更新缓冲区状态
    async fn update_state(&self, new_state: BufferState) {
        let mut state_guard = self.state.lock().await;
        *state_guard = new_state;
    }

    /// 基于大小更新缓冲区状态
    async fn update_state_based_on_size(&self, size: usize) {
        let occupancy_rate = size as f64 / self.config.buffer_size as f64;
        let new_state = if occupancy_rate == 0.0 {
            BufferState::Empty
        } else if occupancy_rate >= self.config.watermark_high {
            BufferState::Full
        } else if occupancy_rate <= self.config.watermark_low {
            BufferState::Underflow
        } else {
            BufferState::Normal
        };

        self.update_state(new_state).await;
    }

    /// 处理缓冲区溢出
    async fn handle_overflow(&self) -> Result<()> {
        warn!("Stream buffer overflow detected");

        let mut stats = self.stats.lock().await;
        stats.overflow_count += 1;

        // 策待一些空间可用
        tokio::time::sleep(Duration::from_millis(100)).await;
        Ok(())
    }

    /// 处理缓冲区下溢
    async fn handle_underflow(&self) -> Result<()> {
        warn!("Stream buffer underflow detected");

        let mut stats = self.stats.lock().await;
        stats.underflow_count += 1;

        // 等待一些数据可用
        tokio::time::sleep(Duration::from_millis(50)).await;
        Ok(())
    }

    /// 获取统计信息
    pub async fn get_stats(&self) -> BufferStats {
        let mut stats = self.stats.lock().await;
        stats.occupancy_rate = self.occupancy_rate().await;
        stats.clone()
    }

    /// 重置统计信息
    pub async fn reset_stats(&self) {
        *self.stats.lock().await = BufferStats::default();
    }

    /// 获取缓冲区状态
    pub async fn get_state(&self) -> BufferState {
        *self.state.lock().await
    }

    /// 获取配置
    pub fn get_config(&self) -> &BufferConfig {
        &self.config
    }

    /// 检查缓冲区健康状态
    pub async fn health_check(&self) -> Result<BufferHealth> {
        let stats = self.get_stats().await;
        let state = self.get_state().await;
        let config = self.get_config();

        let mut health = BufferHealth::default();

        // 检查错误率
        let total_operations = stats.total_written + stats.total_read;
        if total_operations > 0 {
            health.error_rate = (stats.overflow_count + stats.underflow_count) as f64 / total_operations as f64;
        }

        // 检查延迟
        health.avg_latency = (stats.avg_write_latency_us + stats.avg_read_latency_us) / 2.0;

        // 检查吞吐量
        let elapsed_since_last_write = {
            match *self.last_write.lock().await {
                Some(time) => time.elapsed().as_secs_f64(),
                None => f64::MAX,
            }
        };
        let elapsed_since_last_read = {
            match *self.last_read.lock().await {
                Some(time) => time.elapsed().as_secs_f64(),
                None => f64::MAX,
            }
        };
        health.last_activity = elapsed_since_last_write.min(elapsed_since_last_read);

        // 计算总体健康分数
        health.health_score = calculate_health_score(&health, config);

        Ok(health)
    }
}

/// 缓冲区健康状态
#[derive(Debug, Clone, Default)]
pub struct BufferHealth {
    /// 错误率（0.0-1.0）
    pub error_rate: f64,
    /// 平均延迟（微秒）
    pub avg_latency: f64,
    /// 距离上次活动时间（秒）
    pub last_activity: f64,
    /// 健康分数（0.0-1.0）
    pub health_score: f64,
}

/// 计算健康分数
fn calculate_health_score(health: &BufferHealth, config: &BufferConfig) -> f64 {
    let error_score = (1.0 - health.error_rate).clamp(0.0, 1.0);
    let latency_score = (1.0 - health.avg_latency / 10000.0).clamp(0.0, 1.0); // 10ms为满分
    let activity_score = if health.last_activity < 1.0 {
        1.0
    } else if health.last_activity < config.timeout_ms as f64 / 1000.0 {
        0.5
    } else {
        0.0
    };

    (error_score * 0.5 + latency_score * 0.3 + activity_score * 0.2).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_buffer_creation() {
        let config = BufferConfig::default();
        let buffer = StreamBuffer::new(config).unwrap();

        assert_eq!(buffer.available(), 16384); // 预填充大小
        assert_eq!(buffer.get_config().buffer_size, 32768);
    }

    #[tokio::test]
    async fn test_write_read() {
        let config = BufferConfig {
            enable_prefill: false,
            ..Default::default()
        };
        let buffer = StreamBuffer::new(config).unwrap();

        // 写入数据
        let data = vec![1.0f32; 1000];
        let written = buffer.write(&data).await.unwrap();
        assert_eq!(written, 1000);
        assert_eq!(buffer.available(), 1000);

        // 读取数据
        let read_data = buffer.read(500).await.unwrap();
        assert_eq!(read_data.len(), 500);
        assert_eq!(read_data, &data[..500]);

        // 剩余数据
        assert_eq!(buffer.available(), 500);
    }

    #[tokio::test]
    async fn test_buffer_health() {
        let buffer = StreamBuffer::new(BufferConfig::default()).unwrap();
        let health = buffer.health_check().await.unwrap();

        assert!(health.health_score > 0.5); // 预填充应该保持健康
        assert_eq!(health.error_rate, 0.0);
    }
}