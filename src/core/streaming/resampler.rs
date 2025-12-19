//! 流式重采样器
//!
//! 实现实时流式音频重采样，支持连续音频流的在线重采样

use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, oneshot, Mutex};
use tracing::{debug, info, warn, error};

use crate::core::streaming::buffer::{StreamBuffer, BufferConfig};
use crate::services::{ResamplingConfig, ResamplingStrategy};
use crate::services::resampler::Resampler;
use crate::infrastructure::error::{Result, FunASRError};

/// 流式重采样器配置
#[derive(Debug, Clone)]
pub struct StreamConfig {
    /// 输入采样率
    pub input_rate: u32,
    /// 输出采样率
    pub output_rate: u32,
    /// 重采样策略
    pub strategy: ResamplingStrategy,
    /// 缓冲区配置
    pub buffer_config: BufferConfig,
    /// 块大小（样本数）
    pub chunk_size: usize,
    /// 是否启用自适应块大小
    pub enable_adaptive_chunk_size: bool,
    /// 最小块大小
    pub min_chunk_size: usize,
    /// 最大块大小
    pub max_chunk_size: usize,
    /// 目标延迟（毫秒）
    pub target_latency_ms: f64,
    /// 启用延迟补偿
    pub enable_delay_compensation: bool,
}

impl Default for StreamConfig {
    fn default() -> Self {
        Self {
            input_rate: 16000,
            output_rate: 44100,
            strategy: ResamplingStrategy::Balanced,
            buffer_config: BufferConfig::default(),
            chunk_size: 1024,
            enable_adaptive_chunk_size: true,
            min_chunk_size: 256,
            max_chunk_size: 4096,
            target_latency_ms: 10.0,
            enable_delay_compensation: true,
        }
    }
}

/// 流式重采样统计信息
#[derive(Debug, Clone, Default)]
pub struct StreamStats {
    /// 总处理样本数
    pub total_samples_processed: u64,
    /// 总处理时间（毫秒）
    pub total_processing_time_ms: f64,
    /// 平均延迟（毫秒）
    pub avg_latency_ms: f64,
    /// 最大延迟（毫秒）
    pub max_latency_ms: f64,
    /// 实时比率（处理时间/实时时间）
    pub real_time_ratio: f64,
    /// 缓冲区溢出次数
    pub buffer_overflows: u64,
    /// 缓冲区下溢次数
    pub buffer_underflows: u64,
    /// 重采样质量评分
    pub quality_score: f64,
}

/// 流式重采样器
#[derive(Debug)]
pub struct StreamingResampler {
    /// 配置
    config: StreamConfig,
    /// 输入缓冲区
    input_buffer: Arc<StreamBuffer>,
    /// 输出缓冲区
    output_buffer: Arc<StreamBuffer>,
    /// 重采样器实例
    resampler: crate::services::resampler::RubatoResampler,
    /// 统计信息
    stats: Arc<Mutex<StreamStats>>,
    /// 控制通道
    control_tx: mpsc::UnboundedSender<ControlMessage>,
    /// 是否运行
    is_running: Arc<Mutex<bool>>,
}

/// 控制消息
#[derive(Debug)]
enum ControlMessage {
    /// 更新配置
    UpdateConfig(StreamConfig),
    /// 重置状态
    Reset,
    /// 停止处理
    Stop,
    /// 获取状态
    GetStatus(oneshot::Sender<StreamStatus>),
}

/// 流状态
#[derive(Debug, Clone)]
pub struct StreamStatus {
    /// 是否正在运行
    pub is_running: bool,
    /// 输入缓冲区状态
    pub input_buffer_stats: crate::core::streaming::buffer::BufferStats,
    /// 输出缓冲区状态
    pub output_buffer_stats: crate::core::streaming::buffer::BufferStats,
    /// 重采样统计
    pub resampler_stats: StreamStats,
}

impl StreamingResampler {
    /// 创建新的流式重采样器
    pub fn new(config: StreamConfig) -> Result<Self> {
        // 验证配置
        Self::validate_config(&config)?;

        // 创建缓冲区
        let input_buffer = Arc::new(StreamBuffer::new(config.buffer_config.clone())?);
        let output_buffer = Arc::new(StreamBuffer::new(config.buffer_config.clone())?);

        // 创建重采样器
        let resampler_config = ResamplingConfig {
            strategy: config.strategy,
            chunk_size: Some(config.chunk_size),
            ..Default::default()
        };
        let resampler = crate::services::resampler::RubatoResampler::new(resampler_config)?;

        let (control_tx, control_rx) = mpsc::unbounded_channel();

        let stream = Self {
            config,
            input_buffer,
            output_buffer,
            resampler,
            stats: Arc::new(Mutex::new(StreamStats::default())),
            control_tx,
            is_running: Arc::new(Mutex::new(false)),
        };

        // 启动控制消息处理
        stream.start_control_handler(control_rx);

        info!("Created streaming resampler: {}Hz -> {}Hz",
              stream.config.input_rate, stream.config.output_rate);

        Ok(stream)
    }

    /// 开始流式处理
    pub async fn start(&self) -> Result<()> {
        let mut is_running = self.is_running.lock().await;
        if *is_running {
            return Ok(());
        }
        *is_running = true;
        drop(is_running);

        info!("Starting streaming resampler");
        self.start_processing_loop().await
    }

    /// 停止流式处理
    pub async fn stop(&self) -> Result<()> {
        let mut is_running = self.is_running.lock().await;
        if !*is_running {
            return Ok(());
        }
        *is_running = false;
        drop(is_running);

        info!("Stopping streaming resampler");

        // 发送停止消息
        self.control_tx.send(ControlMessage::Stop).map_err(|_| {
            FunASRError::ServiceError("Failed to send stop message".to_string())
        })?;

        Ok(())
    }

    /// 写入输入音频数据
    pub async fn write_input(&self, data: &[f32]) -> Result<usize> {
        let start_time = Instant::now();

        // 等待缓冲区有足够空间
        self.input_buffer.wait_writable(data.len()).await?;

        let written = self.input_buffer.write(data).await?;
        let latency = start_time.elapsed().as_millis() as f64;

        // 更新延迟统计
        self.update_latency_stats(latency).await;

        debug!("Written {} input samples (latency: {:.2}ms)", written, latency);
        Ok(written)
    }

    /// 读取输出音频数据
    pub async fn read_output(&self, max_samples: usize) -> Result<Vec<f32>> {
        let start_time = Instant::now();

        // 等待缓冲区有足够数据
        self.output_buffer.wait_readable(max_samples.min(1024)).await?;

        let result = self.output_buffer.read(max_samples).await?;
        let latency = start_time.elapsed().as_millis() as f64;

        // 更新延迟统计
        self.update_latency_stats(latency).await;

        debug!("Read {} output samples (latency: {:.2}ms)", result.len(), latency);
        Ok(result)
    }

    /// 非阻塞读取输出
    pub async fn try_read_output(&self, max_samples: usize) -> Result<Option<Vec<f32>>> {
        let result = self.output_buffer.try_read(max_samples).await?;
        Ok(result)
    }

    /// 更新配置
    pub async fn update_config(&mut self, new_config: StreamConfig) -> Result<()> {
        Self::validate_config(&new_config)?;

        // 发送配置更新消息
        self.control_tx.send(ControlMessage::UpdateConfig(new_config.clone())).map_err(|_| {
            FunASRError::ServiceError("Failed to send config update message".to_string())
        })?;

        self.config = new_config;

        info!("Stream resampler config updated");
        Ok(())
    }

    /// 重置状态
    pub async fn reset(&self) -> Result<()> {
        self.input_buffer.clear().await?;
        self.output_buffer.clear().await?;

        // 重置统计
        let mut stats = self.stats.lock().await;
        *stats = StreamStats::default();

        // 发送重置消息
        self.control_tx.send(ControlMessage::Reset).map_err(|_| {
            FunASRError::ServiceError("Failed to send reset message".to_string())
        })?;

        info!("Stream resampler reset");
        Ok(())
    }

    /// 获取状态
    pub async fn get_status(&self) -> Result<StreamStatus> {
        let (response_tx, response_rx) = oneshot::channel();

        self.control_tx.send(ControlMessage::GetStatus(response_tx)).map_err(|_| {
            FunASRError::ServiceError("Failed to request status".to_string())
        })?;

        match response_rx.await {
            Ok(status) => Ok(status),
            Err(_) => Err(FunASRError::ServiceError("Status request failed".to_string())),
        }
    }

    /// 获取统计信息
    pub async fn get_stats(&self) -> StreamStats {
        let mut stats = self.stats.lock().await;

        // 计算实时比率
        if stats.total_samples_processed > 0 && stats.total_processing_time_ms > 0.0 {
            stats.real_time_ratio = stats.total_processing_time_ms /
                (stats.total_samples_processed as f64 / self.config.input_rate as f64 * 1000.0);
        }

        stats.clone()
    }

    /// 重置统计信息
    pub async fn reset_stats(&self) {
        *self.stats.lock().await = StreamStats::default();
    }

    /// 获取配置
    pub fn get_config(&self) -> &StreamConfig {
        &self.config
    }

    /// 获取健康状态
    pub async fn health_check(&self) -> Result<StreamHealth> {
        let input_health = self.input_buffer.health_check().await?;
        let output_health = self.output_buffer.health_check().await?;
        let stats = self.get_stats().await;

        // 计算buffer health，在移动之前
        let buffer_health = calculate_buffer_health(&input_health, &output_health);

        let health = StreamHealth {
            overall_health_score: (input_health.health_score + output_health.health_score) / 2.0,
            input_buffer_health: input_health,
            output_buffer_health: output_health,
            processing_health: calculate_processing_health(&stats, &self.config),
            real_time_performance: stats.real_time_ratio,
            buffer_health,
        };

        Ok(health)
    }

    /// 验证配置
    fn validate_config(config: &StreamConfig) -> Result<()> {
        if config.input_rate == 0 || config.output_rate == 0 {
            return Err(FunASRError::AudioError("Invalid sample rates".to_string()));
        }

        if config.input_rate == config.output_rate {
            return Err(FunASRError::AudioError("Input and output rates must be different".to_string()));
        }

        if config.min_chunk_size > config.max_chunk_size {
            return Err(FunASRError::AudioError("Invalid chunk size range".to_string()));
        }

        if config.buffer_config.buffer_size < config.max_chunk_size * 2 {
            return Err(FunASRError::AudioError("Buffer too small for chunk size".to_string()));
        }

        Ok(())
    }

    /// 启动控制消息处理
    fn start_control_handler(&self, mut control_rx: mpsc::UnboundedReceiver<ControlMessage>) {
        let buffer_stats = self.output_buffer.clone();
        let resampler_stats = self.stats.clone();
        let config = self.config.clone();

        tokio::spawn(async move {
            while let Some(message) = control_rx.recv().await {
                match message {
                    ControlMessage::UpdateConfig(new_config) => {
                        // 配置更新处理（简化版）
                        info!("Received config update message");
                    }
                    ControlMessage::Reset => {
                        // 重置处理
                        buffer_stats.reset_stats().await;
                        *resampler_stats.lock().await = StreamStats::default();
                        info!("Stream stats reset");
                    }
                    ControlMessage::Stop => {
                        // 停止处理
                        info!("Control loop stopping");
                        break;
                    }
                    ControlMessage::GetStatus(sender) => {
                        // 返回状态
                        let input_buffer_stats = buffer_stats.get_stats().await;
                        let output_buffer_stats = buffer_stats.get_stats().await;
                        let resampler_stats = resampler_stats.lock().await.clone();

                        let status = StreamStatus {
                            is_running: true, // 简化处理
                            input_buffer_stats,
                            output_buffer_stats,
                            resampler_stats,
                        };

                        let _ = sender.send(status);
                    }
                }
            }
        });
    }

    /// 启动处理循环
    async fn start_processing_loop(&self) -> Result<()> {
        let input_buffer = self.input_buffer.clone();
        let output_buffer = self.output_buffer.clone();
        let resampler = Arc::new(Mutex::new(self.resampler.clone()));
        let stats = self.stats.clone();
        let config = self.config.clone();
        let is_running = self.is_running.clone();

        tokio::spawn(async move {
            while *is_running.lock().await {
                if let Err(e) = Self::process_audio_chunk(
                    &input_buffer,
                    &output_buffer,
                    &resampler,
                    &stats,
                    &config,
                ).await {
                    error!("Audio processing error: {}", e);
                    // 可以选择继续或停止处理
                    tokio::time::sleep(Duration::from_millis(100)).await;
                }
            }
        });

        Ok(())
    }

    /// 处理音频块
    async fn process_audio_chunk(
        input_buffer: &StreamBuffer,
        output_buffer: &StreamBuffer,
        resampler: &Arc<Mutex<crate::services::resampler::RubatoResampler>>,
        stats: &Arc<Mutex<StreamStats>>,
        config: &StreamConfig,
    ) -> Result<()> {
        // 读取输入数据
        let max_read_size = config.chunk_size;
        let input_data = match input_buffer.try_read(max_read_size).await {
            Ok(Some(data)) => data,
            Ok(None) => {
                // 没有数据可处理
                tokio::time::sleep(Duration::from_millis(10)).await;
                return Ok(());
            }
            Err(e) => return Err(e),
        };

        if input_data.is_empty() {
            return Ok(());
        }

        let start_time = Instant::now();

        // 执行重采样
        let output_data = {
            let mut resampler_guard = resampler.lock().await;
            resampler_guard.resample(&input_data, config.input_rate, config.output_rate)?
        };

        let processing_time = start_time.elapsed().as_millis() as f64;

        // 更新统计
        {
            let mut stats_guard = stats.lock().await;
            stats_guard.total_samples_processed += input_data.len() as u64;
            stats_guard.total_processing_time_ms += processing_time;
            stats_guard.max_latency_ms = stats_guard.max_latency_ms.max(processing_time);
        }

        // 写入输出数据
        output_buffer.write(&output_data).await?;

        Ok(())
    }

    /// 更新延迟统计
    async fn update_latency_stats(&self, latency: f64) {
        let mut stats = self.stats.lock().await;
        stats.avg_latency_ms = (stats.avg_latency_ms + latency) / 2.0;
    }
}

/// 流健康状态
#[derive(Debug, Clone)]
pub struct StreamHealth {
    /// 总体健康分数（0.0-1.0）
    pub overall_health_score: f64,
    /// 输入缓冲区健康
    pub input_buffer_health: crate::core::streaming::buffer::BufferHealth,
    /// 输出缓冲区健康
    pub output_buffer_health: crate::core::streaming::buffer::BufferHealth,
    /// 处理健康
    pub processing_health: ProcessingHealth,
    /// 实时性能
    pub real_time_performance: f64,
    /// 缓冲区健康
    pub buffer_health: BufferHealth,
}

/// 处理健康状态
#[derive(Debug, Clone)]
pub struct ProcessingHealth {
    /// 实时比率（1.0为实时）
    pub real_time_ratio: f64,
    /// 错误率
    pub error_rate: f64,
    /// 质量评分
    pub quality_score: f64,
}

/// 缓冲区健康综合状态
#[derive(Debug, Clone)]
pub struct BufferHealth {
    /// 输入缓冲区健康
    pub input_buffer_health: f64,
    /// 输出缓冲区健康
    pub output_buffer_health: f64,
}

/// 计算处理健康分数
fn calculate_processing_health(stats: &StreamStats, config: &StreamConfig) -> ProcessingHealth {
    let error_rate = if stats.total_samples_processed > 0 {
        (stats.buffer_overflows + stats.buffer_underflows) as f64 / stats.total_samples_processed as f64
    } else {
        0.0
    };

    let quality_score = 1.0 - error_rate; // 简化的质量评分

    ProcessingHealth {
        real_time_ratio: stats.real_time_ratio,
        error_rate,
        quality_score,
    }
}

/// 计算缓冲区健康综合分数
fn calculate_buffer_health(input_health: &crate::core::streaming::buffer::BufferHealth, output_health: &crate::core::streaming::buffer::BufferHealth) -> BufferHealth {
    BufferHealth {
        input_buffer_health: input_health.health_score,
        output_buffer_health: output_health.health_score,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_streaming_resampler_creation() {
        let config = StreamConfig::default();
        let resampler = StreamingResampler::new(config).unwrap();

        assert_eq!(resampler.get_config().input_rate, 16000);
        assert_eq!(resampler.get_config().output_rate, 44100);
    }

    #[tokio::test]
    async fn test_invalid_config() {
        let invalid_config = StreamConfig {
            input_rate: 0, // 无效采样率
            ..Default::default()
        };

        assert!(StreamingResampler::new(invalid_config).is_err());
    }

    #[tokio::test]
    async fn test_streaming_cycle() {
        let config = StreamConfig {
            input_rate: 8000,
            output_rate: 16000,
            enable_adaptive_chunk_size: false,
            ..Default::default()
        };
        let mut resampler = StreamingResampler::new(config).unwrap();

        resampler.start().await.unwrap();

        // 写入测试数据
        let input_data = vec![0.1f32; 1000];
        resampler.write_input(&input_data).await.unwrap();

        // 等待处理
        tokio::time::sleep(Duration::from_millis(100)).await;

        // 读取输出数据
        let output_data = resampler.try_read_output(2000).await.unwrap();
        assert!(output_data.is_some());

        resampler.stop().await.unwrap();
    }
}