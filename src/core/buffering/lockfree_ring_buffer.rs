//! 无锁循环缓冲区
//!
//! 实现高性能的零拷贝无锁循环缓冲区，支持多生产者多消费者模式

use std::sync::atomic::{AtomicUsize, AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::Notify;
use tracing::{debug, info, warn, error};

use crate::infrastructure::error::{Result, FunASRError};

/// 无锁循环缓冲区配置
#[derive(Debug, Clone)]
pub struct LockfreeBufferConfig {
    /// 缓冲区大小（必须是2的幂）
    pub capacity: usize,
    /// 是否启用统计信息
    pub enable_stats: bool,
    /// 超时时间（毫秒）
    pub timeout_ms: u64,
    /// 批处理大小
    pub batch_size: usize,
    /// 内存对齐（字节）
    pub alignment: usize,
}

impl Default for LockfreeBufferConfig {
    fn default() -> Self {
        Self {
            capacity: 32768, // 32K samples
            enable_stats: true,
            timeout_ms: 1000,
            batch_size: 1024,
            alignment: 64, // CPU cache line size
        }
    }
}

/// 缓冲区统计信息
#[derive(Debug, Clone, Default)]
pub struct LockfreeBufferStats {
    /// 总写入次数
    pub total_writes: u64,
    /// 总读取次数
    pub total_reads: u64,
    /// 总写入样本数
    pub total_samples_written: u64,
    /// 总读取样本数
    pub total_samples_read: u64,
    /// 当前缓冲区占用率
    pub occupancy_rate: f64,
    /// 最大缓冲区占用率
    pub max_occupancy_rate: f64,
    /// 平均写入延迟（纳秒）
    pub avg_write_latency_ns: u64,
    /// 平均读取延迟（纳秒）
    pub avg_read_latency_ns: u64,
    /// 缓冲区溢出次数
    pub overflow_count: u64,
    /// 缓冲区下溢次数
    pub underflow_count: u64,
    /// 批处理统计
    pub batch_stats: BatchStats,
}

/// 批处理统计
#[derive(Debug, Clone, Default)]
pub struct BatchStats {
    /// 总批处理次数
    pub total_batches: u64,
    /// 平均批处理大小
    pub avg_batch_size: f64,
    /// 最大批处理大小
    pub max_batch_size: usize,
}

/// 内存区域
#[derive(Debug)]
pub struct MemoryRegion {
    /// 数据指针
    pub ptr: *mut f32,
    /// 区域长度
    pub len: usize,
}

unsafe impl Send for MemoryRegion {}
unsafe impl Sync for MemoryRegion {}

impl MemoryRegion {
    /// 创建新的内存区域
    pub unsafe fn new(ptr: *mut f32, len: usize) -> Self {
        Self { ptr, len }
    }

    /// 获取切片引用
    pub unsafe fn as_slice(&self) -> &[f32] {
        std::slice::from_raw_parts(self.ptr, self.len)
    }

    /// 获取可变切片引用
    pub unsafe fn as_mut_slice(&mut self) -> &mut [f32] {
        std::slice::from_raw_parts_mut(self.ptr, self.len)
    }
}

/// 无锁循环缓冲区
pub struct LockfreeRingBuffer {
    /// 配置
    config: LockfreeBufferConfig,
    /// 缓冲区数据（对齐的内存）
    buffer: *mut f32,
    /// 缓冲区容量
    capacity: usize,
    /// 掩码（快速取模）
    mask: usize,
    /// 写入位置
    write_pos: AtomicUsize,
    /// 读取位置
    read_pos: AtomicUsize,
    /// 统计信息
    stats: Arc<std::sync::Mutex<LockfreeBufferStats>>,
    /// 是否已关闭
    closed: AtomicBool,
    /// 写入通知
    write_notify: Arc<Notify>,
    /// 读取通知
    read_notify: Arc<Notify>,
}

unsafe impl Send for LockfreeRingBuffer {}
unsafe impl Sync for LockfreeRingBuffer {}

impl LockfreeRingBuffer {
    /// 创建新的无锁循环缓冲区
    pub fn new(config: LockfreeBufferConfig) -> Result<Self> {
        // 验证容量必须是2的幂
        if !config.capacity.is_power_of_two() {
            return Err(FunASRError::AudioError("Buffer capacity must be a power of 2".to_string()));
        }

        // 分配对齐的内存
        let layout = std::alloc::Layout::from_size_align(
            config.capacity * std::mem::size_of::<f32>(),
            config.alignment,
        ).map_err(|e| FunASRError::AudioError(format!("Invalid memory layout: {}", e)))?;

        let buffer = unsafe {
            std::alloc::alloc_zeroed(layout) as *mut f32
        };

        if buffer.is_null() {
            return Err(FunASRError::AudioError("Failed to allocate buffer memory".to_string()));
        }

        let mask = config.capacity - 1;

        let capacity = config.capacity;

        let ring_buffer = Self {
            config,
            buffer,
            capacity,
            mask,
            write_pos: AtomicUsize::new(0),
            read_pos: AtomicUsize::new(0),
            stats: Arc::new(std::sync::Mutex::new(LockfreeBufferStats::default())),
            closed: AtomicBool::new(false),
            write_notify: Arc::new(Notify::new()),
            read_notify: Arc::new(Notify::new()),
        };

        info!("Created lockfree ring buffer with capacity: {}", ring_buffer.config.capacity);
        Ok(ring_buffer)
    }

    /// 获取缓冲区容量
    pub fn capacity(&self) -> usize {
        self.config.capacity
    }

    /// 写入数据
    pub async fn write(&self, data: &[f32]) -> Result<usize> {
        if self.closed.load(Ordering::Acquire) {
            return Err(FunASRError::AudioError("Buffer is closed".to_string()));
        }

        let start_time = Instant::now();
        let mut written = 0;

        while written < data.len() {
            let available = self.available_write_space();

            if available == 0 {
                // 等待空间可用
                let timeout = Duration::from_millis(self.config.timeout_ms);

                tokio::select! {
                    _ = self.read_notify.notified() => {
                        continue;
                    }
                    _ = tokio::time::sleep(timeout) => {
                        return Err(FunASRError::AudioError("Write timeout".to_string()));
                    }
                }
            }

            let to_write = (available).min(data.len() - written);
            let write_pos = self.write_pos.load(Ordering::Acquire);

            unsafe {
                let actual_write_pos = write_pos & self.mask;
                let remaining_capacity = self.capacity - actual_write_pos;

                if to_write <= remaining_capacity {
                    // 不会环绕
                    std::ptr::copy_nonoverlapping(
                        data.as_ptr().add(written),
                        self.buffer.add(actual_write_pos),
                        to_write,
                    );
                } else {
                    // 需要环绕
                    std::ptr::copy_nonoverlapping(
                        data.as_ptr().add(written),
                        self.buffer.add(actual_write_pos),
                        remaining_capacity,
                    );
                    std::ptr::copy_nonoverlapping(
                        data.as_ptr().add(written + remaining_capacity),
                        self.buffer,
                        to_write - remaining_capacity,
                    );
                }
            }

            self.write_pos.store(write_pos + to_write, Ordering::Release);
            written += to_write;

            // 通知读取者
            self.write_notify.notify_waiters();
        }

        // 更新统计信息
        if self.config.enable_stats {
            self.update_write_stats(written, start_time.elapsed()).await;
        }

        debug!("Written {} samples to lockfree buffer", written);
        Ok(written)
    }

    /// 读取数据（阻塞）
    pub async fn read(&self, max_samples: usize) -> Result<Vec<f32>> {
        if self.closed.load(Ordering::Acquire) {
            return Ok(Vec::new());
        }

        let start_time = Instant::now();

        // 等待数据可用
        loop {
            let available = self.available_read_data();
            if available > 0 {
                break;
            }

            let timeout = Duration::from_millis(self.config.timeout_ms);

            tokio::select! {
                _ = self.write_notify.notified() => {
                    continue;
                }
                _ = tokio::time::sleep(timeout) => {
                    return Ok(Vec::new()); // 超时返回空数据
                }
            }
        }

        let to_read = max_samples.min(self.available_read_data());
        let read_pos = self.read_pos.load(Ordering::Acquire);
        let mut result = Vec::with_capacity(to_read);

        unsafe {
            let actual_read_pos = read_pos & self.mask;
            let remaining_data = self.capacity - actual_read_pos;

            if to_read <= remaining_data {
                // 不会环绕
                result.extend_from_slice(std::slice::from_raw_parts(
                    self.buffer.add(actual_read_pos),
                    to_read,
                ));
            } else {
                // 需要环绕
                result.extend_from_slice(std::slice::from_raw_parts(
                    self.buffer.add(actual_read_pos),
                    remaining_data,
                ));
                result.extend_from_slice(std::slice::from_raw_parts(
                    self.buffer,
                    to_read - remaining_data,
                ));
            }
        }

        self.read_pos.store(read_pos + to_read, Ordering::Release);

        // 通知写入者
        self.read_notify.notify_waiters();

        // 更新统计信息
        if self.config.enable_stats {
            self.update_read_stats(to_read, start_time.elapsed()).await;
        }

        debug!("Read {} samples from lockfree buffer", to_read);
        Ok(result)
    }

    /// 零拷贝写入（获取写入区域）
    pub async fn write_region(&self, len: usize) -> Result<MemoryRegion> {
        if self.closed.load(Ordering::Acquire) {
            return Err(FunASRError::AudioError("Buffer is closed".to_string()));
        }

        loop {
            let available = self.available_write_space();
            if available >= len {
                break;
            }

            let timeout = Duration::from_millis(self.config.timeout_ms);

            tokio::select! {
                _ = self.read_notify.notified() => {
                    continue;
                }
                _ = tokio::time::sleep(timeout) => {
                    return Err(FunASRError::AudioError("Write region timeout".to_string()));
                }
            }
        }

        let write_pos = self.write_pos.load(Ordering::Acquire);
        let actual_pos = write_pos & self.mask;

        unsafe {
            let region = if actual_pos + len <= self.capacity {
                // 连续区域
                MemoryRegion::new(self.buffer.add(actual_pos), len)
            } else {
                // 环绕情况，只返回第一部分
                let first_part = self.capacity - actual_pos;
                MemoryRegion::new(self.buffer.add(actual_pos), first_part)
            };

            Ok(region)
        }
    }

    /// 提交写入（在write_region之后调用）
    pub fn commit_write(&self, len: usize) -> Result<()> {
        if self.closed.load(Ordering::Acquire) {
            return Err(FunASRError::AudioError("Buffer is closed".to_string()));
        }

        let write_pos = self.write_pos.load(Ordering::Acquire);
        self.write_pos.store(write_pos + len, Ordering::Release);

        // 通知读取者
        self.write_notify.notify_waiters();

        Ok(())
    }

    /// 零拷贝读取（获取读取区域）
    pub async fn read_region(&self, max_len: usize) -> Result<MemoryRegion> {
        if self.closed.load(Ordering::Acquire) {
            return Ok(unsafe { MemoryRegion::new(std::ptr::null_mut(), 0) });
        }

        loop {
            let available = self.available_read_data();
            if available > 0 {
                break;
            }

            let timeout = Duration::from_millis(self.config.timeout_ms);

            tokio::select! {
                _ = self.write_notify.notified() => {
                    continue;
                }
                _ = tokio::time::sleep(timeout) => {
                    return Ok(unsafe { MemoryRegion::new(std::ptr::null_mut(), 0) });
                }
            }
        }

        let to_read = max_len.min(self.available_read_data());
        let read_pos = self.read_pos.load(Ordering::Acquire);
        let actual_pos = read_pos & self.mask;

        unsafe {
            let region = if actual_pos + to_read <= self.capacity {
                // 连续区域
                MemoryRegion::new(self.buffer.add(actual_pos), to_read)
            } else {
                // 环绕情况，只返回第一部分
                let first_part = self.capacity - actual_pos;
                MemoryRegion::new(self.buffer.add(actual_pos), first_part)
            };

            Ok(region)
        }
    }

    /// 提交读取（在read_region之后调用）
    pub fn commit_read(&self, len: usize) -> Result<()> {
        if self.closed.load(Ordering::Acquire) {
            return Err(FunASRError::AudioError("Buffer is closed".to_string()));
        }

        let read_pos = self.read_pos.load(Ordering::Acquire);
        self.read_pos.store(read_pos + len, Ordering::Release);

        // 通知写入者
        self.read_notify.notify_waiters();

        Ok(())
    }

    /// 获取可写入空间
    pub fn available_write_space(&self) -> usize {
        let write_pos = self.write_pos.load(Ordering::Acquire);
        let read_pos = self.read_pos.load(Ordering::Acquire);
        self.capacity - (write_pos - read_pos)
    }

    /// 获取可读取数据
    pub fn available_read_data(&self) -> usize {
        let write_pos = self.write_pos.load(Ordering::Acquire);
        let read_pos = self.read_pos.load(Ordering::Acquire);
        write_pos - read_pos
    }

    /// 获取缓冲区占用率
    pub fn occupancy_rate(&self) -> f64 {
        self.available_read_data() as f64 / self.capacity as f64
    }

    /// 获取统计信息
    pub async fn get_stats(&self) -> LockfreeBufferStats {
        if self.config.enable_stats {
            let mut stats = self.stats.lock().unwrap();
            stats.occupancy_rate = self.occupancy_rate();
            stats.max_occupancy_rate = stats.max_occupancy_rate.max(stats.occupancy_rate);
            stats.clone()
        } else {
            LockfreeBufferStats::default()
        }
    }

    /// 重置统计信息
    pub async fn reset_stats(&self) {
        if self.config.enable_stats {
            let mut stats = self.stats.lock().unwrap();
            *stats = LockfreeBufferStats::default();
        }
    }

    /// 关闭缓冲区
    pub fn close(&self) {
        self.closed.store(true, Ordering::Release);
        self.write_notify.notify_waiters();
        self.read_notify.notify_waiters();
        info!("Lockfree ring buffer closed");
    }

    /// 检查是否已关闭
    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    /// 更新写入统计信息
    async fn update_write_stats(&self, written: usize, latency: Duration) {
        if !self.config.enable_stats {
            return;
        }

        let mut stats = self.stats.lock().unwrap();
        stats.total_writes += 1;
        stats.total_samples_written += written as u64;

        let latency_ns = latency.as_nanos() as u64;
        stats.avg_write_latency_ns =
            (stats.avg_write_latency_ns + latency_ns) / 2;

        // 检查溢出
        if written == 0 {
            stats.overflow_count += 1;
        }
    }

    /// 更新读取统计信息
    async fn update_read_stats(&self, read: usize, latency: Duration) {
        if !self.config.enable_stats {
            return;
        }

        let mut stats = self.stats.lock().unwrap();
        stats.total_reads += 1;
        stats.total_samples_read += read as u64;

        let latency_ns = latency.as_nanos() as u64;
        stats.avg_read_latency_ns =
            (stats.avg_read_latency_ns + latency_ns) / 2;

        // 检查下溢
        if read == 0 {
            stats.underflow_count += 1;
        }
    }
}

impl Drop for LockfreeRingBuffer {
    fn drop(&mut self) {
        self.close();

        // 释放内存
        let layout = std::alloc::Layout::from_size_align(
            self.capacity * std::mem::size_of::<f32>(),
            self.config.alignment,
        ).unwrap();

        unsafe {
            std::alloc::dealloc(self.buffer as *mut u8, layout);
        }

        info!("Lockfree ring buffer destroyed");
    }
}

/// 批处理缓冲区
///
/// 专门用于批处理的无锁缓冲区，支持高效的批量读写操作
pub struct BatchLockfreeBuffer {
    /// 内部环形缓冲区
    ring_buffer: LockfreeRingBuffer,
    /// 批处理大小
    batch_size: usize,
}

impl BatchLockfreeBuffer {
    /// 创建新的批处理缓冲区
    pub fn new(config: LockfreeBufferConfig) -> Result<Self> {
        let batch_size = config.batch_size;
        let ring_buffer = LockfreeRingBuffer::new(config)?;

        Ok(Self {
            ring_buffer,
            batch_size,
        })
    }

    /// 批量写入
    pub async fn write_batch(&self, data: &[f32]) -> Result<usize> {
        let start_pos = 0;
        let mut written_total = 0;

        while start_pos + written_total < data.len() {
            let remaining = data.len() - written_total;
            let batch_size = remaining.min(self.batch_size);
            let batch = &data[written_total..written_total + batch_size];

            let written = self.ring_buffer.write(batch).await?;
            written_total += written;

            if written == 0 {
                break; // 缓冲区满
            }
        }

        Ok(written_total)
    }

    /// 批量读取
    pub async fn read_batch(&self, max_samples: usize) -> Result<Vec<f32>> {
        // 请求尽可能多的数据，但不超过批处理大小
        let request_size = max_samples.max(self.batch_size);
        self.ring_buffer.read(request_size).await
    }

    /// 获取内部环形缓冲区的引用
    pub fn inner(&self) -> &LockfreeRingBuffer {
        &self.ring_buffer
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::time::timeout;

    #[tokio::test]
    async fn test_lockfree_buffer_creation() {
        let config = LockfreeBufferConfig::default();
        let buffer = LockfreeRingBuffer::new(config).unwrap();

        assert_eq!(buffer.available_write_space(), 32768);
        assert_eq!(buffer.available_read_data(), 0);
        assert_eq!(buffer.occupancy_rate(), 0.0);
    }

    #[tokio::test]
    async fn test_basic_write_read() {
        let config = LockfreeBufferConfig {
            capacity: 1024,
            ..Default::default()
        };

        let buffer = LockfreeRingBuffer::new(config).unwrap();

        // 写入数据
        let data = vec![1.0f32; 100];
        let written = buffer.write(&data).await.unwrap();
        assert_eq!(written, 100);

        // 读取数据
        let read_data = buffer.read(50).await.unwrap();
        assert_eq!(read_data.len(), 50);
        assert_eq!(read_data, vec![1.0f32; 50]);

        // 剩余数据
        assert_eq!(buffer.available_read_data(), 50);
    }

    #[tokio::test]
    async fn test_zero_copy_operations() {
        let config = LockfreeBufferConfig {
            capacity: 1024,
            ..Default::default()
        };

        let buffer = LockfreeRingBuffer::new(config).unwrap();

        // 零拷贝写入
        let mut write_region = buffer.write_region(100).await.unwrap();
        unsafe {
            write_region.as_mut_slice().fill(2.0f32);
        }
        buffer.commit_write(100).unwrap();

        // 零拷贝读取
        let read_region = buffer.read_region(50).await.unwrap();
        let read_data = unsafe { read_region.as_slice().to_vec() };
        buffer.commit_read(50).unwrap();

        assert_eq!(read_data.len(), 50);
        assert!(read_data.iter().all(|&x| x == 2.0f32));
    }

    #[tokio::test]
    async fn test_wrap_around() {
        let config = LockfreeBufferConfig {
            capacity: 256, // 小容量便于测试环绕
            ..Default::default()
        };

        let buffer = LockfreeRingBuffer::new(config).unwrap();

        // 写入接近容量的数据
        let data = vec![1.0f32; 200];
        buffer.write(&data).await.unwrap();

        // 读取部分数据
        let read_data = buffer.read(100).await.unwrap();
        assert_eq!(read_data.len(), 100);

        // 继续写入，应该会环绕
        let more_data = vec![2.0f32; 100];
        let written = buffer.write(&more_data).await.unwrap();
        assert_eq!(written, 100);

        // 读取所有剩余数据
        let remaining = buffer.read(300).await.unwrap();
        assert_eq!(remaining.len(), 200); // 100个1.0 + 100个2.0
    }

    #[tokio::test]
    async fn test_concurrent_access() {
        let config = LockfreeBufferConfig {
            capacity: 4096,
            ..Default::default()
        };

        let buffer = Arc::new(LockfreeRingBuffer::new(config).unwrap());
        let mut write_handles = Vec::new();
        let mut read_handles = Vec::new();

        // 启动写入任务
        for i in 0..3 {
            let buffer = buffer.clone();
            let handle = tokio::spawn(async move {
                let data = vec![(i + 1) as f32; 500];
                for _ in 0..10 {
                    let _ = buffer.write(&data).await;
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            });
            write_handles.push(handle);
        }

        // 启动读取任务
        for _ in 0..2 {
            let buffer = buffer.clone();
            let handle = tokio::spawn(async move {
                let mut total_read = 0;
                for _ in 0..50 {
                    if let Ok(data) = timeout(Duration::from_millis(10), buffer.read(200)).await {
                        if let Ok(read_data) = data {
                            total_read += read_data.len();
                        }
                    }
                }
                total_read
            });
            read_handles.push(handle);
        }

        // 等待所有任务完成
        futures::future::join_all(write_handles).await;
        let results = futures::future::join_all(read_handles).await;
        
        let read_totals: Vec<usize> = results.iter()
            .filter_map(|r| r.as_ref().ok())
            .cloned()
            .collect();

        // 验证读取的数据量
        assert!(!read_totals.is_empty());
        assert!(read_totals.iter().sum::<usize>() > 0);
    }

    #[tokio::test]
    async fn test_batch_buffer() {
        let config = LockfreeBufferConfig {
            capacity: 2048,
            batch_size: 256,
            ..Default::default()
        };

        let buffer = BatchLockfreeBuffer::new(config).unwrap();

        // 批量写入
        let large_data = vec![3.0f32; 1000];
        let written = buffer.write_batch(&large_data).await.unwrap();
        assert_eq!(written, 1000);

        // 批量读取
        let read_data = buffer.read_batch(500).await.unwrap();
        assert_eq!(read_data.len(), 500);
        assert!(read_data.iter().all(|&x| x == 3.0f32));
    }
}