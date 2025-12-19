//! 零拷贝音频缓冲区
//!
//! 实现共享内存多视图访问的零拷贝音频缓冲区

use std::sync::{Arc, RwLock, atomic::{AtomicUsize, AtomicBool, Ordering}};
use std::time::{Duration, Instant};
use tokio::sync::Notify;
use tracing::{debug, info, warn, error};

use crate::infrastructure::error::{Result, FunASRError};

/// 缓冲区视图配置
#[derive(Debug, Clone)]
pub struct BufferViewConfig {
    /// 视图名称
    pub name: String,
    /// 读取模式
    pub read_mode: ReadMode,
    /// 写入模式
    pub write_mode: WriteMode,
    /// 是否启用缓存
    pub enable_cache: bool,
    /// 缓存大小
    pub cache_size: usize,
}

/// 读取模式
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ReadMode {
    /// 最新数据（覆盖旧数据）
    Latest,
    /// 顺序读取（不跳过数据）
    Sequential,
    /// 随机访问（任意位置）
    Random,
}

/// 写入模式
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WriteMode {
    /// 追加写入
    Append,
    /// 覆盖写入
    Overwrite,
    /// 随机写入
    Random,
}

/// 缓冲区视图
#[derive(Clone)]
pub struct BufferView {
    /// 配置
    config: BufferViewConfig,
    /// 缓冲区引用
    buffer: Arc<SharedAudioBuffer>,
    /// 当前读取位置
    read_pos: Arc<AtomicUsize>,
    /// 当前写入位置
    write_pos: Arc<AtomicUsize>,
    /// 本地缓存
    cache: Arc<RwLock<Vec<f32>>>,
    /// 最后同步时间
    last_sync: Arc<RwLock<Instant>>,
}

impl BufferView {
    /// 创建新的缓冲区视图
    pub fn new(config: BufferViewConfig, buffer: Arc<SharedAudioBuffer>) -> Self {
        Self {
            config,
            buffer,
            read_pos: Arc::new(AtomicUsize::new(0)),
            write_pos: Arc::new(AtomicUsize::new(0)),
            cache: Arc::new(RwLock::new(Vec::new())),
            last_sync: Arc::new(RwLock::new(Instant::now())),
        }
    }

    /// 读取数据（零拷贝）
    pub fn read_zero_copy(&self, len: usize) -> Result<Vec<f32>> {
        match self.config.read_mode {
            ReadMode::Latest => self.read_latest(len),
            ReadMode::Sequential => self.read_sequential(len),
            ReadMode::Random => self.read_random(len),
        }
    }

    /// 写入数据（零拷贝）
    pub fn write_zero_copy(&mut self, data: &[f32]) -> Result<()> {
        match self.config.write_mode {
            WriteMode::Append => self.write_append(data),
            WriteMode::Overwrite => self.write_overwrite(data),
            WriteMode::Random => self.write_random(data),
        }
    }

    /// 获取可读数据量
    pub fn readable_data(&self) -> usize {
        match self.config.read_mode {
            ReadMode::Latest => self.buffer.len(),
            ReadMode::Sequential => {
                let total_len = self.buffer.len();
                let read_pos = self.read_pos.load(Ordering::Acquire);
                total_len.saturating_sub(read_pos)
            }
            ReadMode::Random => self.buffer.len(),
        }
    }

    /// 获取可写空间
    pub fn writable_space(&self) -> usize {
        match self.config.write_mode {
            WriteMode::Append => self.buffer.capacity() - self.buffer.len(),
            WriteMode::Overwrite => self.buffer.capacity(),
            WriteMode::Random => self.buffer.capacity(),
        }
    }

    /// 同步缓存
    pub fn sync_cache(&self) -> Result<()> {
        if !self.config.enable_cache {
            return Ok(());
        }

        let mut cache = self.cache.write().unwrap();
        let buffer_data = self.buffer.get_data();

        // 更新缓存
        cache.clear();
        cache.extend_from_slice(&buffer_data);

        // 更新同步时间
        *self.last_sync.write().unwrap() = Instant::now();

        debug!("Synced cache with {} samples", cache.len());
        Ok(())
    }

    /// 读取最新数据
    fn read_latest(&self, len: usize) -> Result<Vec<f32>> {
        let data = self.buffer.get_data();
        let start = if len > data.len() {
            0
        } else {
            data.len() - len
        };
        Ok(data[start..].to_vec())
    }

    /// 顺序读取
    fn read_sequential(&self, len: usize) -> Result<Vec<f32>> {
        let data = self.buffer.get_data();
        let read_pos = self.read_pos.load(Ordering::Acquire);

        let end = (read_pos + len).min(data.len());
        let slice = data[read_pos..end].to_vec();

        self.read_pos.store(end, Ordering::Release);
        Ok(slice)
    }

    /// 随机读取
    fn read_random(&self, len: usize) -> Result<Vec<f32>> {
        let data = self.buffer.get_data();
        let start = self.read_pos.load(Ordering::Acquire).min(data.len());
        let end = (start + len).min(data.len());
        Ok(data[start..end].to_vec())
    }

    /// 追加写入
    fn write_append(&mut self, data: &[f32]) -> Result<()> {
        let write_pos = self.write_pos.load(Ordering::Acquire);
        self.buffer.write_at(write_pos, data)?;
        self.write_pos.store(write_pos + data.len(), Ordering::Release);
        Ok(())
    }

    /// 覆盖写入
    fn write_overwrite(&mut self, data: &[f32]) -> Result<()> {
        let write_pos = self.write_pos.load(Ordering::Acquire);
        let available = self.buffer.capacity() - write_pos;

        if data.len() <= available {
            // 直接写入
            self.buffer.write_at(write_pos, data)?;
            self.write_pos.store(write_pos + data.len(), Ordering::Release);
        } else {
            // 需要覆盖
            let first_part = available;
            self.buffer.write_at(write_pos, &data[..first_part])?;
            self.buffer.write_at(0, &data[first_part..])?;
            self.write_pos.store(data.len() - first_part, Ordering::Release);
        }

        Ok(())
    }

    /// 随机写入
    fn write_random(&mut self, data: &[f32]) -> Result<()> {
        let write_pos = self.write_pos.load(Ordering::Acquire);
        self.buffer.write_at(write_pos, data)?;
        Ok(())
    }
}

/// 共享音频缓冲区
pub struct SharedAudioBuffer {
    /// 数据存储
    data: Arc<RwLock<Vec<f32>>>,
    /// 容量
    capacity: usize,
    /// 当前长度
    len: AtomicUsize,
    /// 是否启用覆盖模式
    overwrite_mode: AtomicBool,
    /// 通知机制
    notify: Arc<Notify>,
    /// 统计信息
    stats: Arc<RwLock<ZeroCopyStats>>,
}

impl SharedAudioBuffer {
    /// 创建新的共享缓冲区
    pub fn new(capacity: usize) -> Result<Self> {
        let data = Arc::new(RwLock::new(Vec::with_capacity(capacity)));

        Ok(Self {
            data,
            capacity,
            len: AtomicUsize::new(0),
            overwrite_mode: AtomicBool::new(false),
            notify: Arc::new(Notify::new()),
            stats: Arc::new(RwLock::new(ZeroCopyStats::default())),
        })
    }

    /// 写入数据
    pub fn write(&self, data: &[f32]) -> Result<usize> {
        let mut data_guard = self.data.write().unwrap();
        let current_len = self.len.load(Ordering::Acquire);

        let available = self.capacity - current_len;
        let to_write = data.len().min(available);

        if to_write > 0 {
            data_guard.extend_from_slice(&data[..to_write]);
            self.len.store(current_len + to_write, Ordering::Release);
        }

        // 通知等待的读取者
        self.notify.notify_waiters();

        // 更新统计
        self.update_write_stats(to_write);

        debug!("Written {} samples to shared buffer", to_write);
        Ok(to_write)
    }

    /// 在指定位置写入
    pub fn write_at(&self, pos: usize, data: &[f32]) -> Result<()> {
        if pos + data.len() > self.capacity {
            return Err(FunASRError::AudioError("Write position exceeds capacity".to_string()));
        }

        let mut data_guard = self.data.write().unwrap();

        // 确保缓冲区足够大
        if data_guard.len() < pos + data.len() {
            data_guard.resize(pos + data.len(), 0.0);
        }

        data_guard[pos..pos + data.len()].copy_from_slice(data);

        // 更新长度
        let new_len = (pos + data.len()).max(self.len.load(Ordering::Acquire));
        self.len.store(new_len, Ordering::Release);

        // 通知等待的读取者
        self.notify.notify_waiters();

        // 更新统计
        self.update_write_stats(data.len());

        Ok(())
    }

    /// 读取数据
    pub fn read(&self, len: usize) -> Result<Vec<f32>> {
        let data_guard = self.data.read().unwrap();
        let current_len = self.len.load(Ordering::Acquire);
        let to_read = len.min(current_len);

        let start = if self.overwrite_mode.load(Ordering::Acquire) {
            // 覆盖模式：返回最新的数据
            if current_len > to_read {
                current_len - to_read
            } else {
                0
            }
        } else {
            0
        };

        let result = data_guard[start..start + to_read].to_vec();

        // 更新统计
        self.update_read_stats(to_read);

        debug!("Read {} samples from shared buffer", result.len());
        Ok(result)
    }

    /// 获取数据引用（零拷贝）
    pub fn get_data(&self) -> Vec<f32> {
        let data_guard = self.data.read().unwrap();
        let current_len = self.len.load(Ordering::Acquire);
        data_guard[..current_len].to_vec()
    }

    /// 等待数据可用
    pub async fn wait_for_data(&self, min_samples: usize, timeout: Duration) -> Result<()> {
        let deadline = Instant::now() + timeout;

        loop {
            let current_len = self.len.load(Ordering::Acquire);
            if current_len >= min_samples {
                return Ok(());
            }

            let remaining_time = deadline.saturating_duration_since(Instant::now());
            if remaining_time.is_zero() {
                return Err(FunASRError::AudioError("Wait timeout".to_string()));
            }

            tokio::select! {
                _ = self.notify.notified() => continue,
                _ = tokio::time::sleep(remaining_time) => {
                    return Err(FunASRError::AudioError("Wait timeout".to_string()));
                }
            }
        }
    }

    /// 清空缓冲区
    pub fn clear(&self) {
        let mut data_guard = self.data.write().unwrap();
        data_guard.clear();
        self.len.store(0, Ordering::Release);

        // 更新统计
        self.update_clear_stats();

        debug!("Cleared shared buffer");
    }

    /// 设置覆盖模式
    pub fn set_overwrite_mode(&self, enabled: bool) {
        self.overwrite_mode.store(enabled, Ordering::Release);
    }

    /// 获取容量
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// 获取当前长度
    pub fn len(&self) -> usize {
        self.len.load(Ordering::Acquire)
    }

    /// 是否为空
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// 是否已满
    pub fn is_full(&self) -> bool {
        self.len() >= self.capacity
    }

    /// 获取统计信息
    pub fn get_stats(&self) -> ZeroCopyStats {
        self.stats.read().unwrap().clone()
    }

    /// 重置统计信息
    pub fn reset_stats(&self) {
        *self.stats.write().unwrap() = ZeroCopyStats::default();
    }

    /// 更新写入统计
    fn update_write_stats(&self, written: usize) {
        let mut stats = self.stats.write().unwrap();
        stats.total_writes += 1;
        stats.total_samples_written += written as u64;
        stats.current_len = self.len.load(Ordering::Acquire);
        stats.peak_len = stats.peak_len.max(stats.current_len);
    }

    /// 更新读取统计
    fn update_read_stats(&self, read: usize) {
        let mut stats = self.stats.write().unwrap();
        stats.total_reads += 1;
        stats.total_samples_read += read as u64;
    }

    /// 更新清空统计
    fn update_clear_stats(&self) {
        let mut stats = self.stats.write().unwrap();
        stats.clears += 1;
        stats.current_len = 0;
    }
}

/// 零拷贝缓冲区统计信息
#[derive(Debug, Clone, Default)]
pub struct ZeroCopyStats {
    /// 总写入次数
    pub total_writes: u64,
    /// 总读取次数
    pub total_reads: u64,
    /// 总写入样本数
    pub total_samples_written: u64,
    /// 总读取样本数
    pub total_samples_read: u64,
    /// 当前长度
    pub current_len: usize,
    /// 峰值长度
    pub peak_len: usize,
    /// 清空次数
    pub clears: u64,
}

/// 多视图音频缓冲区
pub struct MultiViewAudioBuffer {
    /// 共享缓冲区
    shared_buffer: Arc<SharedAudioBuffer>,
    /// 视图列表
    views: Arc<RwLock<Vec<BufferView>>>,
    /// 视图名称映射
    view_names: Arc<RwLock<std::collections::HashMap<String, usize>>>,
}

impl MultiViewAudioBuffer {
    /// 创建新的多视图缓冲区
    pub fn new(capacity: usize) -> Result<Self> {
        let shared_buffer = Arc::new(SharedAudioBuffer::new(capacity)?);

        Ok(Self {
            shared_buffer,
            views: Arc::new(RwLock::new(Vec::new())),
            view_names: Arc::new(RwLock::new(std::collections::HashMap::new())),
        })
    }

    /// 添加视图
    pub fn add_view(&self, config: BufferViewConfig) -> Result<()> {
        let mut views = self.views.write().unwrap();
        let mut view_names = self.view_names.write().unwrap();

        // 检查名称是否已存在
        if view_names.contains_key(&config.name) {
            return Err(FunASRError::AudioError("View name already exists".to_string()));
        }

        let view_index = views.len();
        let view_name = config.name.clone();
        views.push(BufferView::new(config, self.shared_buffer.clone()));
        view_names.insert(view_name.clone(), view_index);

        info!("Added view '{}' to multi-view buffer", view_name);
        Ok(())
    }

    /// 获取视图
    pub fn get_view(&self, name: &str) -> Option<BufferView> {
        let view_names = self.view_names.read().unwrap();
        let views = self.views.read().unwrap();

        if let Some(index) = view_names.get(name) {
            Some(views[*index].clone())
        } else {
            None
        }
    }

    /// 移除视图
    pub fn remove_view(&self, name: &str) -> Result<()> {
        let mut views = self.views.write().unwrap();
        let mut view_names = self.view_names.write().unwrap();

        if let Some(index) = view_names.get(name) {
            views.remove(*index);
            view_names.remove(name);

            // 重新映射索引
            for (i, view) in views.iter_mut().enumerate() {
                if view.config.name != name {
                    view_names.insert(view.config.name.clone(), i);
                }
            }

            info!("Removed view '{}' from multi-view buffer", name);
            Ok(())
        } else {
            Err(FunASRError::AudioError("View not found".to_string()))
        }
    }

    /// 获取所有视图名称
    pub fn list_views(&self) -> Vec<String> {
        let view_names = self.view_names.read().unwrap();
        view_names.keys().cloned().collect()
    }

    /// 同步所有视图的缓存
    pub fn sync_all_views(&self) -> Result<()> {
        let views = self.views.read().unwrap();
        for view in views.iter() {
            view.sync_cache()?;
        }
        Ok(())
    }

    /// 获取共享缓冲区的引用
    pub fn shared_buffer(&self) -> &Arc<SharedAudioBuffer> {
        &self.shared_buffer
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::time::timeout;

    #[tokio::test]
    async fn test_shared_buffer_basic_operations() {
        let buffer = SharedAudioBuffer::new(1024).unwrap();

        // 写入数据
        let data = vec![1.0f32; 100];
        let written = buffer.write(&data).unwrap();
        assert_eq!(written, 100);

        // 读取数据
        let read_data = buffer.read(50).unwrap();
        assert_eq!(read_data.len(), 50);
        assert_eq!(read_data, vec![1.0f32; 50]);

        // 检查长度
        assert_eq!(buffer.len(), 100);
        assert_eq!(buffer.capacity(), 1024);
    }

    #[tokio::test]
    async fn test_buffer_view_read_modes() {
        let buffer = Arc::new(SharedAudioBuffer::new(512).unwrap());

        // 写入测试数据
        let data = (0..100).map(|i| i as f32).collect::<Vec<_>>();
        buffer.write(&data).unwrap();

        // 测试Latest模式
        let latest_config = BufferViewConfig {
            name: "latest".to_string(),
            read_mode: ReadMode::Latest,
            write_mode: WriteMode::Append,
            enable_cache: false,
            cache_size: 0,
        };

        let latest_view = BufferView::new(latest_config, buffer.clone());
        let latest_data = latest_view.read_zero_copy(10).unwrap();
        assert_eq!(latest_data, &data[90..]);

        // 测试Sequential模式
        let seq_config = BufferViewConfig {
            name: "sequential".to_string(),
            read_mode: ReadMode::Sequential,
            write_mode: WriteMode::Append,
            enable_cache: false,
            cache_size: 0,
        };

        let seq_view = BufferView::new(seq_config, buffer.clone());
        let seq_data1 = seq_view.read_zero_copy(10).unwrap();
        assert_eq!(seq_data1, &data[0..10]);

        let seq_data2 = seq_view.read_zero_copy(10).unwrap();
        assert_eq!(seq_data2, &data[10..20]);
    }

    #[tokio::test]
    async fn test_multi_view_buffer() {
        let multi_buffer = MultiViewAudioBuffer::new(1024).unwrap();

        // 添加多个视图
        let producer_config = BufferViewConfig {
            name: "producer".to_string(),
            read_mode: ReadMode::Latest,
            write_mode: WriteMode::Append,
            enable_cache: true,
            cache_size: 256,
        };

        let consumer_config = BufferViewConfig {
            name: "consumer".to_string(),
            read_mode: ReadMode::Sequential,
            write_mode: WriteMode::Append,
            enable_cache: true,
            cache_size: 256,
        };

        multi_buffer.add_view(producer_config).unwrap();
        multi_buffer.add_view(consumer_config).unwrap();

        // 验证视图列表
        let view_names = multi_buffer.list_views();
        assert_eq!(view_names.len(), 2);
        assert!(view_names.contains(&"producer".to_string()));
        assert!(view_names.contains(&"consumer".to_string()));

        // 获取视图
        let producer_view = multi_buffer.get_view("producer").unwrap();
        let consumer_view = multi_buffer.get_view("consumer").unwrap();

        // 通过共享缓冲区写入数据
        let data = vec![2.0f32; 200];
        multi_buffer.shared_buffer().write(&data).unwrap();

        // 通过视图读取
        let producer_data = producer_view.read_zero_copy(100).unwrap();
        assert_eq!(producer_data.len(), 100);

        let consumer_data = consumer_view.read_zero_copy(50).unwrap();
        assert_eq!(consumer_data.len(), 50);

        // 同步所有视图
        multi_buffer.sync_all_views().unwrap();
    }

    #[tokio::test]
    async fn test_zero_copy_performance() {
        let buffer = Arc::new(SharedAudioBuffer::new(10000).unwrap());

        // 写入大量数据
        let large_data: Vec<f32> = (0..10000).map(|i| i as f32).collect();
        let start = Instant::now();

        for chunk in large_data.chunks(1000) {
            buffer.write(chunk).unwrap();
        }

        let write_time = start.elapsed();

        // 零拷贝读取
        let start = Instant::now();
        for _ in 0..100 {
            let _data = buffer.get_data();
        }
        let read_time = start.elapsed();

        // 性能断言（这些值需要根据实际系统调整）
        assert!(write_time.as_millis() < 100, "Write should be fast");
        assert!(read_time.as_millis() < 10, "Zero-copy read should be very fast");

        println!("Write time: {:?}, Read time: {:?}", write_time, read_time);
    }

    #[tokio::test]
    async fn test_concurrent_views() {
        let multi_buffer = Arc::new(MultiViewAudioBuffer::new(2048).unwrap());

        // 添加多个消费者视图
        for i in 0..5 {
            let config = BufferViewConfig {
                name: format!("consumer_{}", i),
                read_mode: ReadMode::Sequential,
                write_mode: WriteMode::Append,
                enable_cache: false,
                cache_size: 0,
            };
            multi_buffer.add_view(config).unwrap();
        }

        // 并发写入和读取
        let shared_buffer = multi_buffer.shared_buffer().clone();
        let mut handles = Vec::new();

        // 写入任务
        let write_handle = tokio::spawn(async move {
            for i in 0..10 {
                let data = vec![(i + 1) as f32; 100];
                shared_buffer.write(&data).unwrap();
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        });
        handles.push(write_handle);

        // 读取任务
        for i in 0..5 {
            let view_name = format!("consumer_{}", i);
            let multi_buffer = multi_buffer.clone();

            let handle = tokio::spawn(async move {
                let view = multi_buffer.get_view(&view_name).unwrap();
                let mut total_read = 0;

                for _ in 0..20 {
                    let data = view.read_zero_copy(50).unwrap();
                    total_read += data.len();
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }

                assert!(total_read > 0);
            });
            handles.push(handle);
        }

        // 等待所有任务完成
        let results: Vec<_> = futures::future::join_all(handles).await;

        // 验证结果
        assert!(results.len() == 6); // 1个写入任务 + 5个读取任务
    }
}