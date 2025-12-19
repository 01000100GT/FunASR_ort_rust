//! 分层内存池管理器
//!
//! 实现小、中、大块缓冲区的智能管理和复用

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::Notify;
use tracing::{debug, info, warn, error};

use crate::infrastructure::error::{Result, FunASRError};

/// 内存块大小分类
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BlockSize {
    /// 小块 (64-256 samples)
    Small,
    /// 中块 (256-1024 samples)
    Medium,
    /// 大块 (1024-4096 samples)
    Large,
    /// 超大块 (>4096 samples)
    ExtraLarge,
}

impl BlockSize {
    /// 根据样本数确定块大小分类
    pub fn from_samples(samples: usize) -> Self {
        match samples {
            0..=256 => BlockSize::Small,
            257..=1024 => BlockSize::Medium,
            1025..=4096 => BlockSize::Large,
            _ => BlockSize::ExtraLarge,
        }
    }

    /// 获取默认块大小
    pub fn default_size(&self) -> usize {
        match self {
            BlockSize::Small => 128,
            BlockSize::Medium => 512,
            BlockSize::Large => 2048,
            BlockSize::ExtraLarge => 8192,
        }
    }

    /// 获取最大块大小
    pub fn max_size(&self) -> usize {
        match self {
            BlockSize::Small => 256,
            BlockSize::Medium => 1024,
            BlockSize::Large => 4096,
            BlockSize::ExtraLarge => 32768,
        }
    }
}

/// 内存池配置
#[derive(Debug, Clone)]
pub struct MemoryPoolConfig {
    /// 每种类型的最小保留块数
    pub min_blocks_per_type: usize,
    /// 每种类型的最大块数
    pub max_blocks_per_type: usize,
    /// 是否启用预分配
    pub enable_prealloc: bool,
    /// 预分配数量
    pub prealloc_count: usize,
    /// 空闲超时时间（秒）
    pub idle_timeout_seconds: u64,
    /// 内存对齐（字节）
    pub alignment: usize,
    /// 是否启用统计信息
    pub enable_stats: bool,
}

impl Default for MemoryPoolConfig {
    fn default() -> Self {
        Self {
            min_blocks_per_type: 4,
            max_blocks_per_type: 64,
            enable_prealloc: true,
            prealloc_count: 8,
            idle_timeout_seconds: 300, // 5分钟
            alignment: 64,
            enable_stats: true,
        }
    }
}

/// 内存池统计信息
#[derive(Debug, Clone, Default)]
pub struct MemoryPoolStats {
    /// 总分配次数
    pub total_allocations: u64,
    /// 总释放次数
    pub total_deallocations: u64,
    /// 当前使用中的块数
    pub active_blocks: usize,
    /// 空闲块数
    pub idle_blocks: usize,
    /// 峰值使用块数
    pub peak_blocks: usize,
    /// 总内存使用量（字节）
    pub total_memory_bytes: u64,
    /// 命中率
    pub hit_rate: f64,
    /// 各类型统计
    pub type_stats: std::collections::HashMap<BlockSize, TypeStats>,
}

/// 类型统计信息
#[derive(Debug, Clone, Default)]
pub struct TypeStats {
    /// 分配次数
    pub allocations: u64,
    /// 释放次数
    pub deallocations: u64,
    /// 当前使用数
    pub active: usize,
    /// 空闲数
    pub idle: usize,
    /// 命中次数
    pub hits: u64,
    /// 未命中次数
    pub misses: u64,
}

/// 内存块
pub struct MemoryBlock {
    /// 数据指针
    ptr: *mut f32,
    /// 块大小
    size: usize,
    /// 创建时间
    created_at: Instant,
    /// 最后使用时间
    last_used: std::sync::RwLock<Instant>,
    /// 是否在使用中
    in_use: std::sync::atomic::AtomicBool,
}

unsafe impl Send for MemoryBlock {}
unsafe impl Sync for MemoryBlock {}

impl MemoryBlock {
    /// 创建新的内存块
    unsafe fn new(size: usize, alignment: usize) -> Result<Self> {
        let layout = std::alloc::Layout::from_size_align(
            size * std::mem::size_of::<f32>(),
            alignment,
        ).map_err(|e| FunASRError::AudioError(format!("Invalid memory layout: {}", e)))?;

        let ptr = std::alloc::alloc_zeroed(layout) as *mut f32;

        if ptr.is_null() {
            return Err(FunASRError::AudioError("Failed to allocate memory block".to_string()));
        }

        Ok(Self {
            ptr,
            size,
            created_at: Instant::now(),
            last_used: std::sync::RwLock::new(Instant::now()),
            in_use: std::sync::atomic::AtomicBool::new(false),
        })
    }

    /// 获取数据切片
    pub unsafe fn as_slice(&self) -> &[f32] {
        std::slice::from_raw_parts(self.ptr, self.size)
    }

    /// 获取可变数据切片
    pub unsafe fn as_mut_slice(&mut self) -> &mut [f32] {
        std::slice::from_raw_parts_mut(self.ptr, self.size)
    }

    /// 获取数据指针
    pub fn as_ptr(&self) -> *const f32 {
        self.ptr
    }

    /// 获取可变数据指针
    pub fn as_mut_ptr(&mut self) -> *mut f32 {
        self.ptr
    }

    /// 获取块大小
    pub fn size(&self) -> usize {
        self.size
    }

    /// 标记为使用中
    pub fn mark_used(&self) {
        self.in_use.store(true, std::sync::atomic::Ordering::SeqCst);
        *self.last_used.write().unwrap() = Instant::now();
    }

    /// 标记为空闲
    pub fn mark_idle(&self) {
        self.in_use.store(false, std::sync::atomic::Ordering::SeqCst);
    }

    /// 检查是否在使用中
    pub fn is_in_use(&self) -> bool {
        self.in_use.load(std::sync::atomic::Ordering::SeqCst)
    }

    /// 获取空闲时长
    pub fn idle_duration(&self) -> Duration {
        if self.is_in_use() {
            Duration::ZERO
        } else {
            self.last_used.read().unwrap().elapsed()
        }
    }
}

impl Drop for MemoryBlock {
    fn drop(&mut self) {
        unsafe {
            let layout = std::alloc::Layout::from_size_align(
                self.size * std::mem::size_of::<f32>(),
                64, // 默认对齐
            ).unwrap();

            std::alloc::dealloc(self.ptr as *mut u8, layout);
        }
    }
}

/// 内存池
pub struct MemoryPool {
    /// 配置
    config: MemoryPoolConfig,
    /// 各类型的内存池
    pools: std::collections::HashMap<BlockSize, Arc<Mutex<VecDeque<MemoryBlock>>>>,
    /// 统计信息
    stats: Arc<Mutex<MemoryPoolStats>>,
    /// 清理通知
    cleanup_notify: Arc<Notify>,
    /// 是否运行
    running: Arc<std::sync::atomic::AtomicBool>,
}

impl MemoryPool {
    /// 创建新的内存池
    pub fn new(config: MemoryPoolConfig) -> Result<Self> {
        let mut pools = std::collections::HashMap::new();

        // 初始化各类型的池
        for block_type in [
            BlockSize::Small,
            BlockSize::Medium,
            BlockSize::Large,
            BlockSize::ExtraLarge,
        ] {
            pools.insert(block_type, Arc::new(Mutex::new(VecDeque::new())));
        }

        let pool = Self {
            config,
            pools,
            stats: Arc::new(Mutex::new(MemoryPoolStats::default())),
            cleanup_notify: Arc::new(Notify::new()),
            running: Arc::new(std::sync::atomic::AtomicBool::new(true)),
        };

        // 预分配内存块
        if pool.config.enable_prealloc {
            pool.preallocate_blocks()?;
        }

        // 启动清理任务
        pool.start_cleanup_task();

        info!("Created memory pool with configuration: {:?}", pool.config);
        Ok(pool)
    }

    /// 分配内存块
    pub fn allocate(&self, size: usize) -> Result<Arc<Mutex<MemoryBlock>>> {
        let block_type = BlockSize::from_samples(size);
        let actual_size = size.max(block_type.default_size()).min(block_type.max_size());

        // 尝试从池中获取
        if let Some(block) = self.try_acquire_from_pool(block_type, actual_size)? {
            if self.config.enable_stats {
                self.update_hit_stats(block_type);
            }
            debug!("Allocated block from pool: size={}, type={:?}", actual_size, block_type);
            return Ok(Arc::new(Mutex::new(block)));
        }

        // 池中没有可用块，创建新块
        let block = unsafe { MemoryBlock::new(actual_size, self.config.alignment)? };
        block.mark_used();

        if self.config.enable_stats {
            self.update_miss_stats(block_type);
        }

        debug!("Created new block: size={}, type={:?}", actual_size, block_type);
        Ok(Arc::new(Mutex::new(block)))
    }

    /// 释放内存块
    pub fn deallocate(&self, block: Arc<Mutex<MemoryBlock>>) -> Result<()> {
        // 尝试获取所有权
        let mutex = match Arc::try_unwrap(block) {
            Ok(m) => m,
            Err(_) => {
                // 如果还有其他引用，无法回收，让其自然销毁
                return Ok(());
            }
        };

        let mut block = mutex.into_inner().map_err(|_| FunASRError::AudioError("Mutex poisoned".to_string()))?;
        let size = block.size();
        let block_type = BlockSize::from_samples(size);

        // 标记为空闲
        block.mark_idle();

        // 尝试归还到池中
        if self.can_return_to_pool(block_type) {
            self.return_to_pool(block_type, block)?;
            debug!("Returned block to pool: size={}, type={:?}", size, block_type);
        }

        if self.config.enable_stats {
            self.update_deallocation_stats(block_type);
        }

        Ok(())
    }

    /// 获取统计信息
    pub fn get_stats(&self) -> MemoryPoolStats {
        if self.config.enable_stats {
            let mut stats = self.stats.lock().unwrap();

            // 更新当前状态
            let mut total_active = 0;
            let mut total_idle = 0;

            for (block_type, pool) in &self.pools {
                let pool_guard = pool.lock().unwrap();
                let active_count = pool_guard.iter()
                    .filter(|block| block.is_in_use())
                    .count();
                let idle_count = pool_guard.len() - active_count;

                total_active += active_count;
                total_idle += idle_count;

                let type_stats = stats.type_stats.entry(*block_type).or_default();
                type_stats.active = active_count;
                type_stats.idle = idle_count;
            }

            stats.active_blocks = total_active;
            stats.idle_blocks = total_idle;

            // 计算命中率
            let total_requests: u64 = stats.type_stats.values()
                .map(|s| s.hits + s.misses)
                .sum();

            if total_requests > 0 {
                let total_hits: u64 = stats.type_stats.values()
                    .map(|s| s.hits)
                    .sum();
                stats.hit_rate = total_hits as f64 / total_requests as f64;
            }

            stats.clone()
        } else {
            MemoryPoolStats::default()
        }
    }

    /// 重置统计信息
    pub fn reset_stats(&self) {
        if self.config.enable_stats {
            let mut stats = self.stats.lock().unwrap();
            *stats = MemoryPoolStats::default();
        }
    }

    /// 清理空闲的内存块
    pub fn cleanup_idle_blocks(&self) -> Result<usize> {
        let mut removed_count = 0;
        let timeout = Duration::from_secs(self.config.idle_timeout_seconds);

        for (block_type, pool) in &self.pools {
            let mut pool_guard = pool.lock().unwrap();

            // 从后向前遍历，保留最小数量的块
            let mut i = 0;
            while i < pool_guard.len() {
                if pool_guard.len() <= self.config.min_blocks_per_type {
                    break;
                }

                let block = &pool_guard[i];
                if !block.is_in_use() && block.idle_duration() > timeout {
                    pool_guard.remove(i);
                    removed_count += 1;
                } else {
                    i += 1;
                }
            }
        }

        if removed_count > 0 {
            info!("Cleaned up {} idle memory blocks", removed_count);
        }

        Ok(removed_count)
    }

    /// 关闭内存池
    pub fn shutdown(&self) {
        self.running.store(false, std::sync::atomic::Ordering::SeqCst);
        self.cleanup_notify.notify_waiters();
        info!("Memory pool shutdown");
    }

    /// 预分配内存块
    fn preallocate_blocks(&self) -> Result<()> {
        for block_type in [
            BlockSize::Small,
            BlockSize::Medium,
            BlockSize::Large,
            BlockSize::ExtraLarge,
        ] {
            let default_size = block_type.default_size();
            let pool = self.pools.get(&block_type).unwrap();

            for _ in 0..self.config.prealloc_count {
                let block = unsafe { MemoryBlock::new(default_size, self.config.alignment)? };
                pool.lock().unwrap().push_back(block);
            }
        }

        info!("Preallocated {} blocks for each type", self.config.prealloc_count);
        Ok(())
    }

    /// 尝试从池中获取块
    fn try_acquire_from_pool(&self, block_type: BlockSize, size: usize) -> Result<Option<MemoryBlock>> {
        let pool = self.pools.get(&block_type).unwrap();
        let mut pool_guard = pool.lock().unwrap();

        // 查找合适大小的块
        for i in 0..pool_guard.len() {
            if pool_guard[i].size() >= size && !pool_guard[i].is_in_use() {
                let mut block = pool_guard.remove(i).unwrap();
                block.mark_used();
                return Ok(Some(block));
            }
        }

        Ok(None)
    }

    /// 归还块到池中
    fn return_to_pool(&self, block_type: BlockSize, block: MemoryBlock) -> Result<()> {
        let pool = self.pools.get(&block_type).unwrap();
        let mut pool_guard = pool.lock().unwrap();

        // 检查池是否已满
        if pool_guard.len() >= self.config.max_blocks_per_type {
            return Ok(()); // 池已满，直接丢弃
        }

        pool_guard.push_back(block);
        Ok(())
    }

    /// 检查是否可以归还到池中
    fn can_return_to_pool(&self, block_type: BlockSize) -> bool {
        let pool = self.pools.get(&block_type).unwrap();
        let pool_guard = pool.lock().unwrap();
        pool_guard.len() < self.config.max_blocks_per_type
    }

    /// 更新命中统计
    fn update_hit_stats(&self, block_type: BlockSize) {
        let mut stats = self.stats.lock().unwrap();
        let type_stats = stats.type_stats.entry(block_type).or_default();
        type_stats.hits += 1;
        stats.total_allocations += 1;
    }

    /// 更新未命中统计
    fn update_miss_stats(&self, block_type: BlockSize) {
        let mut stats = self.stats.lock().unwrap();
        let type_stats = stats.type_stats.entry(block_type).or_default();
        type_stats.misses += 1;
        stats.total_allocations += 1;
    }

    /// 更新释放统计
    fn update_deallocation_stats(&self, block_type: BlockSize) {
        let mut stats = self.stats.lock().unwrap();
        let type_stats = stats.type_stats.entry(block_type).or_default();
        type_stats.deallocations += 1;
        stats.total_deallocations += 1;
    }

    /// 启动清理任务
    fn start_cleanup_task(&self) {
        let pools = self.pools.clone();
        let config = self.config.clone();
        let running = self.running.clone();
        let cleanup_notify = self.cleanup_notify.clone();

        tokio::spawn(async move {
            let mut cleanup_interval = tokio::time::interval(Duration::from_secs(60));

            loop {
                if !running.load(std::sync::atomic::Ordering::SeqCst) {
                    break;
                }

                tokio::select! {
                    _ = cleanup_interval.tick() => {
                        // 定期清理
                        Self::perform_cleanup(&pools, &config);
                    }
                    _ = cleanup_notify.notified() => {
                        // 立即清理
                        Self::perform_cleanup(&pools, &config);
                    }
                }
            }
        });
    }

    /// 执行清理
    fn perform_cleanup(
        pools: &std::collections::HashMap<BlockSize, Arc<Mutex<VecDeque<MemoryBlock>>>>,
        config: &MemoryPoolConfig,
    ) {
        let timeout = Duration::from_secs(config.idle_timeout_seconds);
        let mut total_removed = 0;

        for (block_type, pool) in pools {
            let mut pool_guard = pool.lock().unwrap();
            let mut i = 0;

            while i < pool_guard.len() {
                if pool_guard.len() <= config.min_blocks_per_type {
                    break;
                }

                let block = &pool_guard[i];
                if !block.is_in_use() && block.idle_duration() > timeout {
                    pool_guard.remove(i);
                    total_removed += 1;
                } else {
                    i += 1;
                }
            }
        }

        if total_removed > 0 {
            info!("Background cleanup removed {} idle blocks", total_removed);
        }
    }
}

impl Drop for MemoryPool {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// 全局内存池实例
lazy_static::lazy_static! {
    static ref GLOBAL_MEMORY_POOL: Arc<MemoryPool> = {
        let config = MemoryPoolConfig::default();
        Arc::new(MemoryPool::new(config).expect("Failed to create global memory pool"))
    };
}

/// 获取全局内存池
pub fn global_memory_pool() -> Arc<MemoryPool> {
    GLOBAL_MEMORY_POOL.clone()
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::time::timeout;

    #[tokio::test]
    async fn test_memory_pool_creation() {
        let config = MemoryPoolConfig::default();
        let pool = MemoryPool::new(config).unwrap();

        let stats = pool.get_stats();
        assert_eq!(stats.total_allocations, 0);
        assert_eq!(stats.total_deallocations, 0);
    }

    #[tokio::test]
    async fn test_basic_allocate_deallocate() {
        let pool = global_memory_pool();

        // 分配小块
        let block = pool.allocate(100).unwrap();
        let block_guard = block.lock().unwrap();
        assert_eq!(block_guard.size(), 128); // 应该使用默认的小块大小
        drop(block_guard);

        // 释放
        pool.deallocate(block).unwrap();

        let stats = pool.get_stats();
        assert!(stats.total_allocations > 0);
        assert!(stats.total_deallocations > 0);
    }

    #[tokio::test]
    async fn test_different_block_sizes() {
        let pool = global_memory_pool();

        // 测试不同大小的块
        let sizes = vec![50, 300, 1500, 5000];
        let mut blocks = Vec::new();

        for size in sizes {
            let block = pool.allocate(size).unwrap();
            let block_guard = block.lock().unwrap();
            let expected_type = BlockSize::from_samples(size);
            let expected_size = size.max(expected_type.default_size()).min(expected_type.max_size());
            assert_eq!(block_guard.size(), expected_size);
            drop(block_guard);
            blocks.push(block);
        }

        // 释放所有块
        for block in blocks {
            pool.deallocate(block).unwrap();
        }
    }

    #[tokio::test]
    async fn test_pool_efficiency() {
        let config = MemoryPoolConfig {
            enable_prealloc: true,
            prealloc_count: 10,
            ..Default::default()
        };

        let pool = MemoryPool::new(config).unwrap();

        // 分配和释放相同大小的块，应该有高命中率
        for _ in 0..20 {
            let block = pool.allocate(128).unwrap();
            pool.deallocate(block).unwrap();
        }

        let stats = pool.get_stats();
        assert!(stats.hit_rate > 0.5); // 至少50%的命中率
    }

    #[tokio::test]
    async fn test_cleanup_idle_blocks() {
        let config = MemoryPoolConfig {
            idle_timeout_seconds: 1, // 1秒超时
            min_blocks_per_type: 0,
            ..Default::default()
        };

        let pool = MemoryPool::new(config).unwrap();

        // 分配一些块
        let mut blocks = Vec::new();
        for _ in 0..5 {
            blocks.push(pool.allocate(128).unwrap());
        }

        // 释放所有块
        for block in blocks {
            pool.deallocate(block).unwrap();
        }

        // 等待超时
        tokio::time::sleep(Duration::from_secs(2)).await;

        // 执行清理
        let removed = pool.cleanup_idle_blocks().unwrap();
        assert!(removed > 0);
    }

    #[tokio::test]
    async fn test_concurrent_access() {
        let pool = global_memory_pool();
        let mut handles = Vec::new();

        // 启动多个并发任务
        for i in 0..10 {
            let pool = pool.clone();
            let handle = tokio::spawn(async move {
                for j in 0..10 {
                    let size = (i + j) * 50 + 50;
                    let block = pool.allocate(size).unwrap();

                    // 模拟使用
                    tokio::time::sleep(Duration::from_millis(1)).await;

                    pool.deallocate(block).unwrap();
                }
            });
            handles.push(handle);
        }

        // 等待所有任务完成
        futures::future::join_all(handles).await;

        let stats = pool.get_stats();
        assert!(stats.total_allocations >= 100);
        assert!(stats.total_deallocations >= 100);
    }
}