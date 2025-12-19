//! 高性能音频缓冲区模块
//!
//! 实现多种类型的音频缓冲区，包括无锁循环缓冲区和零拷贝缓冲区

pub mod lockfree_ring_buffer;
pub mod memory_pool;
pub mod zero_copy_buffer;

// 重新导出主要类型
pub use lockfree_ring_buffer::{
    LockfreeRingBuffer, LockfreeBufferConfig, LockfreeBufferStats,
    MemoryRegion, BatchLockfreeBuffer, BatchStats,
};

pub use memory_pool::{
    MemoryPool, MemoryPoolConfig, MemoryPoolStats, BlockSize,
    MemoryBlock, TypeStats, global_memory_pool,
};

pub use zero_copy_buffer::{
    SharedAudioBuffer, BufferView, BufferViewConfig, MultiViewAudioBuffer,
    ReadMode, WriteMode, ZeroCopyStats,
};