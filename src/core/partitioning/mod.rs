//! 智能音频分区策略
//!
//! 实现高效的音频分区算法，支持大规模音频文件的并行处理

pub mod strategies;
pub mod partitioner;
pub mod scheduler;

// 重新导出主要类型
pub use strategies::{PartitionStrategy, AudioPartition, PartitionConfig};
pub use partitioner::{AudioPartitioner, PartitioningStats};
pub use scheduler::{PartitionScheduler, SchedulingStrategy, TaskPriority};