//! 实时任务调度模块
//!
//! 实现优先级队列和CPU亲和性的实时任务调度系统

pub mod real_time_scheduler;

// 重新导出主要类型
pub use real_time_scheduler::{
    RealTimeScheduler, SchedulerConfig, TaskConfig, TaskPriority, TaskInfo,
    TaskState, TaskResult, SchedulerStats, CPUAffinity, AffinityMode,
    SchedulingStrategy,
};