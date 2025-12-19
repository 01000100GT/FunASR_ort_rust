//! 背压控制模块
//!
//! 实现多种策略的水位线监控和流控机制

pub mod control_system;

// 重新导出主要类型
pub use control_system::{
    BackpressureController, BackpressureConfig, BackpressureStrategy,
    WatermarkConfig, BackpressureLevel, BackpressureCommand,
    RequestInfo, BackpressureStats,
};