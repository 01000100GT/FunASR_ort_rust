//! 延迟管理和补偿模块
//!
//! 实现动态延迟计算、补偿和实时性能监控

pub mod delay_compensator;

// 重新导出主要类型
pub use delay_compensator::{
    DelayCompensator, DelayCompensatorConfig, DelayMeasurement, DelayStats,
    PredictionAlgorithm, CompensationStrategy,
};