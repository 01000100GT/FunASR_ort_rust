//! FunASR Core Module
//!
//! 核心模块提供FunASR的核心功能，包括模型管理、特征提取、推理引擎等

pub mod features;
pub mod inference;
pub mod models;
pub mod partitioning;
pub mod pipeline;
pub mod processing;
pub mod actors;
pub mod streaming;
pub mod buffering;
pub mod latency;
pub mod scheduler;
pub mod backpressure;

// 重新导出主要类型
pub use features::*;
pub use inference::*;
pub use models::*;
pub use pipeline::*;
pub use processing::*;
pub use actors::*;