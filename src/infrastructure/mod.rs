//! 基础设施模块
//!
//! 提供基础支撑功能，包括错误处理、配置管理、日志等

pub mod error;

// Re-export
pub use error::{FunASRError, Result};