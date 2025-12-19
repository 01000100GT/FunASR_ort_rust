//! 音频处理模块
//!
//! 提供音频处理相关的核心功能，包括自适应缓冲区计算等

pub mod adaptive_buffer;

// 重新导出主要类型
pub use adaptive_buffer::*;