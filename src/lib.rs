//! FunASR - 功能强大的自动语音识别系统
//!
//! 这是一个基于Rust和ONNX Runtime的高性能语音识别库，
//! 支持实时语音转写、批量音频处理等功能。
//!
//! # 主要特性
//!
//! - 高性能：基于ONNX Runtime优化推理
//! - 实时处理：支持流式语音识别
//! - 多模型：支持Paraformer、VAD、标点恢复等多种模型
//! - 易于集成：提供简洁的API接口
//!
//! # 快速开始
//!
//! ```rust
//! use funasr_ort_rust::{AutoModel, ASRConfig};
//!
//! #[tokio::main]
//! async fn main() -> Result<(), Box<dyn std::error::Error>> {
//!     // 创建ASR配置
//!     let config = ASRConfig::default()
//!         .with_model_path("path/to/paraformer_model.onnx")
//!         .with_vad_path("path/to/vad_model.onnx");
//!
//!     // 初始化模型
//!     let model = AutoModel::new(config).await?;
//!
//!     // 识别音频文件
//!     let result = model.recognize_file("audio.wav").await?;
//!     println!("识别结果: {}", result.text);
//!
//!     Ok(())
//! }
//! ```

pub mod api;
pub mod core;
pub mod infrastructure;
pub mod services;

#[cfg(test)]
pub mod test_mp3;

// Re-export main types for convenience
pub use api::{AutoModel, AutoModelConfig, ASRConfig, ModelInfo};
pub use api::types::*;
pub use infrastructure::error::{FunASRError, Result};
pub use services::{ResamplingStrategy, ResamplingConfig};
pub use core::actors::{BatchActorManager, LoadBalancingStrategy, ActorPool, ActorPoolConfig, ActorPoolStats};
pub use core::partitioning::{PartitionStrategy, PartitionConfig, AudioPartition, AudioPartitioner, PartitioningStats};

/// 库版本信息
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// 默认采样率
pub const DEFAULT_SAMPLE_RATE: u32 = 16000;

/// 默认帧大小（毫秒）
pub const DEFAULT_FRAME_SIZE_MS: u32 = 25;

/// 默认帧偏移（毫秒）
pub const DEFAULT_FRAME_SHIFT_MS: u32 = 10;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_version() {
        assert!(!VERSION.is_empty());
    }

    #[test]
    fn test_constants() {
        assert_eq!(DEFAULT_SAMPLE_RATE, 16000);
        assert_eq!(DEFAULT_FRAME_SIZE_MS, 25);
        assert_eq!(DEFAULT_FRAME_SHIFT_MS, 10);
    }
}