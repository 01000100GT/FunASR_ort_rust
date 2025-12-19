//! 服务层模块
//!
//! 服务层负责协调各个组件，提供高级的业务逻辑接口。
//! 遵循单一职责原则，每个服务专注于特定的功能领域。

pub mod asr;
pub mod audio_processor;
pub mod audio_decoder;
pub mod resampler;
pub mod batch_resampler;

// Re-export main services
pub use asr::{ASRService, ASRConfig};
pub use audio_processor::AudioProcessorService;
pub use audio_decoder::{AudioDecoder, DecoderFactory, WavDecoder, SymphoniaDecoder, UniversalDecoder, SymphoniaUniversalDecoder};
pub use resampler::{RubatoResampler, ResamplingStrategy, ResamplingConfig, BatchResampler};
pub use batch_resampler::{
    EnhancedBatchResampler, BatchResamplingConfig, BatchStrategy, PerformanceStats
};