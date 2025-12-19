//! API模块
//!
//! 提供对外的公共API接口

pub mod auto_model;
pub mod types;

// Re-export main types with aliases for backward compatibility
pub use auto_model::{AutoModel, AutoModelConfig, ModelInfo};
pub use crate::services::ASRConfig;
pub use types::{
    ASRResult, Timestamp, VADResult, SpeechSegment,
    PunctuationResult, PunctuationInfo,
    SpeakerDiarizationResult, SpeakerSegment,
    AudioConfig, ModelConfig, FunASRConfig,
    ProcessMode, DeviceType, AudioFormat, ModelStats
};