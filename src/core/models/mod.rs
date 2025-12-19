//! 模型管理模块
//!
//! 该模块负责管理各种语音识别相关的模型，包括：
//! - Paraformer ASR模型
//! - VAD（语音活动检测）模型
//! - 标点恢复模型
//! - 说话人识别模型

pub mod base;
pub mod paraformer;
pub mod vad;
pub mod sensevoice;
pub mod campplus;
pub mod punc;

// Re-export main types
pub use base::{ModelExecutor, ModelType, ModelConfig, DeviceType};
pub use paraformer::ParaformerModel;
pub use vad::VADModel;
pub use sensevoice::{get_language_id, get_textnorm_id, read_tags};
pub use campplus::CampplusModel;
pub use punc::PunctuationModel;
// VADResult和SpeechSegment从api模块导出