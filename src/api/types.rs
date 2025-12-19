//! 公共类型定义
//!
//! 定义了FunASR系统中使用的主要数据结构和类型

use std::collections::HashMap;
use std::path::Path;
use serde::{Deserialize, Serialize};

// 重新导出基础设施层的错误类型
pub use crate::infrastructure::error::{FunASRError, Result};

/// 语音识别结果
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ASRResult {
    /// 识别的文本
    pub text: String,
    /// 时间戳信息（可选）
    pub timestamps: Option<Vec<(f32, f32)>>,
    /// 说话人标签（可选）
    pub speaker_labels: Option<Vec<usize>>,
    /// 置信度分数
    pub confidence: f32,
    /// 说话人ID（如果使用说话人识别）
    pub speaker_id: Option<u32>,
    /// 处理时间
    pub processing_time: std::time::Duration,
}

/// 时间戳信息
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Timestamp {
    /// 开始时间（秒）
    pub start: f32,
    /// 结束时间（秒）
    pub end: f32,
    /// 对应的文本片段
    pub text: String,
    /// 置信度
    pub confidence: f32,
}

/// VAD（语音活动检测）结果
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VADResult {
    /// 语音片段列表
    pub segments: Vec<SpeechSegment>,
    /// 是否包含语音
    pub has_speech: bool,
    /// 总语音时长
    pub total_speech_duration: f32,
}

/// 语音片段
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeechSegment {
    /// 开始时间
    pub start: f32,
    /// 结束时间
    pub end: f32,
    /// 语音能量
    pub energy: f32,
}

/// 标点恢复结果
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PunctuationResult {
    /// 带标点的文本
    pub text: String,
    /// 标点信息
    pub punctuations: Vec<PunctuationInfo>,
}

/// 标点信息
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PunctuationInfo {
    /// 标点符号位置
    pub position: usize,
    /// 标点符号
    pub punctuation: String,
    /// 标点置信度
    pub confidence: f32,
}

/// 说话人识别结果
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeakerDiarizationResult {
    /// 说话人片段
    pub segments: Vec<SpeakerSegment>,
    /// 说话人数量
    pub num_speakers: u32,
    /// 说话人嵌入向量（可选）
    pub embeddings: Option<HashMap<u32, Vec<f32>>>,
}

/// 说话人片段
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeakerSegment {
    /// 开始时间
    pub start: f32,
    /// 结束时间
    pub end: f32,
    /// 说话人ID
    pub speaker_id: u32,
    /// 置信度
    pub confidence: f32,
}

/// 音频配置
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioConfig {
    /// 采样率
    pub sample_rate: u32,
    /// 通道数
    pub channels: u16,
    /// 位深度
    pub bit_depth: u16,
    /// 是否需要重采样到16kHz
    pub resample: bool,
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            sample_rate: 16000,
            channels: 1,
            bit_depth: 16,
            resample: true,
        }
    }
}

/// 模型配置
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    /// 模型路径
    pub model_path: String,
    /// 模型名称
    pub model_name: String,
    /// 设备类型（cpu/cuda）
    pub device: String,
    /// 批处理大小
    pub batch_size: usize,
    /// 是否使用量化模型
    pub quantized: bool,
    /// 目标语言 (auto, zh, en, yue, ja, ko, nospeech)
    pub language: Option<String>,
    /// 文本规范化选项 (woitn: without inverse text normalization, witn: with inverse text normalization)
    pub textnorm: Option<String>,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            model_path: "".to_string(),
            model_name: "paraformer".to_string(),
            device: "cpu".to_string(),
            batch_size: 1,
            quantized: true,
            language: None,
            textnorm: None,
        }
    }
}

/// FunASR配置
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunASRConfig {
    /// 音频配置
    pub audio: AudioConfig,
    /// Paraformer模型配置
    pub asr_model: ModelConfig,
    /// VAD模型配置
    pub vad_model: Option<ModelConfig>,
    /// 标点恢复模型配置
    pub punc_model: Option<ModelConfig>,
    /// 说话人识别模型配置
    pub speaker_model: Option<ModelConfig>,
    /// 是否启用VAD
    pub enable_vad: bool,
    /// 是否启用标点恢复
    pub enable_punc: bool,
    /// 是否启用说话人识别
    pub enable_speaker: bool,
}

impl Default for FunASRConfig {
    fn default() -> Self {
        Self {
            audio: AudioConfig::default(),
            asr_model: ModelConfig {
                model_path: "resources/models/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-onnx".to_string(),
                model_name: "paraformer".to_string(),
                device: "cpu".to_string(),
                batch_size: 1,
                quantized: true,
                language: None,
                textnorm: None,
            },
            vad_model: None,
            punc_model: None,
            speaker_model: None,
            enable_vad: true,
            enable_punc: true,
            enable_speaker: false,
        }
    }
}

/// 处理模式
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProcessMode {
    /// 离线模式（处理完整音频）
    Offline,
    /// 在线模式（流式处理）
    Online,
    /// 批处理模式
    Batch,
}

// 重新导出core层的DeviceType以保持一致性
pub use crate::core::models::base::DeviceType;

/// 音频格式
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioFormat {
    /// WAV格式
    WAV,
    /// MP3格式
    MP3,
    /// FLAC格式
    FLAC,
    /// AAC格式
    AAC,
    /// OGG格式
    OGG,
}

impl AudioFormat {
    /// 从文件路径推断音频格式
    pub fn from_path<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref();
        match path.extension().and_then(|s| s.to_str()) {
            Some("wav") => Ok(AudioFormat::WAV),
            Some("mp3") => Ok(AudioFormat::MP3),
            Some("flac") => Ok(AudioFormat::FLAC),
            Some("aac") => Ok(AudioFormat::AAC),
            Some("ogg") => Ok(AudioFormat::OGG),
            _ => Err(FunASRError::UnsupportedAudioFormat(
                path.extension().and_then(|s| s.to_str()).unwrap_or("unknown").to_string()
            )),
        }
    }
}

/// 模型统计信息
#[derive(Debug, Clone)]
pub struct ModelStats {
    /// 总请求数
    pub total_requests: u64,
    /// 成功请求数
    pub successful_requests: u64,
    /// 失败请求数
    pub failed_requests: u64,
    /// 总处理时间
    pub total_processing_time: std::time::Duration,
    /// 平均处理时间
    pub avg_processing_time: std::time::Duration,
    /// 最后更新时间
    pub last_update: std::time::Instant,
    /// 内存使用量（字节）
    pub memory_usage_bytes: u64,
    /// 模型加载时间
    pub model_load_time: std::time::Duration,
}

impl Default for ModelStats {
    fn default() -> Self {
        Self {
            total_requests: 0,
            successful_requests: 0,
            failed_requests: 0,
            total_processing_time: std::time::Duration::ZERO,
            avg_processing_time: std::time::Duration::ZERO,
            last_update: std::time::Instant::now(),
            memory_usage_bytes: 0,
            model_load_time: std::time::Duration::ZERO,
        }
    }
}

impl ModelStats {
    /// 更新统计信息
    pub fn update(&mut self, processing_time: std::time::Duration, success: bool) {
        self.total_requests += 1;
        self.total_processing_time += processing_time;

        if success {
            self.successful_requests += 1;
        } else {
            self.failed_requests += 1;
        }

        // 重新计算平均时间
        if self.total_requests > 0 {
            self.avg_processing_time = self.total_processing_time / self.total_requests as u32;
        }

        self.last_update = std::time::Instant::now();
    }

    /// 获取成功率
    pub fn success_rate(&self) -> f64 {
        if self.total_requests > 0 {
            self.successful_requests as f64 / self.total_requests as f64
        } else {
            0.0
        }
    }

    /// 获取QPS（每秒请求数）
    pub fn qps(&self) -> f64 {
        let elapsed = self.last_update.elapsed();
        if elapsed.as_secs() > 0 {
            self.total_requests as f64 / elapsed.as_secs_f64()
        } else {
            0.0
        }
    }
}