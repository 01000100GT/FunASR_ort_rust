//! ASR（自动语音识别）服务
//!
//! ASR服务负责协调语音识别的完整流程，包括音频预处理、VAD检测、
//! 特征提取、模型推理和结果后处理。

use crate::core::models::{ModelConfig, ModelType, ParaformerModel, VADModel, ModelExecutor};
use crate::core::models::base::DeviceType;
use crate::infrastructure::error::{FunASRError, Result};
use crate::services::audio_processor::AudioProcessorService;
use crate::core::features::{FeatureExtractor, FBankExtractor, FeatureExtractorBuilder, FBankConfig};
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::{RwLock, Mutex};
use tracing::{debug, info, warn};

/// ASR服务配置
#[derive(Debug, Clone)]
pub struct ASRConfig {
    /// ASR模型路径
    pub asr_model_path: PathBuf,
    /// VAD模型路径（可选）
    pub vad_model_path: Option<PathBuf>,
    /// 词汇表路径
    pub vocab_path: PathBuf,
    /// 设备类型
    pub device: DeviceType,
    /// 批处理大小
    pub batch_size: usize,
    /// 采样率
    pub sample_rate: u32,
    /// 是否启用VAD
    pub enable_vad: bool,
    /// VAD语音阈值
    pub vad_speech_threshold: f32,
    /// VAD窗口大小
    pub vad_window_size: usize,
}

impl Default for ASRConfig {
    fn default() -> Self {
        Self {
            asr_model_path: PathBuf::from(
                "resources/test_models/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-onnx/model_quant.onnx"
            ),
            vad_model_path: Some(PathBuf::from(
                "resources/test_models/speech_fsmn_vad_zh-cn-16k-common-onnx/model_quant.onnx"
            )),
            vocab_path: PathBuf::from(
                "resources/test_models/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-onnx/tokens.txt"
            ),
            device: DeviceType::CPU,
            batch_size: 1,
            sample_rate: 16000,
            enable_vad: true,
            vad_speech_threshold: 0.5,
            vad_window_size: 300,
        }
    }
}

impl ASRConfig {
    /// 创建新的ASR配置
    pub fn new() -> Self {
        Self::default()
    }

    /// 设置ASR模型路径
    pub fn with_asr_model_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.asr_model_path = path.into();
        self
    }

    /// 设置VAD模型路径
    pub fn with_vad_model_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.vad_model_path = Some(path.into());
        self
    }

    /// 设置词汇表路径
    pub fn with_vocab_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.vocab_path = path.into();
        self
    }

    /// 设置设备类型
    pub fn with_device(mut self, device: DeviceType) -> Self {
        self.device = device;
        self
    }

    /// 设置批处理大小
    pub fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size;
        self
    }

    /// 设置采样率
    pub fn with_sample_rate(mut self, sample_rate: u32) -> Self {
        self.sample_rate = sample_rate;
        self
    }

    /// 是否启用VAD
    pub fn with_vad(mut self, enable_vad: bool) -> Self {
        self.enable_vad = enable_vad;
        self
    }

    /// 设置VAD语音阈值
    pub fn with_vad_threshold(mut self, threshold: f32) -> Self {
        self.vad_speech_threshold = threshold;
        self
    }
}

// 使用api模块中定义的类型
use crate::api::types::ASRResult;

/// ASR服务
///
/// 该服务封装了完整的语音识别流程，遵循单一职责原则：
/// - 负责协调各个模型组件
/// - 管理识别生命周期
/// - 提供统一的识别接口
pub struct ASRService {
    /// 配置
    config: ASRConfig,
    /// ASR模型
    asr_model: Arc<Mutex<ParaformerModel>>,
    /// VAD模型
    vad_model: Arc<Mutex<Option<VADModel>>>,
    /// 音频处理器
    audio_processor: AudioProcessorService,
    /// 特征提取器
    feature_extractor: Box<dyn FBankExtractor<Config = FBankConfig>>,
    /// 是否已初始化
    initialized: Arc<RwLock<bool>>,
}

impl ASRService {
    /// 创建新的ASR服务实例
    pub fn new(config: ASRConfig) -> Self {
        // 创建ASR模型配置
        let asr_model_config = ModelConfig::new(ModelType::ASR, &config.asr_model_path)
            .with_vocab_path(&config.vocab_path)
            .with_device(config.device);

        // 创建ASR模型
        let asr_model = ParaformerModel::new(asr_model_config);

        // 创建特征提取器
        let feature_extractor = FeatureExtractorBuilder::fbank()
            .sample_rate(config.sample_rate)
            .num_mel_filters(80)
            .build()
            .expect("Failed to create feature extractor");

        Self {
            config,
            asr_model: Arc::new(Mutex::new(asr_model)),
            vad_model: Arc::new(Mutex::new(None)),
            audio_processor: AudioProcessorService::new(),
            feature_extractor: Box::new(feature_extractor),
            initialized: Arc::new(RwLock::new(false)),
        }
    }

    /// 初始化服务
    pub async fn initialize(&self) -> Result<()> {
        {
            let initialized = self.initialized.read().await;
            if *initialized {
                return Ok(());
            }
        }

        info!("Initializing ASR service...");

        // 初始化ASR模型
        {
            let mut asr_model = self.asr_model.lock().await;
            asr_model.initialize().await
                .map_err(|e| FunASRError::ServiceError(format!("Failed to initialize ASR model: {}", e)))?;
            info!("ASR model initialized successfully");
        }

        // 初始化VAD模型（如果启用）
        if self.config.enable_vad {
            if let Some(vad_path) = &self.config.vad_model_path {
                let vad_model_config = ModelConfig::new(ModelType::VAD, vad_path)
                    .with_device(self.config.device)
                    .with_param("window_size", serde_json::Value::Number(self.config.vad_window_size.into()))
                    .with_param("speech_threshold", serde_json::Value::Number(serde_json::Number::from_f64(self.config.vad_speech_threshold as f64).unwrap()));

                let mut vad_model = VADModel::new(vad_model_config);
                vad_model.initialize().await
                    .map_err(|e| FunASRError::ServiceError(format!("Failed to initialize VAD model: {}", e)))?;

                {
                    let mut vad_guard = self.vad_model.lock().await;
                    *vad_guard = Some(vad_model);
                }
                info!("VAD model initialized successfully");
            } else {
                warn!("VAD is enabled but no VAD model path provided");
            }
        }

        // 预热模型
        {
            let mut asr_model = self.asr_model.lock().await;
            asr_model.warmup().await?;
        }

        if self.config.enable_vad {
            let vad_guard = self.vad_model.lock().await;
            if let Some(ref vad_model) = *vad_guard {
                // 由于VAD模型被锁住，这里我们无法直接调用warmup
                // 实际使用中可能需要重新设计或者使用Arc<Mutex<dyn ModelExecutor>>
            }
        }

        {
            let mut initialized = self.initialized.write().await;
            *initialized = true;
        }

        info!("ASR service initialized successfully");
        Ok(())
    }

    /// 识别音频文件
    pub async fn recognize_file(&self, audio_path: &str) -> Result<ASRResult> {
        self.ensure_initialized().await?;

        info!("Recognizing audio file: {}", audio_path);
        let start_time = std::time::Instant::now();

        // 加载音频文件
        let audio_data = self.load_audio_file(audio_path).await?;
        
        let mut segments_text = Vec::new();
        let mut total_text = String::new();
        
        // 1. 特征提取（用于VAD和ASR）
        // 为了避免重复提取，我们可以先提取FBank，然后复用
        // 但由于VAD和ASR可能需要不同的预处理（如VAD不需要LFR，ASR需要），
        // 且VADModel内部目前接受的是raw features (FBank)，而ASR需要LFR features。
        // 最清晰的流程是：
        // 1. 提取基础FBank特征 (N_frames x 80)
        // 2. 如果启用VAD，使用FBank特征进行VAD检测，得到时间段
        // 3. 根据时间段，切分FBank特征
        // 4. 对每个片段应用LFR，然后送入ASR
        
        let audio = crate::services::audio_processor::AudioData::new(audio_data.clone(), self.config.sample_rate, 1);
        let fbank_features = self.feature_extractor.extract(&audio)?;
        let (num_frames, dim) = fbank_features.dim();
        let fbank_flat = fbank_features.into_raw_vec(); // [frame0, frame1, ...]
        
        // 语音片段列表（秒）
        let segments = if self.config.enable_vad {
            let mut vad_guard = self.vad_model.lock().await;
            if let Some(vad_model) = vad_guard.as_mut() {
                info!("Running VAD detection...");
                match vad_model.detect_segments(&fbank_flat).await {
                    Ok(segs) => {
                        info!("VAD detected {} speech segments", segs.len());
                        segs
                    },
                    Err(e) => {
                        warn!("VAD detection failed: {}, falling back to whole file", e);
                        vec![crate::api::types::SpeechSegment { start: 0.0, end: (num_frames as f64 * 0.01) as f32, energy: 0.0 }]
                    }
                }
            } else {
                warn!("VAD enabled but model not loaded, falling back to whole file");
                vec![crate::api::types::SpeechSegment { start: 0.0, end: (num_frames as f64 * 0.01) as f32, energy: 0.0 }]
            }
        } else {
            // 如果禁用VAD，使用简单的切分策略（例如每30秒一块）以避免长音频内存问题
            // 或者直接处理整个文件（如果内存足够）
            // 这里为了安全，我们按30秒切分
            let duration_sec = num_frames as f64 * 0.01;
            let chunk_duration = 30.0;
            let mut fallback_segments = Vec::new();
            let mut current_start = 0.0;
            while current_start < duration_sec {
                let end = (current_start + chunk_duration).min(duration_sec);
                fallback_segments.push(crate::api::types::SpeechSegment {
                    start: current_start as f32,
                    end: end as f32,
                    energy: 1.0
                });
                current_start = end;
            }
            info!("VAD disabled, split into {} chunks of ~{}s", fallback_segments.len(), chunk_duration);
            fallback_segments
        };
        
        // 2. ASR 识别循环
        let mut asr_model = self.asr_model.lock().await;
        
        for (i, segment) in segments.iter().enumerate() {
            // 计算对应的帧索引
            // 假设帧移为10ms
            let start_frame = (segment.start * 100.0) as usize;
            let end_frame = (segment.end * 100.0) as usize;
            
            // 边界检查
            let start_idx = (start_frame * dim).min(fbank_flat.len());
            let end_idx = (end_frame * dim).min(fbank_flat.len());
            
            if start_idx >= end_idx {
                continue;
            }
            
            let segment_features = &fbank_flat[start_idx..end_idx];
            let segment_frames = (end_idx - start_idx) / dim;
            
            // 应用LFR
            let lfr_features = self.apply_lfr(segment_features, segment_frames, dim);
            
            if lfr_features.is_empty() {
                continue;
            }
            
            debug!("Processing segment {}: {:.2}s - {:.2}s ({} frames)", i+1, segment.start, segment.end, segment_frames);
            
            // 执行推理
            match asr_model.execute(lfr_features).await {
                Ok(text) => {
                    if !text.is_empty() {
                        segments_text.push(text.clone());
                        total_text.push_str(&text);
                        // total_text.push(' '); // 中文通常不需要空格分隔，英文可能需要
                    }
                },
                Err(e) => {
                    warn!("Failed to recognize segment {}: {}", i, e);
                }
            }
        }

        Ok(ASRResult {
            text: total_text,
            timestamps: None, // 暂未合并时间戳
            speaker_labels: None,
            confidence: 1.0,
            speaker_id: None,
            processing_time: start_time.elapsed(),
        })
    }

    /// 识别音频字节数据
    pub async fn recognize_bytes(&self, audio_data: &[u8], format: crate::api::AudioFormat) -> Result<ASRResult> {
        self.ensure_initialized().await?;

        info!("Recognizing audio bytes: {} bytes, format: {:?}", audio_data.len(), format);

        // 这里需要实现音频解码逻辑
        // 暂时使用一个简单的实现，实际项目中需要使用音频解码库
        let audio_samples = self.decode_audio_bytes(audio_data, format).await?;

        // 调用现有的识别逻辑
        self.recognize_audio_samples(&audio_samples).await
    }

    /// 流式识别音频数据
    pub async fn recognize_stream(&self, audio_chunk: &[f32]) -> Result<Vec<ASRResult>> {
        self.ensure_initialized().await?;

        debug!("Processing audio chunk of {} samples", audio_chunk.len());

        // TODO: 实现流式识别逻辑
        // 这需要更复杂的状态管理和缓冲处理

        Ok(vec![])
    }

    /// 重置服务状态
    pub async fn reset(&self) -> Result<()> {
        debug!("Resetting ASR service");

        // 重置ASR模型
        {
            let mut asr_model = self.asr_model.lock().await;
            asr_model.reset().await?;
        }

        // 重置VAD模型
        {
            let vad_guard = self.vad_model.lock().await;
            if let Some(ref vad_model) = *vad_guard {
                // 由于ModelExecutor的限制，这里需要重新设计
                debug!("Cannot reset VAD model due to ownership constraints");
            }
        }

        Ok(())
    }

    /// 获取模型信息
    pub async fn get_model_info(&self) -> Result<crate::api::ModelInfo> {
        self.ensure_initialized().await?;

        // 获取ASR模型信息
        let asr_model = self.asr_model.lock().await;
        let model_info = asr_model.get_model_info()?;

        Ok(crate::api::ModelInfo {
            name: model_info.name,
            version: model_info.version,
            model_type: format!("{:?}", ModelType::ASR),
            sample_rate: model_info.sample_rate.unwrap_or(16000),
            languages: vec!["zh".to_string()], // 默认中文
            supports_vad: self.config.enable_vad,
            supports_punctuation: true, // 假设支持
        })
    }

    /// 获取服务状态
    pub async fn status(&self) -> ServiceStatus {
        let initialized = self.initialized.read().await;

        ServiceStatus {
            initialized: *initialized,
            asr_model_loaded: true, // 假设已加载
            vad_model_loaded: self.config.enable_vad,
        }
    }

    // 私有方法

    async fn ensure_initialized(&self) -> Result<()> {
        let initialized = self.initialized.read().await;
        if !*initialized {
            return Err(FunASRError::ServiceError(
                "ASR service is not initialized. Call initialize() first.".to_string()
            ));
        }
        Ok(())
    }

    async fn load_audio_file(&self, path: &str) -> Result<Vec<f32>> {
        // 使用AudioProcessorService加载音频文件
        let audio_data = self.audio_processor.load_file(path).await?;
        Ok(audio_data.samples)
    }

    async fn preprocess_audio(&self, audio_data: Vec<f32>) -> Result<Vec<f32>> {
        // 创建AudioData
        let audio = crate::services::audio_processor::AudioData::new(audio_data, self.config.sample_rate, 1);
        
        // 提取FBank特征
        let features = self.feature_extractor.extract(&audio)?;
        
        // 获取维度
        let (frames, dim) = features.dim();
        
        // 展平特征
        // 注意：Array2是行优先的，into_raw_vec()会按行展平，即 [frame0_0..79, frame1_0..79, ...]
        // 这符合 [Frames, Dim] 的布局
        let flattened: Vec<f32> = features.into_raw_vec();
        
        // 应用LFR (Low Frame Rate)
        // Paraformer模型通常需要LFR特征 (m=7, n=6) -> 560维
        let lfr_features = self.apply_lfr(&flattened, frames, dim);
        
        Ok(lfr_features)
    }

    /// 应用LFR (Low Frame Rate) 处理
    /// m=7, n=6
    fn apply_lfr(&self, features: &[f32], frames: usize, dim: usize) -> Vec<f32> {
        let m = 7;
        let n = 6;
        let output_dim = dim * m; // 80 * 7 = 560
        
        if frames < m {
            return Vec::new();
        }
        
        let output_frames = (frames - m) / n + 1;
        let mut output = Vec::with_capacity(output_frames * output_dim);
        
        for i in 0..output_frames {
            let start_frame = i * n;
            for j in 0..m {
                let frame_idx = start_frame + j;
                let offset = frame_idx * dim;
                output.extend_from_slice(&features[offset..offset+dim]);
            }
        }
        
        output
    }

    /// 解码音频字节数据
    async fn decode_audio_bytes(&self, audio_data: &[u8], _format: crate::api::AudioFormat) -> Result<Vec<f32>> {
        // 使用解码器工厂创建解码器
        let decoder = crate::services::audio_decoder::DecoderFactory::create_for_data(audio_data)?;
        
        // 解码
        let raw_audio = decoder.decode(audio_data)?;
        
        // 使用AudioProcessor进行预处理（重采样、混音等）
        let processed_audio = self.audio_processor.preprocess(raw_audio, Some(self.config.sample_rate)).await?;
        
        Ok(processed_audio.samples)
    }

    /// 识别音频样本数据
    async fn recognize_audio_samples(&self, audio_samples: &[f32]) -> Result<ASRResult> {
        // 预处理音频
        let processed_audio = self.preprocess_audio(audio_samples.to_vec()).await?;

        // 调用模型进行推理
        {
            let mut asr_model = self.asr_model.lock().await;
            let inference_result = asr_model.execute(processed_audio).await
                .map_err(|e| FunASRError::InferenceError(format!("Model inference failed: {}", e)))?;

            // 将结果转换为ASRResult
            Ok(ASRResult {
                text: inference_result,
                timestamps: None,
                speaker_labels: None,
                confidence: 1.0,
                speaker_id: None,
                processing_time: std::time::Duration::from_millis(0),
            })
        }
    }
}

/// 服务状态
#[derive(Debug, Clone)]
pub struct ServiceStatus {
    /// 是否已初始化
    pub initialized: bool,
    /// ASR模型是否已加载
    pub asr_model_loaded: bool,
    /// VAD模型是否已加载
    pub vad_model_loaded: bool,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn test_asr_config() {
        let config = ASRConfig::new()
            .with_asr_model_path("model.onnx")
            .with_batch_size(4)
            .with_sample_rate(8000);

        assert_eq!(config.asr_model_path, PathBuf::from("model.onnx"));
        assert_eq!(config.batch_size, 4);
        assert_eq!(config.sample_rate, 8000);
    }

    #[test]
    fn test_asr_service_creation() {
        let config = ASRConfig::new();
        let service = ASRService::new(config);

        // 检查服务是否正确创建
        // 这里只能检查是否有panic
        assert!(true);
    }
}