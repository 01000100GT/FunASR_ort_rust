//! AutoModel - 自动模型管理
//!
//! 提供统一的模型加载和管理接口

use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::services::{ASRService, ASRConfig};
use crate::infrastructure::error::{Result, FunASRError};
use crate::api::{ASRResult, ModelStats, DeviceType, AudioFormat};


/// AutoModel配置
#[derive(Debug, Clone)]
pub struct AutoModelConfig {
    /// ASR服务配置
    pub service_config: ASRConfig,
    /// 是否启用统计
    pub enable_stats: bool,
}

impl Default for AutoModelConfig {
    fn default() -> Self {
        Self {
            service_config: ASRConfig::default(),
            enable_stats: true,
        }
    }
}

impl AutoModelConfig {
    /// 设置模型路径
    pub fn with_model_path<P: AsRef<Path>>(mut self, path: P) -> Self {
        self.service_config.asr_model_path = path.as_ref().to_path_buf();
        self
    }

    /// 设置VAD模型路径
    pub fn with_vad_path<P: AsRef<Path>>(mut self, path: Option<P>) -> Self {
        self.service_config.vad_model_path = path.map(|p| p.as_ref().to_path_buf());
        self
    }

    /// 设置设备类型
    pub fn with_device(mut self, device: DeviceType) -> Self {
        self.service_config.device = device;
        self
    }

    /// 设置采样率
    pub fn with_sample_rate(mut self, sample_rate: u32) -> Self {
        self.service_config.sample_rate = sample_rate;
        self
    }

    /// 设置批处理大小
    pub fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.service_config.batch_size = batch_size;
        self
    }

    /// 设置启用VAD
    pub fn with_enable_vad(mut self, enable: bool) -> Self {
        self.service_config.enable_vad = enable;
        self
    }

    /// 设置VAD阈值
    pub fn with_vad_threshold(mut self, threshold: f32) -> Self {
        self.service_config.vad_speech_threshold = threshold;
        self
    }

    /// 设置是否启用统计
    pub fn with_enable_stats(mut self, enable: bool) -> Self {
        self.enable_stats = enable;
        self
    }
}

/// 自动模型管理器
pub struct AutoModel {
    /// ASR服务实例
    asr_service: Arc<ASRService>,
    /// 统计信息
    stats: Arc<Mutex<ModelStats>>,
    /// 是否启用统计
    enable_stats: bool,
}

/// 模型信息
#[derive(Debug, Clone)]
pub struct ModelInfo {
    /// 模型名称
    pub name: String,
    /// 模型版本
    pub version: String,
    /// 模型类型
    pub model_type: String,
    /// 输入采样率
    pub sample_rate: u32,
    /// 支持的语言
    pub languages: Vec<String>,
    /// 是否支持VAD
    pub supports_vad: bool,
    /// 是否支持标点恢复
    pub supports_punctuation: bool,
}

/// AutoModel构造函数
impl AutoModel {
    /// 创建新的AutoModel实例
    pub async fn new(config: AutoModelConfig) -> Result<Self> {
        // 创建ASR服务
        let asr_service = ASRService::new(config.service_config);
        asr_service.initialize().await?;

        Ok(Self {
            asr_service: Arc::new(asr_service),
            stats: Arc::new(Mutex::new(ModelStats::default())),
            enable_stats: config.enable_stats,
        })
    }

    /// 识别音频文件
    pub async fn recognize_file<P: AsRef<Path>>(&self, file_path: P) -> Result<ASRResult> {
        let start_time = Instant::now();

        // 将Path转换为字符串
        let path_str = file_path.as_ref().to_string_lossy();

        // 识别音频文件
        let result = self.asr_service.recognize_file(&path_str).await?;
        let processing_time = start_time.elapsed();

        // 更新统计信息
        if self.enable_stats {
            let mut stats = self.stats.lock().unwrap();
            stats.update(processing_time, true);
        }

        Ok(ASRResult {
            text: result.text,
            timestamps: result.timestamps,
            speaker_labels: None, // TODO: 从服务层获取
            confidence: result.confidence,
            speaker_id: None,     // TODO: 从服务层获取
            processing_time,
        })
    }

    /// 识别音频字节数据
    pub async fn recognize_bytes(&self, audio_data: &[u8], format: AudioFormat) -> Result<ASRResult> {
        let start_time = Instant::now();

        // 识别音频字节数据
        let result = self.asr_service.recognize_bytes(audio_data, format).await?;
        let processing_time = start_time.elapsed();

        // 更新统计信息
        if self.enable_stats {
            let mut stats = self.stats.lock().unwrap();
            stats.update(processing_time, true);
        }

        Ok(ASRResult {
            text: result.text,
            timestamps: result.timestamps,
            speaker_labels: None, // TODO: 从服务层获取
            confidence: result.confidence,
            speaker_id: None,     // TODO: 从服务层获取
            processing_time,
        })
    }

    /// 流式识别音频数据
    pub async fn recognize_stream(&self, audio_chunk: &[f32]) -> Result<Vec<ASRResult>> {
        self.asr_service.recognize_stream(audio_chunk).await
    }

    /// 使用默认配置创建AutoModel
    pub async fn default() -> Result<Self> {
        Self::new(AutoModelConfig::default()).await
    }

    /// 从ASRConfig创建AutoModel（兼容示例代码）
    pub async fn from_asr_config(asr_config: ASRConfig) -> Result<Self> {
        let auto_config = AutoModelConfig {
            service_config: asr_config,
            enable_stats: true,
        };
        Self::new(auto_config).await
    }

    
    /// 从模型路径创建AutoModel
    pub async fn from_model_path<P: AsRef<Path>>(model_path: P) -> Result<Self> {
        let config = AutoModelConfig::default()
            .with_model_path(model_path);
        Self::new(config).await
    }

    /// 创建启用GPU的AutoModel
    pub async fn with_gpu(gpu_device: Option<u32>) -> Result<Self> {
        let device = DeviceType::CUDA(gpu_device.unwrap_or(0));
        let config = AutoModelConfig::default()
            .with_device(device);
        Self::new(config).await
    }

    /// 创建高精度配置的AutoModel
    pub async fn with_high_precision() -> Result<Self> {
        let config = AutoModelConfig::default()
            .with_batch_size(1)
            .with_enable_vad(true)
            .with_sample_rate(16000);
        Self::new(config).await
    }

    /// 创建高性能配置的AutoModel
    pub async fn with_high_performance() -> Result<Self> {
        let config = AutoModelConfig::default()
            .with_batch_size(16)
            .with_enable_vad(false)
            .with_enable_stats(true);
        Self::new(config).await
    }

    /// 获取模型统计信息
    pub async fn get_stats(&self) -> Result<ModelStats> {
        let stats = self.stats.lock().unwrap().clone();
        Ok(stats)
    }

    /// 重置模型状态
    pub async fn reset(&self) -> Result<()> {
        self.asr_service.reset().await?;

        // 重置统计信息
        if self.enable_stats {
            let mut stats = self.stats.lock().unwrap();
            *stats = ModelStats::default();
        }

        Ok(())
    }

    /// 获取模型信息
    pub async fn get_model_info(&self) -> Result<ModelInfo> {
        self.asr_service.get_model_info().await
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[tokio::test]
    async fn test_auto_model_default() -> Result<()> {
        let model = AutoModel::default().await?;
        assert_eq!(model.get_stats().await?.total_requests, 0);
        Ok(())
    }

    #[tokio::test]
    async fn test_auto_model_config_builder() {
        let config = AutoModelConfig::default()
            .with_sample_rate(22050)
            .with_batch_size(8)
            .with_enable_vad(true)
            .with_vad_threshold(0.5);

        assert_eq!(config.service_config.sample_rate, 22050);
        assert_eq!(config.service_config.batch_size, 8);
        assert_eq!(config.service_config.enable_vad, true);
        assert_eq!(config.service_config.vad_speech_threshold, 0.5);
    }

    #[tokio::test]
    async fn test_device_type_enum() {
        let cpu = DeviceType::CPU;
        assert_eq!(cpu, DeviceType::CPU);

        let cuda = DeviceType::CUDA(0);
        assert_eq!(cuda, DeviceType::CUDA(0));

        let tensorrt = DeviceType::TensorRT(0);
        assert_eq!(tensorrt, DeviceType::TensorRT(0));
    }

    #[tokio::test]
    async fn test_audio_format() {
        // Test supported formats
        assert!(matches!(AudioFormat::from_path("test.wav").unwrap(), AudioFormat::WAV));
        assert!(matches!(AudioFormat::from_path("test.mp3").unwrap(), AudioFormat::MP3));
        assert!(matches!(AudioFormat::from_path("test.flac").unwrap(), AudioFormat::FLAC));

        // Test unsupported format
        assert!(AudioFormat::from_path("test.xyz").is_err());
    }
}