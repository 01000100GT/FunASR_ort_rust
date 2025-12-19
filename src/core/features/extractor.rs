//! 特征提取器统一接口
//!
//! 定义了所有特征提取算法需要遵循的共同接口，遵循开闭原则和依赖倒置原则。

use crate::infrastructure::error::{Result, FunASRError};
use crate::services::audio_processor::AudioData;
use ndarray::Array2;
use std::fmt::Debug;

/// 特征提取器统一接口
///
/// 这个trait定义了所有特征提取算法必须实现的基本接口，
/// 遵循SOLID设计原则：
/// - 单一职责：专注于特征提取
/// - 开闭原则：对扩展开放，对修改封闭
/// - 里氏替换：子类可以替换父类
/// - 依赖倒置：依赖抽象而非具体实现
/// - 接口隔离：提供精简的专用接口
/// - 迪米特原则：减少模块间耦合
pub trait FeatureExtractor: Send + Sync + Debug {
    /// 配置类型
    type Config: Clone + Send + Sync + Debug;

    /// 特征维度
    fn feature_dim(&self) -> usize;

    /// 创建新的特征提取器实例
    fn new(config: Self::Config) -> Result<Self>
    where
        Self: Sized;

    /// 从单个音频数据提取特征
    ///
    /// # 参数
    /// - `audio`: 音频数据
    ///
    /// # 返回
    /// - 2D数组，形状为 (num_frames, feature_dim)
    fn extract(&self, audio: &AudioData) -> Result<Array2<f32>>;

    /// 批量提取特征（优化性能）
    ///
    /// # 参数
    /// - `batch`: 音频数据批次
    ///
    /// # 返回
    /// - 特征向量列表
    fn extract_batch(&self, batch: &[AudioData]) -> Result<Vec<Array2<f32>>> {
        // 默认实现：逐个处理
        batch.iter().map(|audio| self.extract(audio)).collect()
    }

    /// 获取配置信息
    fn get_config(&self) -> &Self::Config;

    /// 重置内部状态（如果有的话）
    fn reset(&mut self) {
        // 默认实现：什么都不做
    }

    /// 预热（预分配缓冲区等）
    fn warmup(&mut self, max_frames: usize) -> Result<()> {
        // 默认实现：什么都不做
        Ok(())
    }
}

/// FBank特征提取器标记
pub trait FBankExtractor: FeatureExtractor {
    /// 获取梅尔滤波器数量
    fn num_mel_filters(&self) -> usize;

    /// 获取FFT大小
    fn fft_size(&self) -> usize;

    /// 是否使用能量特征
    fn use_energy(&self) -> bool;
}

/// MFCC特征提取器标记
pub trait MFCCExtractor: FeatureExtractor {
    /// 获取CEPS数量（不包括能量项）
    fn num_ceps(&self) -> usize;

    /// 是否使用能量特征
    fn use_energy(&self) -> bool;

    /// 倒谱提升系数
    fn cepstral_lifter(&self) -> Option<f32>;
}

/// 特征提取器构建器
pub struct FeatureExtractorBuilder;

impl FeatureExtractorBuilder {
    /// 创建FBank特征提取器
    pub fn fbank() -> FBankExtractorBuilder {
        FBankExtractorBuilder::new()
    }

    /// 创建MFCC特征提取器
    pub fn mfcc() -> MFCCExtractorBuilder {
        MFCCExtractorBuilder::new()
    }
}

/// FBank特征提取器构建器
pub struct FBankExtractorBuilder {
    config: FBankConfig,
}

#[derive(Debug, Clone)]
pub struct FBankConfig {
    /// 采样率
    pub sample_rate: u32,
    /// FFT大小
    pub fft_size: usize,
    /// 窗口大小（毫秒）
    pub window_size_ms: f64,
    /// 帧移（毫秒）
    pub hop_size_ms: f64,
    /// 梅尔滤波器数量
    pub num_mel_filters: usize,
    /// 最低频率
    pub mel_min: f32,
    /// 最高频率
    pub mel_max: f32,
    /// 预加重系数
    pub preemphasis_coeff: f32,
    /// 是否使用能量特征
    pub use_energy: bool,
    /// 是否使用对数能量
    pub use_log_energy: bool,
    /// 倒谱提升系数
    pub cepstral_lifter: Option<f32>,
    /// 窗函数类型
    pub window_type: WindowType,
}

/// 窗函数类型
#[derive(Debug, Clone, Copy)]
pub enum WindowType {
    /// 汉明窗
    Hamming,
    /// 汉宁窗
    Hanning,
    /// 矩形窗
    Rectangular,
    ///布莱克曼窗
    Blackman,
}

impl Default for FBankConfig {
    fn default() -> Self {
        Self {
            sample_rate: 16000,
            fft_size: 512,
            window_size_ms: 25.0,
            hop_size_ms: 10.0,
            num_mel_filters: 80,
            mel_min: 0.0,
            mel_max: 8000.0,
            preemphasis_coeff: 0.97,
            use_energy: false,
            use_log_energy: false,
            cepstral_lifter: Some(22.0),
            window_type: WindowType::Hamming,
        }
    }
}

impl FBankExtractorBuilder {
    pub fn new() -> Self {
        Self {
            config: FBankConfig::default(),
        }
    }

    pub fn sample_rate(mut self, sample_rate: u32) -> Self {
        self.config.sample_rate = sample_rate;
        self
    }

    pub fn fft_size(mut self, fft_size: usize) -> Self {
        self.config.fft_size = fft_size;
        self
    }

    pub fn window_size(mut self, window_size_ms: f64) -> Self {
        self.config.window_size_ms = window_size_ms;
        self
    }

    pub fn hop_size(mut self, hop_size_ms: f64) -> Self {
        self.config.hop_size_ms = hop_size_ms;
        self
    }

    pub fn num_mel_filters(mut self, num_filters: usize) -> Self {
        self.config.num_mel_filters = num_filters;
        self
    }

    pub fn mel_range(mut self, min: f32, max: f32) -> Self {
        self.config.mel_min = min;
        self.config.mel_max = max;
        self
    }

    pub fn preemphasis(mut self, coeff: f32) -> Self {
        self.config.preemphasis_coeff = coeff;
        self
    }

    pub fn with_energy(mut self, use_energy: bool) -> Self {
        self.config.use_energy = use_energy;
        self
    }

    pub fn window_type(mut self, window_type: WindowType) -> Self {
        self.config.window_type = window_type;
        self
    }

    pub fn build(self) -> Result<super::fbank::FBankExtractorImpl> {
        super::fbank::FBankExtractorImpl::new(self.config)
    }
}

/// MFCC特征提取器构建器
pub struct MFCCExtractorBuilder {
    config: MFCCConfig,
}

#[derive(Debug, Clone)]
pub struct MFCCConfig {
    /// FBank配置
    pub fbank_config: FBankConfig,
    /// MFCC系数数量（不包括能量项）
    pub num_ceps: usize,
    /// 倒谱提升系数
    pub cepstral_lifter: Option<f32>,
}

impl Default for MFCCConfig {
    fn default() -> Self {
        Self {
            fbank_config: FBankConfig::default(),
            num_ceps: 13,
            cepstral_lifter: Some(22.0),
        }
    }
}

impl MFCCExtractorBuilder {
    pub fn new() -> Self {
        Self {
            config: MFCCConfig::default(),
        }
    }

    pub fn num_ceps(mut self, num_ceps: usize) -> Self {
        self.config.num_ceps = num_ceps;
        self
    }

    pub fn cepstral_lifter(mut self, lifter: f32) -> Self {
        self.config.cepstral_lifter = Some(lifter);
        self
    }

    pub fn fbank_config(mut self, config: FBankConfig) -> Self {
        self.config.fbank_config = config;
        self
    }

    pub fn build(self) -> Result<super::mfcc::MFCCExtractorImpl> {
        super::mfcc::MFCCExtractorImpl::new(self.config)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fbank_config_default() {
        let config = FBankConfig::default();
        assert_eq!(config.sample_rate, 16000);
        assert_eq!(config.fft_size, 512);
        assert_eq!(config.window_size_ms, 25.0);
        assert_eq!(config.hop_size_ms, 10.0);
        assert_eq!(config.num_mel_filters, 80);
        assert_eq!(config.mel_min, 0.0);
        assert_eq!(config.mel_max, 8000.0);
        assert_eq!(config.preemphasis_coeff, 0.97);
        assert!(!config.use_energy);
        assert!(!config.use_log_energy);
        assert_eq!(config.cepstral_lifter, Some(22.0));
        assert!(matches!(config.window_type, WindowType::Hamming));
    }

    #[test]
    fn test_fbank_builder() {
        let builder = FeatureExtractorBuilder::fbank()
            .sample_rate(22050)
            .num_mel_filters(40)
            .window_type(WindowType::Hanning);

        assert_eq!(builder.config.sample_rate, 22050);
        assert_eq!(builder.config.num_mel_filters, 40);
        assert!(matches!(builder.config.window_type, WindowType::Hanning));
    }

    #[test]
    fn test_mfcc_config_default() {
        let config = MFCCConfig::default();
        assert_eq!(config.num_ceps, 13);
        assert_eq!(config.cepstral_lifter, Some(22.0));
        assert_eq!(config.fbank_config.sample_rate, 16000);
    }
}