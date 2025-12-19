//! 音频重采样模块
//!
//! 提供高质量、可配置的音频重采样功能。
//! 支持多种重采样算法，遵循开闭原则，易于扩展。

use crate::infrastructure::error::{Result, FunASRError};
use crate::core::processing::adaptive_buffer::{AdaptiveBufferCalculator, ChunkSizeOptimizer};
use std::fmt::Debug;
use rubato::{Resampler as RubatoResamplerTrait, VecResampler, FftFixedInOut};
use std::sync::{Arc, Mutex};

/// 重采样器接口
///
/// 遵循依赖倒置原则，定义重采样器的抽象行为
pub trait Resampler: Send + Sync + Debug {
    /// 执行重采样
    ///
    /// # 参数
    /// - `input`: 输入音频样本
    /// - `input_rate`: 输入采样率
    /// - `output_rate`: 输出采样率
    ///
    /// # 返回
    /// 重采样后的音频样本
    fn resample(&mut self, input: &[f32], input_rate: u32, output_rate: u32) -> Result<Vec<f32>>;

    /// 重置重采样器状态
    ///
    /// 清除内部缓冲区，重置为初始状态
    fn reset(&mut self) -> Result<()>;

    /// 获取延迟样本数
    ///
    /// # 返回
    /// 重采样器引入的延迟样本数
    fn latency(&self) -> usize;

    /// 获取推荐块大小
    ///
    /// # 返回
    /// 推荐的处理块大小
    fn recommended_chunk_size(&self) -> usize;

    /// 获取当前配置
    fn get_config(&self) -> &ResamplingConfig;
}

/// 重采样策略枚举
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum ResamplingStrategy {
    /// 快速模式：牺牲质量换取速度
    Fast,
    /// 平衡模式：质量与性能的平衡（默认）
    Balanced,
    /// 高质量模式：最佳质量，速度较慢
    HighQuality,
    /// 自适应模式：根据采样率比例自动选择
    Adaptive,
}

impl Default for ResamplingStrategy {
    fn default() -> Self {
        Self::Balanced
    }
}

/// 重采样配置
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ResamplingConfig {
    /// 重采样策略
    pub strategy: ResamplingStrategy,
    /// 块大小（0表示自动选择）
    pub chunk_size: Option<usize>,
    /// 是否使用多线程
    pub multithreaded: bool,
    /// 线程数（None表示使用所有可用核心）
    pub num_threads: Option<usize>,
    /// 质量参数（0-100）
    pub quality: u8,
}

impl Default for ResamplingConfig {
    fn default() -> Self {
        Self {
            strategy: ResamplingStrategy::Balanced,
            chunk_size: None,
            multithreaded: true,
            num_threads: None,
            quality: 75,
        }
    }
}

impl From<ResamplingStrategy> for ResamplingConfig {
    fn from(strategy: ResamplingStrategy) -> Self {
        Self {
            strategy,
            chunk_size: None,
            multithreaded: true,
            num_threads: None,
            quality: 75,
        }
    }
}

impl ResamplingConfig {
    /// 创建新的配置
    pub fn new() -> Self {
        Self::default()
    }

    /// 设置重采样策略
    pub fn with_strategy(mut self, strategy: ResamplingStrategy) -> Self {
        self.strategy = strategy;
        self
    }

    /// 设置块大小
    pub fn with_chunk_size(mut self, chunk_size: usize) -> Self {
        self.chunk_size = Some(chunk_size);
        self
    }

    /// 设置是否使用多线程
    pub fn with_multithreading(mut self, enabled: bool) -> Self {
        self.multithreaded = enabled;
        self
    }

    /// 设置线程数
    pub fn with_num_threads(mut self, num_threads: usize) -> Self {
        self.num_threads = Some(num_threads);
        self
    }

    /// 设置质量参数
    pub fn with_quality(mut self, quality: u8) -> Self {
        self.quality = quality.min(100);
        self
    }

    /// 验证配置
    pub fn validate(&self) -> Result<()> {
        if self.quality > 100 {
            return Err(FunASRError::AudioError(
                format!("Invalid quality parameter: {}", self.quality)
            ));
        }

        if let Some(chunk_size) = self.chunk_size {
            if chunk_size == 0 {
                return Err(FunASRError::AudioError(
                    "Chunk size cannot be zero".to_string()
                ));
            }
            // 检查是否为2的幂
            if !chunk_size.is_power_of_two() {
                return Err(FunASRError::AudioError(
                    "Chunk size should be a power of 2 for optimal performance".to_string()
                ));
            }
        }

        Ok(())
    }
}

/// 重采样错误类型
#[derive(Debug, thiserror::Error)]
pub enum ResamplingError {
    #[error("不支持的采样率转换: {from}Hz -> {to}Hz")]
    UnsupportedConversion { from: u32, to: u32 },

    #[error("重采样失败: {reason}")]
    ProcessingFailed { reason: String },

    #[error("配置错误: {reason}")]
    ConfigError { reason: String },

    #[error("内存分配失败")]
    OutOfMemory,

    #[error("无效的音频数据: {reason}")]
    InvalidAudioData { reason: String },

    #[error("Rubato库错误: {0}")]
    RubatoError(#[from] rubato::ResampleError),

    #[error("Rubato重采样器构造错误: {0}")]
    RubatoConstructionError(#[from] rubato::ResamplerConstructionError),
}

/// 计算重采样比例
pub fn calculate_resampling_ratio(input_rate: u32, output_rate: u32) -> f64 {
    output_rate as f64 / input_rate as f64
}

/// 根据策略和质量参数选择块大小（使用自适应计算器）
pub fn select_chunk_size(
    strategy: ResamplingStrategy,
    quality: u8,
    input_rate: u32,
    output_rate: u32
) -> usize {
    // 创建全局自适应计算器（线程安全）
    lazy_static::lazy_static! {
        static ref BUFFER_CALCULATOR: Arc<Mutex<AdaptiveBufferCalculator>> =
            Arc::new(Mutex::new(AdaptiveBufferCalculator::new()));
    }

    // 默认音频长度（用于初始计算）
    let default_audio_length = 16384; // 1秒@16kHz的近似值

    if let Ok(mut calculator) = BUFFER_CALCULATOR.lock() {
        // 使用自适应计算器获取最优块大小
        match calculator.calculate_optimal_chunk_size(
            input_rate,
            output_rate,
            strategy,
            default_audio_length
        ) {
            Ok(chunk_size) => {
                tracing::debug!(
                    "Adaptive buffer calculator selected chunk size: {} for {}Hz->{}Hz ({:?})",
                    chunk_size, input_rate, output_rate, strategy
                );
                return chunk_size;
            }
            Err(e) => {
                tracing::warn!(
                    "Adaptive buffer calculator failed: {}, falling back to static calculation",
                    e
                );
            }
        }
    } else {
        tracing::error!("Failed to acquire lock on buffer calculator, using static fallback");
    }

    // 静态回退算法（保留原有逻辑作为安全回退）
    let ratio = calculate_resampling_ratio(input_rate, output_rate);

    // 基础块大小根据采样率调整
    let base_size = match (input_rate, output_rate) {
        (44100, 16000) | (48000, 16000) => 2048,
        (16000, 44100) | (16000, 48000) => 1024,
        (22050, _) | (_, 22050) => 1024,
        _ => 2048,
    };

    // 根据策略调整
    let strategy_multiplier = match strategy {
        ResamplingStrategy::Fast => 0.5,
        ResamplingStrategy::Balanced => 1.0,
        ResamplingStrategy::HighQuality => 2.0,
        ResamplingStrategy::Adaptive => {
            // 根据比例自适应
            if ratio > 2.0 || ratio < 0.5 {
                2.0
            } else {
                1.0
            }
        }
    };

    // 根据质量调整
    let quality_multiplier = 0.5 + (quality as f64 / 100.0) * 1.5;

    let chunk_size = (base_size as f64 * strategy_multiplier * quality_multiplier) as usize;

    // 确保是2的幂
    chunk_size.next_power_of_two()
}

/// 根据策略和质量参数选择块大小（带音频长度参数）
pub fn select_chunk_size_with_length(
    strategy: ResamplingStrategy,
    quality: u8,
    input_rate: u32,
    output_rate: u32,
    audio_length: usize
) -> usize {
    lazy_static::lazy_static! {
        static ref BUFFER_CALCULATOR: Arc<Mutex<AdaptiveBufferCalculator>> =
            Arc::new(Mutex::new(AdaptiveBufferCalculator::new()));
    }

    if let Ok(mut calculator) = BUFFER_CALCULATOR.lock() {
        match calculator.calculate_optimal_chunk_size(
            input_rate,
            output_rate,
            strategy,
            audio_length
        ) {
            Ok(chunk_size) => {
                tracing::debug!(
                    "Adaptive buffer calculator selected chunk size: {} for {}Hz->{}Hz ({:?}, length: {})",
                    chunk_size, input_rate, output_rate, strategy, audio_length
                );
                return chunk_size;
            }
            Err(e) => {
                tracing::warn!(
                    "Adaptive buffer calculator failed: {}, falling back to static calculation",
                    e
                );
            }
        }
    }

    // 回退到不带长度的版本
    select_chunk_size(strategy, quality, input_rate, output_rate)
}

/// 验证采样率
pub fn validate_sample_rate(rate: u32) -> Result<()> {
    const MIN_SAMPLE_RATE: u32 = 8000;
    const MAX_SAMPLE_RATE: u32 = 192000;

    if rate < MIN_SAMPLE_RATE || rate > MAX_SAMPLE_RATE {
        return Err(FunASRError::AudioError(
            format!("Sample rate {} is out of range ({}-{})",
                   rate, MIN_SAMPLE_RATE, MAX_SAMPLE_RATE)
        ));
    }

    Ok(())
}

/// 预估重采样后的样本数
pub fn estimate_output_samples(input_samples: usize, input_rate: u32, output_rate: u32) -> usize {
    ((input_samples as f64 * calculate_resampling_ratio(input_rate, output_rate)) as usize).next_power_of_two()
}

/// 重采样器类型枚举
enum ResamplerType {
    Fft(rubato::FftFixedInOut<f32>),
}

/// 基于Rubato的重采样器实现
pub struct RubatoResampler {
    /// 重采样器实例
    inner: Option<ResamplerType>,
    /// 配置
    config: ResamplingConfig,
    /// 当前输入采样率
    current_input_rate: u32,
    /// 当前输出采样率
    current_output_rate: u32,
    /// 延迟样本数
    latency: usize,
    /// 推荐块大小
    recommended_chunk_size: usize,
    /// 当前音频长度（用于自适应计算）
    pub current_audio_length: usize,
    /// 自适应缓冲区计算器
    buffer_calculator: Option<Arc<Mutex<AdaptiveBufferCalculator>>>,
}

impl Clone for RubatoResampler {
    fn clone(&self) -> Self {
        // 创建新的重采样器实例，保持相同的配置
        Self {
            inner: None, // 内部重采样器将在需要时重新初始化
            config: self.config.clone(),
            current_input_rate: self.current_input_rate,
            current_output_rate: self.current_output_rate,
            latency: self.latency,
            recommended_chunk_size: self.recommended_chunk_size,
            current_audio_length: self.current_audio_length,
            buffer_calculator: self.buffer_calculator.clone(),
        }
    }
}

impl RubatoResampler {
    /// 创建新的重采样器
    pub fn new(config: ResamplingConfig) -> Result<Self> {
        config.validate()?;

        Ok(Self {
            inner: None,
            config,
            current_input_rate: 0,
            current_output_rate: 0,
            latency: 0,
            recommended_chunk_size: 2048, // 默认值，会在setup时更新
            current_audio_length: 0,
            buffer_calculator: Some(Arc::new(Mutex::new(AdaptiveBufferCalculator::new()))),
        })
    }

    /// 创建新的重采样器（不带自适应计算器）
    pub fn new_without_adaptive(config: ResamplingConfig) -> Result<Self> {
        config.validate()?;

        Ok(Self {
            inner: None,
            config,
            current_input_rate: 0,
            current_output_rate: 0,
            latency: 0,
            recommended_chunk_size: 2048,
            current_audio_length: 0,
            buffer_calculator: None,
        })
    }

    /// 根据采样率配置重采样器
    fn setup_resampler(&mut self, input_rate: u32, output_rate: u32) -> Result<()> {
        validate_sample_rate(input_rate)?;
        validate_sample_rate(output_rate)?;

        if input_rate == output_rate {
            self.inner = None;
            self.current_input_rate = input_rate;
            self.current_output_rate = output_rate;
            self.latency = 0;
            self.recommended_chunk_size = 2048;
            return Ok(());
        }

        // 使用自适应计算器或回退到静态计算
        let chunk_size = if let Some(chunk_size) = self.config.chunk_size {
            chunk_size
        } else if let (Some(calculator), audio_length) = (&self.buffer_calculator, self.current_audio_length) {
            // 使用自适应计算器
            if let Ok(mut calc) = calculator.lock() {
                match calc.calculate_optimal_chunk_size(
                    input_rate,
                    output_rate,
                    self.config.strategy,
                    audio_length
                ) {
                    Ok(size) => {
                        tracing::debug!(
                            "Using adaptive chunk size: {} for {}Hz->{}Hz (length: {})",
                            size, input_rate, output_rate, audio_length
                        );
                        size
                    }
                    Err(e) => {
                        tracing::warn!("Adaptive calculation failed: {}, using static fallback", e);
                        select_chunk_size(self.config.strategy, self.config.quality, input_rate, output_rate)
                    }
                }
            } else {
                tracing::warn!("Failed to lock calculator, using static fallback");
                select_chunk_size(self.config.strategy, self.config.quality, input_rate, output_rate)
            }
        } else {
            // 使用静态计算
            select_chunk_size(self.config.strategy, self.config.quality, input_rate, output_rate)
        };

        // 根据策略选择不同的重采样器
        // 目前所有策略都使用FFT，但使用不同的块大小参数
        let adjusted_chunk_size = match self.config.strategy {
            ResamplingStrategy::Fast => chunk_size,
            ResamplingStrategy::Balanced => chunk_size,
            ResamplingStrategy::HighQuality => chunk_size * 2,
            ResamplingStrategy::Adaptive => {
                let ratio = calculate_resampling_ratio(input_rate, output_rate);
                if ratio > 2.0 || ratio < 0.5 {
                    chunk_size * 2 // 大比例变化使用更大的块
                } else {
                    chunk_size
                }
            }
        };

        let resampler = ResamplerType::Fft(rubato::FftFixedInOut::new(
            input_rate as usize,
            output_rate as usize,
            adjusted_chunk_size,
            1, // 单声道
        )?);

        // 计算延迟 - 目前设置为固定值，因为不同策略可能有不同的延迟
        self.latency = match &resampler {
            ResamplerType::Fft(_) => {
                // FFT重采样的延迟通常是块大小的一半
                adjusted_chunk_size / 2
            },
        };

        self.recommended_chunk_size = chunk_size;
        self.inner = Some(resampler);
        self.current_input_rate = input_rate;
        self.current_output_rate = output_rate;

        Ok(())
    }

    /// 处理多声道音频
    fn process_multichannel(&mut self, input: &[f32], channels: u16) -> Result<Vec<f32>> {
        if channels == 1 {
            return self.process_mono(input);
        }

        // 分离声道
        let mut channel_data: Vec<Vec<f32>> = vec![Vec::new(); channels as usize];
        for (i, sample) in input.iter().enumerate() {
            channel_data[i % channels as usize].push(*sample);
        }

        // 检查所有声道长度是否一致
        let expected_length = channel_data[0].len();
        for channel in &channel_data {
            if channel.len() != expected_length {
                return Err(FunASRError::ResamplingError(
                    "声道数据长度不一致".to_string()
                ));
            }
        }

        // 对每个声道进行重采样
        let mut resampled_channels: Vec<Vec<f32>> = Vec::with_capacity(channels as usize);
        for channel in channel_data {
            let resampled = self.process_mono(&channel)?;
            resampled_channels.push(resampled);
        }

        // 交错合并声道
        let max_length = resampled_channels.iter().map(|c| c.len()).max().unwrap_or(0);
        let mut output = Vec::with_capacity(max_length * channels as usize);

        for i in 0..max_length {
            for channel in &resampled_channels {
                if i < channel.len() {
                    output.push(channel[i]);
                } else {
                    output.push(0.0); // 补零
                }
            }
        }

        Ok(output)
    }

    /// 处理单声道音频
    fn process_mono(&mut self, input: &[f32]) -> Result<Vec<f32>> {
        if input.is_empty() {
            return Ok(Vec::new());
        }

        match &mut self.inner {
            Some(resampler) => {
                // 使用rubato重采样器处理
                let frames_in = vec![input.to_vec()];
                let output_frames = match resampler {
                    ResamplerType::Fft(r) => {
                        // VecResampler 需要的是 &[Vec<f32>] 而不是引用的切片
                        // process_full 会处理所有数据，包括填充和截断
                        // 如果数据量很大，应该分块处理，这里我们一次性处理
                        // 注意：rubato的process函数需要特定大小的输入
                        // process_full 是为了处理任意长度的输入
                        // 但是 rubato 0.14+ 版本的 API 有变动
                        // 我们需要检查 rubato 版本和 API
                        
                        // FftFixedInOut 需要固定块大小
                        // 如果使用 process，我们需要自己分块
                        
                        // 为了简化，我们手动分块处理
                        let chunk_size = RubatoResamplerTrait::input_frames_next(r);
                        let mut output = Vec::with_capacity(estimate_output_samples(input.len(), self.current_input_rate, self.current_output_rate));
                        
                        let mut start = 0;
                        while start < input.len() {
                            let end = (start + chunk_size).min(input.len());
                            let mut chunk = input[start..end].to_vec();
                            
                            // 如果是最后一块且不足 chunk_size，需要填充
                            if chunk.len() < chunk_size {
                                chunk.resize(chunk_size, 0.0);
                            }
                            
                            let frames_chunk = vec![chunk];
                            let out = VecResampler::process(r, &frames_chunk, None)?;
                            
                            if let Some(channel_out) = out.get(0) {
                                // 如果是最后一块，只保留有效部分（这比较难计算，暂时保留全部）
                                // 实际上 FftFixedInOut 输出也是固定的
                                output.extend_from_slice(channel_out);
                            }
                            
                            start += chunk_size;
                        }
                        
                        // 根据输入输出比例修正总长度
                        let expected_len = (input.len() as f64 * self.current_output_rate as f64 / self.current_input_rate as f64) as usize;
                        if output.len() > expected_len {
                            output.truncate(expected_len);
                        } else if output.len() < expected_len {
                             // 这种情况比较少见，除非填充不够
                        }
                        
                        output
                    },
                };
                Ok(output_frames)
            },
            None => {
                // 采样率相同，直接返回
                Ok(input.to_vec())
            }
        }
    }
}


impl Debug for RubatoResampler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RubatoResampler")
            .field("strategy", &self.config.strategy)
            .field("current_input_rate", &self.current_input_rate)
            .field("current_output_rate", &self.current_output_rate)
            .field("latency", &self.latency)
            .field("recommended_chunk_size", &self.recommended_chunk_size)
            .finish()
    }
}

impl Resampler for RubatoResampler {
    fn resample(&mut self, input: &[f32], input_rate: u32, output_rate: u32) -> Result<Vec<f32>> {
        // 更新音频长度信息
        self.current_audio_length = input.len();

        // 检查是否需要重新配置重采样器
        if self.inner.is_none() ||
           self.current_input_rate != input_rate ||
           self.current_output_rate != output_rate ||
           (self.buffer_calculator.is_some() && self.current_audio_length > 0) {
            self.setup_resampler(input_rate, output_rate)?;
        }

        // 处理音频
        self.process_multichannel(input, 1) // 目前假设是单声道，多声道处理将在AudioData层处理
    }

    fn reset(&mut self) -> Result<()> {
        if let Some(resampler) = &mut self.inner {
            match resampler {
                ResamplerType::Fft(r) => {
                    r.reset();
                    Ok(())
                },
            }
        } else {
            Ok(())
        }
    }

    fn latency(&self) -> usize {
        self.latency
    }

    fn recommended_chunk_size(&self) -> usize {
        self.recommended_chunk_size
    }

    fn get_config(&self) -> &ResamplingConfig {
        &self.config
    }
}

/// 批量重采样处理器
pub struct BatchResampler {
    /// 重采样器池
    resamplers: Vec<RubatoResampler>,
    /// 配置
    config: ResamplingConfig,
    /// 当前索引（用于轮询分配）
    current_index: usize,
}

impl BatchResampler {
    /// 创建批量处理器
    pub fn new(batch_size: usize, config: ResamplingConfig) -> Result<Self> {
        let mut resamplers = Vec::with_capacity(batch_size);
        for _ in 0..batch_size {
            resamplers.push(RubatoResampler::new(config.clone())?);
        }

        Ok(Self {
            resamplers,
            config,
            current_index: 0,
        })
    }

    /// 并行处理多个音频
    pub fn process_batch(&mut self, inputs: Vec<(&[f32], u32, u32)>) -> Result<Vec<Vec<f32>>> {
        if self.config.multithreaded {
            use rayon::prelude::*;

            // 简化为串行处理，因为并行处理在当前设计下有借用冲突
            // TODO: 重新设计批量处理架构以支持真正的并行处理
            inputs
                .into_iter()
                .map(|(input, input_rate, output_rate)| {
                    // 轮询分配重采样器
                    let resampler_idx = self.current_index % self.resamplers.len();
                    self.current_index += 1;

                    let resampler = &mut self.resamplers[resampler_idx];
                    resampler.resample(input, input_rate, output_rate)
                })
                .collect()
        } else {
            // 串行处理
            inputs
                .into_iter()
                .map(|(input, input_rate, output_rate)| {
                    // 轮询分配重采样器
                    let resampler_idx = self.current_index % self.resamplers.len();
                    self.current_index += 1;

                    let resampler = &mut self.resamplers[resampler_idx];
                    resampler.resample(input, input_rate, output_rate)
                })
                .collect()
        }
    }

    /// 重置所有重采样器
    pub fn reset_all(&mut self) -> Result<()> {
        for resampler in &mut self.resamplers {
            resampler.reset()?;
        }
        self.current_index = 0;
        Ok(())
    }

    /// 获取批量大小
    pub fn batch_size(&self) -> usize {
        self.resamplers.len()
    }

    /// 获取配置
    pub fn get_config(&self) -> &ResamplingConfig {
        &self.config
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_resampling_config_default() {
        let config = ResamplingConfig::default();
        assert_eq!(config.strategy, ResamplingStrategy::Balanced);
        assert_eq!(config.chunk_size, None);
        assert!(config.multithreaded);
        assert_eq!(config.num_threads, None);
        assert_eq!(config.quality, 75);
    }

    #[test]
    fn test_resampling_config_builder() {
        let config = ResamplingConfig::new()
            .with_strategy(ResamplingStrategy::HighQuality)
            .with_chunk_size(4096)
            .with_multithreading(false)
            .with_num_threads(4)
            .with_quality(90);

        assert_eq!(config.strategy, ResamplingStrategy::HighQuality);
        assert_eq!(config.chunk_size, Some(4096));
        assert!(!config.multithreaded);
        assert_eq!(config.num_threads, Some(4));
        assert_eq!(config.quality, 90);
    }

    #[test]
    fn test_config_validation() {
        // 有效配置
        let config = ResamplingConfig::new();
        assert!(config.validate().is_ok());

        // 无效质量
        let invalid_config = ResamplingConfig::new().with_quality(150);
        assert!(invalid_config.validate().is_err());

        // 无效块大小
        let invalid_config = ResamplingConfig::new().with_chunk_size(0);
        assert!(invalid_config.validate().is_err());

        // 非2的幂块大小
        let invalid_config = ResamplingConfig::new().with_chunk_size(1000);
        assert!(invalid_config.validate().is_err());
    }

    #[test]
    fn test_select_chunk_size() {
        // 测试不同策略
        let fast_size = select_chunk_size(ResamplingStrategy::Fast, 75, 44100, 16000);
        let balanced_size = select_chunk_size(ResamplingStrategy::Balanced, 75, 44100, 16000);
        let high_quality_size = select_chunk_size(ResamplingStrategy::HighQuality, 75, 44100, 16000);

        assert!(fast_size < balanced_size);
        assert!(balanced_size < high_quality_size);

        // 测试质量影响
        let low_quality_size = select_chunk_size(ResamplingStrategy::Balanced, 25, 44100, 16000);
        let high_quality_size = select_chunk_size(ResamplingStrategy::Balanced, 90, 44100, 16000);

        assert!(low_quality_size < high_quality_size);

        // 测试自适应策略
        let upsample_size = select_chunk_size(ResamplingStrategy::Adaptive, 75, 16000, 48000);
        let downsample_size = select_chunk_size(ResamplingStrategy::Adaptive, 75, 48000, 16000);
        let same_rate_size = select_chunk_size(ResamplingStrategy::Adaptive, 75, 44100, 44100);

        assert!(upsample_size > same_rate_size);
        assert!(downsample_size > same_rate_size);
    }

    #[test]
    fn test_validate_sample_rate() {
        // 有效采样率
        assert!(validate_sample_rate(16000).is_ok());
        assert!(validate_sample_rate(44100).is_ok());
        assert!(validate_sample_rate(48000).is_ok());

        // 无效采样率
        assert!(validate_sample_rate(0).is_err());
        assert!(validate_sample_rate(8000 - 1).is_err());
        assert!(validate_sample_rate(192000 + 1).is_err());
    }

    #[test]
    fn test_estimate_output_samples() {
        let input_samples = 1000;

        // 下采样
        let downsampled = estimate_output_samples(input_samples, 48000, 16000);
        assert!(downsampled < input_samples);

        // 上采样
        let upsampled = estimate_output_samples(input_samples, 16000, 48000);
        assert!(upsampled > input_samples);

        // 相同采样率
        let same_rate = estimate_output_samples(input_samples, 44100, 44100);
        assert!(same_rate == input_samples.next_power_of_two());
    }

    #[test]
    fn test_resampling_ratio() {
        assert_eq!(calculate_resampling_ratio(44100, 16000), 16000.0 / 44100.0);
        assert_eq!(calculate_resampling_ratio(16000, 48000), 48000.0 / 16000.0);
        assert_eq!(calculate_resampling_ratio(22050, 22050), 1.0);
    }
}