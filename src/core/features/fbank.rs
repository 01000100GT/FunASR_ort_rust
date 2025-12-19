//! FBank特征提取实现
//!
//! 实现高性能的FBank（Filter Bank）特征提取算法，用于语音识别系统的前端特征提取。
//! 遵循面向对象设计原则，提供可配置、高性能的特征提取功能。

use crate::infrastructure::error::{Result, FunASRError};
use crate::services::audio_processor::AudioData;
use crate::core::features::extractor::{FeatureExtractor, FBankExtractor, FBankConfig};
use ndarray::Array2;
use num_complex::Complex32;
use rustfft::FftPlanner;
use std::fmt::Debug;
use std::sync::Arc;
use tracing::{debug, trace, warn};

/// FBank特征提取器实现
///
/// 实现完整的FBank特征提取流程：
/// 1. 预加重（可选）
/// 2. 分帧加窗
/// 3. FFT变换
/// 4. Mel滤波器组
/// 5. 对数变换
/// 6. 倒谱提升（可选）
#[derive(Debug)]
pub struct FBankExtractorImpl {
    /// 配置信息
    config: FBankConfig,
    /// FFT处理器
    fft_processor: Arc<dyn FftProcessor>,
    /// Mel滤波器组
    mel_filterbank: Arc<MelFilterBank>,
    /// 窗函数
    window_function: WindowFunction,
    /// 内存池
    memory_pool: MemoryPool,
    /// 特征维度
    feature_dim: usize,
}

impl FBankExtractorImpl {
    /// 创建新的FBank特征提取器
    pub fn new(config: FBankConfig) -> Result<Self> {
        debug!("Creating FBank extractor with config: {:?}", config);

        // 验证配置
        Self::validate_config(&config)?;

        // 计算帧参数
        let window_size = ((config.window_size_ms * config.sample_rate as f64) / 1000.0) as usize;
        let hop_size = ((config.hop_size_ms * config.sample_rate as f64) / 1000.0) as usize;

        // 创建FFT处理器
        let fft_processor = create_fft_processor(config.fft_size)?;

        // 创建Mel滤波器组
        let mel_filterbank = MelFilterBank::new(
            config.num_mel_filters,
            config.fft_size / 2 + 1,
            config.sample_rate,
            config.mel_min,
            config.mel_max,
        )?;

        // 创建窗函数
        let window_function = WindowFunction::new(window_size, config.window_type)?;

        // 计算特征维度
        let mut feature_dim = config.num_mel_filters;
        if config.use_energy {
            feature_dim += 1;
        }

        Ok(Self {
            config,
            fft_processor,
            mel_filterbank: Arc::new(mel_filterbank),
            window_function,
            memory_pool: MemoryPool::new(),
            feature_dim,
        })
    }

    /// 验证配置参数
    fn validate_config(config: &FBankConfig) -> Result<()> {
        if config.sample_rate == 0 {
            return Err(FunASRError::Config {
                message: "Sample rate must be greater than 0".to_string(),
                source: None,
                error_code: crate::infrastructure::error::ConfigErrorCode::InvalidValue,
            });
        }

        if !config.fft_size.is_power_of_two() {
            return Err(FunASRError::Config {
                message: "FFT size must be a power of 2".to_string(),
                source: None,
                error_code: crate::infrastructure::error::ConfigErrorCode::InvalidValue,
            });
        }

        if config.window_size_ms <= 0.0 || config.hop_size_ms <= 0.0 {
            return Err(FunASRError::Config {
                message: "Window and hop size must be positive".to_string(),
                source: None,
                error_code: crate::infrastructure::error::ConfigErrorCode::InvalidValue,
            });
        }

        if config.num_mel_filters == 0 {
            return Err(FunASRError::Config {
                message: "Number of mel filters must be greater than 0".to_string(),
                source: None,
                error_code: crate::infrastructure::error::ConfigErrorCode::InvalidValue,
            });
        }

        if config.mel_min >= config.mel_max {
            return Err(FunASRError::Config {
                message: "Mel max frequency must be greater than min frequency".to_string(),
                source: None,
                error_code: crate::infrastructure::error::ConfigErrorCode::InvalidValue,
            });
        }

        if config.mel_max > config.sample_rate as f32 / 2.0 {
            warn!("Mel max frequency exceeds Nyquist frequency, clamping to Nyquist");
        }

        Ok(())
    }

    /// 应用预加重
    fn apply_preemphasis(&self, audio: &[f32]) -> Vec<f32> {
        if self.config.preemphasis_coeff == 0.0 {
            return audio.to_vec();
        }

        let mut preemphasized = Vec::with_capacity(audio.len());
        preemphasized.push(audio[0]);

        for i in 1..audio.len() {
            let sample = audio[i] - self.config.preemphasis_coeff * audio[i - 1];
            preemphasized.push(sample);
        }

        preemphasized
    }

    /// 执行完整的FBank特征提取流程
    fn extract_fbank_features(&self, frames: &[Vec<f32>]) -> Result<Array2<f32>> {
        let num_frames = frames.len();
        let mut features = Array2::<f32>::zeros((num_frames, self.feature_dim));

        // 从内存池获取临时缓冲区
        let mut fft_buffer = self.memory_pool.get_complex_buffer(self.config.fft_size);
        let mut power_spectrum = self.memory_pool.get_real_buffer(self.config.fft_size / 2 + 1);
        let mut mel_energies = self.memory_pool.get_real_buffer(self.config.num_mel_filters);

        for (frame_idx, frame) in frames.iter().enumerate() {
            trace!("Processing frame {}/{}", frame_idx + 1, num_frames);

            // 1. 应用窗函数
            let windowed = self.window_function.apply(frame);

            // 2. 准备FFT输入（零填充）
            for (i, &sample) in windowed.iter().enumerate() {
                fft_buffer[i] = Complex32::new(sample, 0.0);
            }
            // 零填充剩余部分
            for i in windowed.len()..self.config.fft_size {
                fft_buffer[i] = Complex32::new(0.0, 0.0);
            }

            // 3. 执行FFT
            self.fft_processor.process(&mut fft_buffer);

            // 4. 计算功率谱
            for i in 0..self.config.fft_size / 2 + 1 {
                power_spectrum[i] = fft_buffer[i].norm_sqr();
            }

            // 5. 应用Mel滤波器组
            self.mel_filterbank.apply(&power_spectrum, &mut mel_energies);

            // 6. 计算对数能量
            for (i, &energy) in mel_energies.iter().enumerate() {
                features[[frame_idx, i]] = (energy + 1e-20).ln() as f32; // 避免log(0)
            }

            // 7. 添加能量特征（如果启用）
            if self.config.use_energy {
                let frame_energy: f32 = frame.iter().map(|x| x * x).sum();
                let log_energy = if self.config.use_log_energy {
                    (frame_energy + 1e-20).ln() as f32
                } else {
                    frame_energy
                };
                features[[frame_idx, self.num_mel_filters()]] = log_energy;
            }
        }

        // 8. 应用倒谱提升（如果配置了）
        if let Some(lifter) = self.config.cepstral_lifter {
            self.apply_cepstral_lifter(&mut features, lifter);
        }

        // 归还缓冲区到内存池
        self.memory_pool.return_complex_buffer(fft_buffer);
        self.memory_pool.return_real_buffer(power_spectrum);
        self.memory_pool.return_real_buffer(mel_energies);

        Ok(features)
    }

    /// 应用倒谱提升
    fn apply_cepstral_lifter(&self, features: &mut Array2<f32>, lifter: f32) {
        let (num_frames, _) = features.dim();
        let n = self.num_mel_filters();

        for frame_idx in 0..num_frames {
            for i in 0..n {
                let lift = 1.0 + (lifter / 2.0) * (std::f32::consts::PI * i as f32 / n as f32).sin();
                features[[frame_idx, i]] *= lift;
            }
        }
    }
}

impl FeatureExtractor for FBankExtractorImpl {
    type Config = FBankConfig;

    fn feature_dim(&self) -> usize {
        self.feature_dim
    }

    fn new(config: Self::Config) -> Result<Self>
    where
        Self: Sized,
    {
        Self::new(config)
    }

    fn extract(&self, audio: &AudioData) -> Result<Array2<f32>> {
        debug!("Extracting FBank features from audio: {} samples, {} Hz",
               audio.samples.len(), audio.sample_rate);

        // 确保是单声道
        let audio_data = if audio.channels == 1 {
            audio.samples.clone()
        } else {
            audio.to_mono().samples
        };

        // 应用预加重
        let preemphasized = self.apply_preemphasis(&audio_data);

        // 计算帧参数
        let window_size = ((self.config.window_size_ms * audio.sample_rate as f64) / 1000.0) as usize;
        let hop_size = ((self.config.hop_size_ms * audio.sample_rate as f64) / 1000.0) as usize;

        // 分帧
        let audio_data = AudioData::new(preemphasized, audio.sample_rate, 1);
        let frames = audio_data.frame(window_size, hop_size);

        trace!("Created {} frames with window_size={}, hop_size={}",
               frames.len(), window_size, hop_size);

        if frames.is_empty() {
            return Err(FunASRError::InferenceError("Audio too short for feature extraction".to_string()));
        }

        // 提取FBank特征
        let features = self.extract_fbank_features(&frames)?;

        debug!("Extracted FBank features: shape={:?}", features.dim());

        Ok(features)
    }

    fn get_config(&self) -> &Self::Config {
        &self.config
    }

    fn warmup(&mut self, max_frames: usize) -> Result<()> {
        debug!("Warming up FBank extractor with max_frames={}", max_frames);

        // 预分配内存池
        self.memory_pool.warmup(max_frames, self.config.fft_size, self.config.num_mel_filters);

        Ok(())
    }
}

impl FBankExtractor for FBankExtractorImpl {
    fn num_mel_filters(&self) -> usize {
        self.config.num_mel_filters
    }

    fn fft_size(&self) -> usize {
        self.config.fft_size
    }

    fn use_energy(&self) -> bool {
        self.config.use_energy
    }
}

/// FFT处理器抽象
trait FftProcessor: Send + Sync + Debug {
    fn process(&self, buffer: &mut [Complex32]);
}

/// FFT处理器实现
struct RustFftProcessor {
    fft: Arc<dyn rustfft::Fft<f32>>,
}

impl RustFftProcessor {
    fn new(size: usize) -> Self {
        let mut planner = FftPlanner::new();
        let fft = planner.plan_fft_forward(size);
        Self { fft }
    }
}

impl FftProcessor for RustFftProcessor {
    fn process(&self, buffer: &mut [Complex32]) {
        self.fft.process(buffer);
    }
}

impl std::fmt::Debug for RustFftProcessor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RustFftProcessor")
            .field("size", &self.fft.len())
            .finish()
    }
}

/// 创建FFT处理器
fn create_fft_processor(size: usize) -> Result<Arc<dyn FftProcessor>> {
    if size == 0 || !size.is_power_of_two() {
        return Err(FunASRError::Config {
            message: "Invalid FFT size".to_string(),
            source: None,
            error_code: crate::infrastructure::error::ConfigErrorCode::InvalidValue,
        });
    }

    Ok(Arc::new(RustFftProcessor::new(size)))
}

/// Mel滤波器组
#[derive(Debug)]
pub struct MelFilterBank {
    /// 滤波器矩阵
    filter_matrix: Array2<f32>,
    /// 滤波器数量
    num_filters: usize,
    /// 频率点数量
    num_freqs: usize,
}

impl MelFilterBank {
    /// 创建新的Mel滤波器组
    pub fn new(num_filters: usize, num_freqs: usize, sample_rate: u32,
               min_freq: f32, max_freq: f32) -> Result<Self> {
        if num_filters == 0 || num_freqs == 0 {
            return Err(FunASRError::Config {
            message: "Filter bank dimensions must be positive".to_string(),
            source: None,
            error_code: crate::infrastructure::error::ConfigErrorCode::InvalidValue,
        });
        }

        // 计算实际的频率范围
        let max_freq = max_freq.min(sample_rate as f32 / 2.0);

        // 创建Mel滤波器矩阵
        let mut filter_matrix = Array2::<f32>::zeros((num_filters, num_freqs));

        // 计算Mel频率点
        let mel_min = Self::hz_to_mel(min_freq);
        let mel_max = Self::hz_to_mel(max_freq);

        // 创建均匀分布的Mel中心点
        let mel_points = (0..=num_filters + 1)
            .map(|i| mel_min + (mel_max - mel_min) * i as f32 / (num_filters + 1) as f32)
            .collect::<Vec<f32>>();

        // 转换回Hz
        let hz_points: Vec<f32> = mel_points.iter().map(|&mel| Self::mel_to_hz(mel)).collect();

        // 转换为FFT bin索引
        let bin_points: Vec<usize> = hz_points
            .iter()
            .map(|&hz| {
                let bin = (hz * num_freqs as f32 / (sample_rate as f32 / 2.0)) as usize;
                bin.min(num_freqs - 1)
            })
            .collect();

        // 构建三角形滤波器
        for m in 0..num_filters {
            let left = bin_points[m];
            let center = bin_points[m + 1];
            let right = bin_points[m + 2];

            // 上升部分
            for k in left..=center {
                if left != center {
                    filter_matrix[[m, k]] = (k as f32 - left as f32) / (center as f32 - left as f32);
                }
            }

            // 下降部分
            for k in center..=right {
                if right != center {
                    filter_matrix[[m, k]] = (right as f32 - k as f32) / (right as f32 - center as f32);
                }
            }
        }

        Ok(Self {
            filter_matrix,
            num_filters,
            num_freqs,
        })
    }

    /// 应用Mel滤波器组
    pub fn apply(&self, power_spectrum: &[f32], output: &mut [f32]) {
        for m in 0..self.num_filters {
            let mut energy = 0.0f32;
            for (k, &spectrum) in power_spectrum.iter().enumerate() {
                if k < self.num_freqs {
                    energy += spectrum * self.filter_matrix[[m, k]];
                }
            }
            output[m] = energy;
        }
    }

    /// Hz转Mel
    fn hz_to_mel(hz: f32) -> f32 {
        1127.0 * (1.0 + hz / 700.0).ln()
    }

    /// Mel转Hz
    fn mel_to_hz(mel: f32) -> f32 {
        700.0 * (mel / 1127.0).exp() - 700.0
    }
}

/// 窗函数
#[derive(Debug)]
pub struct WindowFunction {
    /// 窗口大小
    window_size: usize,
    /// 窗函数系数
    window: Vec<f32>,
    /// 窗类型
    window_type: crate::core::features::extractor::WindowType,
}

impl WindowFunction {
    /// 创建新的窗函数
    pub fn new(window_size: usize, window_type: crate::core::features::extractor::WindowType) -> Result<Self> {
        if window_size == 0 {
            return Err(FunASRError::Config {
            message: "Window size must be positive".to_string(),
            source: None,
            error_code: crate::infrastructure::error::ConfigErrorCode::InvalidValue,
        });
        }

        let mut window = Vec::with_capacity(window_size);

        match window_type {
            crate::core::features::extractor::WindowType::Hamming => {
                for i in 0..window_size {
                    let n = i as f32;
                    let value = 0.54 - 0.46 * (2.0 * std::f32::consts::PI * n / (window_size - 1) as f32).cos();
                    window.push(value);
                }
            }
            crate::core::features::extractor::WindowType::Hanning => {
                for i in 0..window_size {
                    let n = i as f32;
                    let value = 0.5 * (1.0 - (2.0 * std::f32::consts::PI * n / (window_size - 1) as f32).cos());
                    window.push(value);
                }
            }
            crate::core::features::extractor::WindowType::Rectangular => {
                window.resize(window_size, 1.0);
            }
            crate::core::features::extractor::WindowType::Blackman => {
                for i in 0..window_size {
                    let n = i as f32;
                    let value = 0.42
                        - 0.5 * (2.0 * std::f32::consts::PI * n / (window_size - 1) as f32).cos()
                        + 0.08 * (4.0 * std::f32::consts::PI * n / (window_size - 1) as f32).cos();
                    window.push(value);
                }
            }
        }

        Ok(Self {
            window_size,
            window,
            window_type,
        })
    }

    /// 应用窗函数
    pub fn apply(&self, frame: &[f32]) -> Vec<f32> {
        let len = frame.len().min(self.window_size);
        let mut windowed = Vec::with_capacity(len);

        for i in 0..len {
            windowed.push(frame[i] * self.window[i]);
        }

        windowed
    }
}

/// 内存池管理器
#[derive(Debug)]
struct MemoryPool {
    /// 复数缓冲区池
    complex_buffers: parking_lot::Mutex<Vec<Vec<Complex32>>>,
    /// 实数缓冲区池
    real_buffers: parking_lot::Mutex<Vec<Vec<f32>>>,
}

impl MemoryPool {
    /// 创建新的内存池
    fn new() -> Self {
        Self {
            complex_buffers: parking_lot::Mutex::new(Vec::new()),
            real_buffers: parking_lot::Mutex::new(Vec::new()),
        }
    }

    /// 获取复数缓冲区
    fn get_complex_buffer(&self, size: usize) -> Vec<Complex32> {
        let mut buffers = self.complex_buffers.lock();
        if let Some(mut buffer) = buffers.pop() {
            if buffer.capacity() >= size {
                buffer.resize(size, Complex32::new(0.0, 0.0));
                buffer
            } else {
                vec![Complex32::new(0.0, 0.0); size]
            }
        } else {
            vec![Complex32::new(0.0, 0.0); size]
        }
    }

    /// 归还复数缓冲区
    fn return_complex_buffer(&self, buffer: Vec<Complex32>) {
        let mut buffers = self.complex_buffers.lock();
        if buffers.len() < 10 { // 限制缓冲区数量
            buffers.push(buffer);
        }
    }

    /// 获取实数缓冲区
    fn get_real_buffer(&self, size: usize) -> Vec<f32> {
        let mut buffers = self.real_buffers.lock();
        if let Some(mut buffer) = buffers.pop() {
            if buffer.capacity() >= size {
                buffer.resize(size, 0.0);
                buffer
            } else {
                vec![0.0; size]
            }
        } else {
            vec![0.0; size]
        }
    }

    /// 归还实数缓冲区
    fn return_real_buffer(&self, buffer: Vec<f32>) {
        let mut buffers = self.real_buffers.lock();
        if buffers.len() < 10 { // 限制缓冲区数量
            buffers.push(buffer);
        }
    }

    /// 预热内存池
    fn warmup(&mut self, max_frames: usize, fft_size: usize, num_filters: usize) {
        debug!("Warming up memory pool with max_frames={}, fft_size={}, num_filters={}",
               max_frames, fft_size, num_filters);

        // 预分配一些缓冲区
        let num_buffers = (max_frames / 4).max(1).min(10);

        {
            let mut buffers = self.complex_buffers.lock();
            for _ in 0..num_buffers {
                buffers.push(vec![Complex32::new(0.0, 0.0); fft_size]);
            }
        }

        {
            let mut buffers = self.real_buffers.lock();
            for _ in 0..num_buffers {
                buffers.push(vec![0.0; num_filters]);
                buffers.push(vec![0.0; fft_size / 2 + 1]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::features::extractor::{WindowType, FBankConfig};

    #[test]
    fn test_mel_conversion() {
        let hz = 1000.0;
        let mel = MelFilterBank::hz_to_mel(hz);
        let hz_converted = MelFilterBank::mel_to_hz(mel);
        assert!((hz - hz_converted).abs() < 0.1);
    }

    #[test]
    fn test_window_function() {
        let window = WindowFunction::new(512, WindowType::Hamming).unwrap();
        assert_eq!(window.window_size, 512);
        assert_eq!(window.window.len(), 512);

        // 测试窗函数应用
        let frame = vec![1.0; 512];
        let windowed = window.apply(&frame);
        assert_eq!(windowed.len(), 512);
        assert!(windowed[0] != 1.0); // 窗函数应该改变值
    }

    #[test]
    fn test_mel_filterbank() {
        let filterbank = MelFilterBank::new(80, 257, 16000, 0.0, 8000.0).unwrap();
        assert_eq!(filterbank.num_filters, 80);
        assert_eq!(filterbank.num_freqs, 257);

        // 测试滤波器应用
        let power_spectrum = vec![1.0; 257];
        let mut output = vec![0.0; 80];
        filterbank.apply(&power_spectrum, &mut output);

        // 输出应该有一些非零值
        assert!(output.iter().any(|&x| x > 0.0));
    }

    #[test]
    fn test_fbank_extractor() -> Result<()> {
        let config = FBankConfig::default();
        let extractor = FBankExtractorImpl::new(config)?;

        // 创建测试音频
        let audio_data = AudioData::new(vec![0.1; 16000], 16000, 1); // 1秒的音频

        // 提取特征
        let features = extractor.extract(&audio_data)?;

        // 验证特征维度
        let (num_frames, feature_dim) = features.dim();
        assert!(num_frames > 0);
        assert_eq!(feature_dim, extractor.feature_dim());

        Ok(())
    }

    #[test]
    fn test_preemphasis() -> Result<()> {
        let config = FBankConfig {
            preemphasis_coeff: 0.97,
            ..Default::default()
        };
        let extractor = FBankExtractorImpl::new(config)?;

        let audio = vec![1.0, 2.0, 3.0, 4.0];
        let preemphasized = extractor.apply_preemphasis(&audio);

        // 第一个样本应该保持不变
        assert_eq!(preemphasized[0], 1.0);

        // 其他样本应该应用预加重
        assert!(preemphasized[1] != 2.0);

        Ok(())
    }
}