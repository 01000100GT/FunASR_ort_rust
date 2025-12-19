//! 音频处理服务
//!
//! 负责音频文件的加载、解码、预处理等功能。
//! 支持多种音频格式，包括WAV、MP3、FLAC等。

use crate::infrastructure::error::{FunASRError, Result};
use crate::services::audio_decoder::DecoderFactory;
use crate::services::resampler::{RubatoResampler, ResamplingStrategy, ResamplingConfig, Resampler};
use std::path::Path;
use tracing::{debug, error, info, warn};

/// 音频格式
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioFormat {
    WAV,
    MP3,
    FLAC,
    AAC,
    OGG,
    Unknown,
}

impl From<&str> for AudioFormat {
    fn from(ext: &str) -> Self {
        match ext.to_lowercase().as_str() {
            "wav" => AudioFormat::WAV,
            "mp3" => AudioFormat::MP3,
            "flac" => AudioFormat::FLAC,
            "aac" => AudioFormat::AAC,
            "ogg" => AudioFormat::OGG,
            _ => AudioFormat::Unknown,
        }
    }
}

/// 音频信息
#[derive(Debug, Clone)]
pub struct AudioInfo {
    /// 采样率
    pub sample_rate: u32,
    /// 声道数
    pub channels: u16,
    /// 位深度
    pub bits_per_sample: u16,
    /// 时长（秒）
    pub duration: f64,
    /// 音频格式
    pub format: AudioFormat,
}

/// 音频数据
#[derive(Debug, Clone)]
pub struct AudioData {
    /// 音频采样数据（f32格式，-1.0到1.0）
    pub samples: Vec<f32>,
    /// 采样率
    pub sample_rate: u32,
    /// 声道数
    pub channels: u16,
}

impl AudioData {
    /// 创建新的音频数据
    pub fn new(samples: Vec<f32>, sample_rate: u32, channels: u16) -> Self {
        Self {
            samples,
            sample_rate,
            channels,
        }
    }

    /// 获取时长（秒）
    pub fn duration(&self) -> f64 {
        self.samples.len() as f64 / (self.sample_rate as f64 * self.channels as f64)
    }

    /// 重采样到目标采样率
    pub fn resample(&self, target_sample_rate: u32) -> Result<Self> {
        self.resample_with_strategy(target_sample_rate, ResamplingStrategy::Balanced)
    }

    /// 使用指定策略进行重采样
    pub fn resample_with_strategy(&self, target_sample_rate: u32, strategy: ResamplingStrategy) -> Result<Self> {
        if self.sample_rate == target_sample_rate {
            return Ok(self.clone());
        }

        info!("Resampling audio from {} Hz to {} Hz using {:?}",
              self.sample_rate, target_sample_rate, strategy);

        // 创建配置
        let config = ResamplingConfig::new()
            .with_strategy(strategy)
            .with_multithreading(true);

        // 创建重采样器
        let mut resampler = RubatoResampler::new(config)?;

        // 执行重采样
        let resampled_samples = resampler.resample(&self.samples, self.sample_rate, target_sample_rate)?;

        Ok(AudioData {
            samples: resampled_samples,
            sample_rate: target_sample_rate,
            channels: self.channels,
        })
    }

    /// 使用自定义配置重采样
    pub fn resample_with_config(&self, target_sample_rate: u32, config: ResamplingConfig) -> Result<Self> {
        if self.sample_rate == target_sample_rate {
            return Ok(self.clone());
        }

        info!("Resampling audio from {} Hz to {} Hz with custom config",
              self.sample_rate, target_sample_rate);

        let mut resampler = RubatoResampler::new(config)?;
        let resampled_samples = resampler.resample(&self.samples, self.sample_rate, target_sample_rate)?;

        Ok(AudioData {
            samples: resampled_samples,
            sample_rate: target_sample_rate,
            channels: self.channels,
        })
    }

    /// 转换为单声道
    pub fn to_mono(&self) -> Self {
        if self.channels == 1 {
            return self.clone();
        }

        let mut mono_samples = Vec::with_capacity(self.samples.len() / self.channels as usize);
        for chunk in self.samples.chunks_exact(self.channels as usize) {
            let sum: f32 = chunk.iter().sum();
            mono_samples.push(sum / self.channels as f32);
        }

        Self {
            samples: mono_samples,
            sample_rate: self.sample_rate,
            channels: 1,
        }
    }

    /// 归一化到[-1.0, 1.0]范围
    pub fn normalize(&self) -> Self {
        let max_value = self.samples.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        if max_value == 0.0 {
            return self.clone();
        }

        let normalized_samples: Vec<f32> = self.samples.iter()
            .map(|x| x / max_value)
            .collect();

        Self {
            samples: normalized_samples,
            sample_rate: self.sample_rate,
            channels: self.channels,
        }
    }

    /// 分帧处理
    pub fn frame(&self, frame_size: usize, frame_shift: usize) -> Vec<Vec<f32>> {
        let mut frames = Vec::new();
        let mut start = 0;

        while start + frame_size <= self.samples.len() {
            let frame = self.samples[start..start + frame_size].to_vec();
            frames.push(frame);
            start += frame_shift;
        }

        frames
    }
}

/// 音频处理器
pub struct AudioProcessorService {
    /// 默认采样率
    default_sample_rate: u32,
    /// 支持的格式列表
    supported_formats: Vec<AudioFormat>,
}

impl AudioProcessorService {
    /// 创建新的音频处理器
    pub fn new() -> Self {
        Self {
            default_sample_rate: 16000,
            supported_formats: vec![
                AudioFormat::WAV,
                AudioFormat::MP3,
                AudioFormat::FLAC,
                AudioFormat::AAC,
                AudioFormat::OGG,
            ],
        }
    }

    /// 设置默认采样率
    pub fn with_default_sample_rate(mut self, sample_rate: u32) -> Self {
        self.default_sample_rate = sample_rate;
        self
    }

    /// 加载音频文件
    pub async fn load_file(&self, file_path: &str) -> Result<AudioData> {
        info!("Loading audio file: {}", file_path);

        let path = Path::new(file_path);
        if !path.exists() {
            return Err(FunASRError::AudioError(format!("Audio file not found: {}", file_path)));
        }

        // 检测音频格式
        let format = self.detect_format(path)?;
        if !self.is_format_supported(format) {
            return Err(FunASRError::AudioError(format!("Unsupported audio format: {:?}", format)));
        }

        // 读取文件数据
        let file_data = std::fs::read(path)
            .map_err(|e| FunASRError::AudioError(format!("Failed to read audio file: {}", e)))?;

        // 使用新的解码器
        let decoder = DecoderFactory::create_for_data(&file_data)?;
        let mut audio = decoder.decode(&file_data)?;

        info!("Decoded audio: {} samples, {} Hz, {} channels, duration: {:.2}s",
             audio.samples.len(), audio.sample_rate, audio.channels, audio.duration());

        // 预处理音频数据
        audio = self.preprocess(audio, Some(self.default_sample_rate)).await?;

        Ok(audio)
    }

    /// 同步版本的文件加载（为了兼容现有代码）
    pub fn load_file_sync(&self, file_path: &str) -> Result<AudioData> {
        let rt = tokio::runtime::Handle::current();
        rt.block_on(self.load_file(file_path))
    }

    /// 获取音频文件信息
    pub async fn get_audio_info(&self, file_path: &str) -> Result<AudioInfo> {
        let path = Path::new(file_path);
        let format = self.detect_format(path)?;

        match format {
            AudioFormat::WAV => self.get_wav_info(file_path).await,
            _ => {
                // TODO: 实现其他格式的信息获取
                Err(FunASRError::AudioError(
                    format!("Cannot get info for format {:?}", format)
                ))
            }
        }
    }

    /// 预处理音频数据
    pub async fn preprocess(&self, audio: AudioData, target_sample_rate: Option<u32>) -> Result<AudioData> {
        debug!("Preprocessing audio: {} samples, {} Hz, {} channels",
            audio.samples.len(), audio.sample_rate, audio.channels);

        let target_sr = target_sample_rate.unwrap_or(self.default_sample_rate);

        // 1. 重采样（如果需要）
        let audio = if audio.sample_rate != target_sr {
            debug!("Resampling from {} Hz to {} Hz", audio.sample_rate, target_sr);
            
            // 如果是降采样，Rubato可能需要特定的chunk size
            // 为了安全，我们先尝试简单的策略，如果失败再回退
            match audio.resample(target_sr) {
                Ok(resampled) => resampled,
                Err(e) => {
                    error!("Resampling failed: {}", e);
                    // 尝试使用不同的策略或者直接返回错误
                    return Err(e);
                }
            }
        } else {
            audio
        };

        // 2. 转换为单声道（如果需要）
        let audio = if audio.channels > 1 {
            debug!("Converting to mono");
            audio.to_mono()
        } else {
            audio
        };

        // 3. 归一化
        let audio = audio.normalize();

        debug!("Preprocessing completed: {} samples, {} Hz, {} channels",
            audio.samples.len(), audio.sample_rate, audio.channels);

        Ok(audio)
    }

    /// 检测音频格式
    fn detect_format(&self, path: &Path) -> Result<AudioFormat> {
        if let Some(ext) = path.extension() {
            if let Some(ext_str) = ext.to_str() {
                return Ok(AudioFormat::from(ext_str));
            }
        }
        Ok(AudioFormat::Unknown)
    }

    /// 检查格式是否支持
    fn is_format_supported(&self, format: AudioFormat) -> bool {
        self.supported_formats.contains(&format)
    }

    // 私有方法：加载WAV文件
    async fn load_wav_file(&self, file_path: &str) -> Result<AudioData> {
        use std::fs::File;
        use std::io::Read;

        let mut file = File::open(file_path)?;
        let mut header = [0u8; 44];
        file.read_exact(&mut header)?;

        // 验证WAV格式
        if &header[0..4] != b"RIFF" || &header[8..12] != b"WAVE" {
            return Err(FunASRError::AudioError("Invalid WAV format".to_string()));
        }

        // 读取音频信息
        let channels = u16::from_le_bytes([header[22], header[23]]);
        let sample_rate = u32::from_le_bytes([header[24], header[25], header[26], header[27]]);
        let bits_per_sample = u16::from_le_bytes([header[34], header[35]]);
        let data_size = u32::from_le_bytes([header[40], header[41], header[42], header[43]]);

        debug!("WAV info: {} Hz, {} channels, {} bits",
            sample_rate, channels, bits_per_sample);

        // 读取音频数据
        let bytes_per_sample = (bits_per_sample / 8) as usize;
        let total_samples = (data_size as usize) / bytes_per_sample;
        let mut raw_data = vec![0u8; data_size as usize];
        file.read_exact(&mut raw_data)?;

        // 转换为f32格式
        let mut samples = Vec::with_capacity(total_samples);
        let chunk_size = bytes_per_sample * channels as usize;

        for chunk in raw_data.chunks_exact(chunk_size) {
            for ch in 0..channels as usize {
                let sample_bytes = &chunk[ch * bytes_per_sample..(ch + 1) * bytes_per_sample];
                let sample = match bits_per_sample {
                    16 => i16::from_le_bytes([sample_bytes[0], sample_bytes[1]]) as f32 / 32768.0,
                    24 => {
                        let mut bytes = [0u8; 4];
                        bytes[0..3].copy_from_slice(sample_bytes);
                        i32::from_le_bytes(bytes) as f32 / 8388608.0
                    }
                    32 => i32::from_le_bytes([
                        sample_bytes[0], sample_bytes[1], sample_bytes[2], sample_bytes[3]
                    ]) as f32 / 2147483648.0,
                    _ => return Err(FunASRError::AudioError(
                        format!("Unsupported bits per sample: {}", bits_per_sample)
                    )),
                };
                samples.push(sample);
            }
        }

        Ok(AudioData {
            samples,
            sample_rate,
            channels,
        })
    }

    // 私有方法：获取WAV文件信息
    async fn get_wav_info(&self, file_path: &str) -> Result<AudioInfo> {
        use std::fs::File;
        use std::io::Read;

        let mut file = File::open(file_path)?;
        let mut header = [0u8; 44];
        file.read_exact(&mut header)?;

        if &header[0..4] != b"RIFF" || &header[8..12] != b"WAVE" {
            return Err(FunASRError::AudioError("Invalid WAV format".to_string()));
        }

        let channels = u16::from_le_bytes([header[22], header[23]]);
        let sample_rate = u32::from_le_bytes([header[24], header[25], header[26], header[27]]);
        let bits_per_sample = u16::from_le_bytes([header[34], header[35]]);
        let data_size = u32::from_le_bytes([header[40], header[41], header[42], header[43]]);
        let bytes_per_sample = (bits_per_sample / 8) as u32;
        let duration = data_size as f64 / (sample_rate as f64 * channels as f64 * bytes_per_sample as f64);

        Ok(AudioInfo {
            sample_rate,
            channels,
            bits_per_sample,
            duration,
            format: AudioFormat::WAV,
        })
    }
}

impl Default for AudioProcessorService {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioProcessorService {
    /// 创建FBank特征提取器
    pub fn create_fbank_extractor(num_mel_filters: usize) -> Result<crate::core::features::extractor::FBankExtractorBuilder> {
        Ok(crate::core::features::extractor::FeatureExtractorBuilder::fbank()
            .sample_rate(16000)
            .num_mel_filters(num_mel_filters))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_audio_format() {
        assert_eq!(AudioFormat::from("wav"), AudioFormat::WAV);
        assert_eq!(AudioFormat::from("WAV"), AudioFormat::WAV);
        assert_eq!(AudioFormat::from("mp3"), AudioFormat::MP3);
        assert_eq!(AudioFormat::from("unknown"), AudioFormat::Unknown);
    }

    #[test]
    fn test_audio_data() {
        let samples = vec![0.1, -0.2, 0.3, -0.4];
        let audio = AudioData::new(samples.clone(), 16000, 2);

        assert_eq!(audio.samples, samples);
        assert_eq!(audio.sample_rate, 16000);
        assert_eq!(audio.channels, 2);
        assert_eq!(audio.duration(), 2.0 / 16000.0);

        // 测试单声道转换
        let mono = audio.to_mono();
        assert_eq!(mono.channels, 1);
        // 使用近似比较处理浮点数精度问题
        assert!((mono.samples[0] - (-0.05)).abs() < 1e-6, "Expected -0.05, got {}", mono.samples[0]);
        assert!((mono.samples[1] - (-0.05)).abs() < 1e-6, "Expected -0.05, got {}", mono.samples[1]);

        // 测试归一化
        let unnormalized = AudioData::new(vec![0.5, -1.5, 2.0], 16000, 1);
        let normalized = unnormalized.normalize();
        assert_eq!(normalized.samples, vec![0.25, -0.75, 1.0]);
    }

    #[test]
    fn test_audio_processor() {
        let processor = AudioProcessorService::new().with_default_sample_rate(22050);
        assert_eq!(processor.default_sample_rate, 22050);
        assert!(processor.is_format_supported(AudioFormat::WAV));
        assert!(!processor.is_format_supported(AudioFormat::Unknown));
    }
}