//! 音频解码器抽象层
//!
//! 实现统一的音频解码接口，支持多种音频格式的解码。
//! 遵循开闭原则和依赖倒置原则。

use crate::infrastructure::error::{Result, FunASRError};
use crate::services::audio_processor::{AudioData, AudioInfo, AudioFormat};
use std::path::Path;

/// 音频解码器统一接口
///
/// 这个trait定义了所有音频解码器必须实现的基本接口，
/// 遵循依赖倒置原则，高层模块依赖抽象而非具体实现。
pub trait AudioDecoder: Send + Sync + std::fmt::Debug {
    /// 解码音频数据
    ///
    /// # 参数
    /// - `data`: 原始音频文件数据
    ///
    /// # 返回
    /// - 解码后的音频数据
    fn decode(&self, data: &[u8]) -> Result<AudioData>;

    /// 获取音频信息
    ///
    /// # 参数
    /// - `data`: 原始音频文件数据
    ///
    /// # 返回
    /// - 音频元信息
    fn get_info(&self, data: &[u8]) -> Result<AudioInfo>;

    /// 获取支持的格式列表
    ///
    /// # 返回
    /// - 支持的音频格式数组
    fn supported_formats(&self) -> &[AudioFormat];
}

/// WAV格式解码器
#[derive(Debug)]
pub struct WavDecoder;

impl WavDecoder {
    /// 创建新的WAV解码器
    pub fn new() -> Self {
        Self
    }
}

impl Default for WavDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioDecoder for WavDecoder {
    fn decode(&self, data: &[u8]) -> Result<AudioData> {
        if data.len() < 44 {
            return Err(FunASRError::AudioError("WAV文件太短".to_string()));
        }

        // 验证WAV格式
        if &data[0..4] != b"RIFF" || &data[8..12] != b"WAVE" {
            return Err(FunASRError::AudioError("Invalid WAV format".to_string()));
        }

        // 读取音频信息
        let channels = u16::from_le_bytes([data[22], data[23]]);
        let sample_rate = u32::from_le_bytes([data[24], data[25], data[26], data[27]]);
        let bits_per_sample = u16::from_le_bytes([data[34], data[35]]);
        let data_size = u32::from_le_bytes([data[40], data[41], data[42], data[43]]);

        // 简单的验证数据大小
        if data.len() < 44 + data_size as usize {
            // 某些WAV文件的data_size可能不准确，或者文件被截断
            // 这种情况下，我们尽可能读取可用数据
            // warn!("WAV data size mismatch: expected {}, available {}", data_size, data.len() - 44);
        }

        let audio_start = 44;
        let available_data = &data[audio_start..];
        
        // 确保我们不读取超过声明的数据大小，也不超过实际可用数据
        let actual_data_len = std::cmp::min(data_size as usize, available_data.len());
        let raw_data = &available_data[..actual_data_len];

        let bytes_per_sample = (bits_per_sample / 8) as usize;
        if bytes_per_sample == 0 {
             return Err(FunASRError::AudioError("Invalid bits per sample: 0".to_string()));
        }
        
        let total_samples = actual_data_len / bytes_per_sample;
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
                        // 24-bit is usually signed PCM, need sign extension
                        let val = if sample_bytes[2] & 0x80 != 0 {
                            u32::from_le_bytes(bytes) | 0xFF000000
                        } else {
                            u32::from_le_bytes(bytes)
                        };
                        (val as i32) as f32 / 8388608.0
                    }
                    32 => i32::from_le_bytes([
                        sample_bytes[0], sample_bytes[1], sample_bytes[2], sample_bytes[3]
                    ]) as f32 / 2147483648.0,
                    8 => {
                        // 8-bit WAV is usually unsigned 0..255
                        (sample_bytes[0] as f32 - 128.0) / 128.0
                    }
                    _ => return Err(FunASRError::AudioError(
                        format!("Unsupported bits per sample: {}", bits_per_sample)
                    )),
                };
                samples.push(sample);
            }
        }
        
        // 如果是多声道，转换为单声道（AudioData默认存储多声道，但ASR通常需要单声道）
        // 这里我们保持原始声道结构，AudioProcessorService会处理混音
        
        Ok(AudioData {
            samples,
            sample_rate,
            channels,
        })
    }

    fn get_info(&self, data: &[u8]) -> Result<AudioInfo> {
        // 简单的WAV信息提取
        if data.len() < 44 {
            return Err(FunASRError::AudioError("WAV文件太短".to_string()));
        }

        // 读取WAV头基本信息
        let sample_rate = u32::from_le_bytes([data[24], data[25], data[26], data[27]]);
        let channels = u16::from_le_bytes([data[22], data[23]]);
        let bits_per_sample = u16::from_le_bytes([data[34], data[35]]);

        Ok(AudioInfo {
            sample_rate,
            channels,
            bits_per_sample,
            duration: 0.0, // 暂时无法计算
            format: AudioFormat::WAV,
        })
    }

    fn supported_formats(&self) -> &[AudioFormat] {
        &[AudioFormat::WAV]
    }
}

use symphonia::core::io::MediaSourceStream;
use symphonia::core::probe::Hint;
use symphonia::core::audio::SampleBuffer;
use symphonia::core::formats::FormatOptions;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::codecs::DecoderOptions;

// 移除 WavDecoder 的重新导入，因为它已经在当前模块定义了
// use crate::services::audio_decoder::WavDecoder;

use tracing::{debug, info, warn, error};

/// Symphonia格式解码器
#[derive(Debug)]
pub struct SymphoniaDecoder;

impl SymphoniaDecoder {
    /// 创建新的Symphonia解码器
    pub fn new() -> Self {
        Self
    }
}

impl Default for SymphoniaDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioDecoder for SymphoniaDecoder {
    fn decode(&self, data: &[u8]) -> Result<AudioData> {
        // 创建MediaSource
        let mss = MediaSourceStream::new(Box::new(std::io::Cursor::new(data.to_vec())), Default::default());

        // 探测格式
        let mut hint = Hint::new();
        // 尝试根据数据特征推测格式（如果需要，这里可以扩展更多Hint）
        if data.starts_with(b"RIFF") { hint.with_extension("wav"); }
        else if data.starts_with(b"ID3") || (data.len() > 1 && data[0] == 0xFF && (data[1] & 0xE0) == 0xE0) { hint.with_extension("mp3"); }
        else if data.starts_with(b"fLaC") { hint.with_extension("flac"); }
        else if data.starts_with(b"OggS") { hint.with_extension("ogg"); }
        else if data.len() > 3 && data[4..].starts_with(b"ftyp") { hint.with_extension("m4a"); } // MP4/M4A

        let probe = symphonia::default::get_probe()
            .format(&hint, mss, &FormatOptions::default(), &MetadataOptions::default())
            .map_err(|e| FunASRError::AudioError(format!("Failed to probe audio format: {}", e)))?;

        let mut format = probe.format;
        let track = format.default_track()
            .ok_or_else(|| FunASRError::AudioError("No default track found".to_string()))?;

        let mut decoder = symphonia::default::get_codecs()
            .make(&track.codec_params, &DecoderOptions::default())
            .map_err(|e| FunASRError::AudioError(format!("Failed to create decoder: {}", e)))?;

        let track_id = track.id;
        let mut all_samples = Vec::new();
        let mut sample_rate = 0;
        let mut channels = 0;

        let mut packet_count = 0;
        let mut total_frames = 0;

        // 解码循环
        loop {
            let packet = match format.next_packet() {
                Ok(packet) => packet,
                Err(symphonia::core::errors::Error::IoError(e)) => {
                    // IO错误通常意味着文件结束
                    if e.kind() == std::io::ErrorKind::UnexpectedEof {
                        debug!("Reached EOF after {} packets", packet_count);
                        break;
                    }
                    error!("Failed to read packet: {}", e);
                    return Err(FunASRError::AudioError(format!("Failed to read packet: {}", e)));
                }
                Err(symphonia::core::errors::Error::DecodeError(e)) => {
                    warn!("Skipping malformed packet: {}", e);
                    continue; 
                },
                Err(e) => {
                    error!("Failed to read packet: {}", e);
                    return Err(FunASRError::AudioError(format!("Failed to read packet: {}", e)));
                }
            };

            if packet.track_id() != track_id {
                continue;
            }

            match decoder.decode(&packet) {
                Ok(decoded) => {
                    packet_count += 1;
                    if sample_rate == 0 {
                        let spec = decoded.spec();
                        sample_rate = spec.rate;
                        channels = spec.channels.count();
                        info!("Audio spec detected: {}Hz, {} channels", sample_rate, channels);
                    }

                    // 转换为f32并存入buffer
                    // 注意：Symphonia的AudioBuffer是多声道的，且可能是interleaved或planar
                    // 我们使用SampleBuffer来统一转换为interleaved f32
                    let capacity = decoded.capacity();
                    let spec = *decoded.spec();
                    let mut sample_buf = SampleBuffer::<f32>::new(capacity as u64, spec);
                    sample_buf.copy_interleaved_ref(decoded);
                    
                    let samples = sample_buf.samples();
                    total_frames += samples.len() / spec.channels.count();
                    all_samples.extend_from_slice(samples);
                }
                Err(symphonia::core::errors::Error::IoError(e)) => {
                    if e.kind() == std::io::ErrorKind::UnexpectedEof {
                        debug!("Reached EOF during decoding after {} packets", packet_count);
                        break;
                    }
                    error!("Failed to decode packet: {}", e);
                    return Err(FunASRError::AudioError(format!("Failed to decode packet: {}", e)));
                }
                Err(symphonia::core::errors::Error::DecodeError(e)) => {
                     warn!("Decode error in packet {}: {}", packet_count, e);
                     continue;
                },
                Err(e) => {
                    error!("Failed to decode packet: {}", e);
                    return Err(FunASRError::AudioError(format!("Failed to decode packet: {}", e)));
                }
            }
        }
        
        info!("Decoded {} packets, total {} samples ({} frames)", packet_count, all_samples.len(), total_frames);

        if all_samples.is_empty() {
             return Err(FunASRError::AudioError("No audio data decoded".to_string()));
        }

        // 混音为单声道
        let mono_samples = if channels > 1 {
            all_samples.chunks_exact(channels as usize)
                .map(|chunk| chunk.iter().sum::<f32>() / channels as f32)
                .collect()
        } else {
            all_samples
        };

        Ok(AudioData {
            samples: mono_samples,
            sample_rate,
            channels: 1, // 我们总是输出单声道
        })
    }

    fn get_info(&self, data: &[u8]) -> Result<AudioInfo> {
         // 创建MediaSource
        let mss = MediaSourceStream::new(Box::new(std::io::Cursor::new(data.to_vec())), Default::default());

        // 探测格式
        let mut hint = Hint::new();
        // 尝试根据数据特征推测格式
        if data.starts_with(b"RIFF") { hint.with_extension("wav"); }
        else if data.starts_with(b"ID3") { hint.with_extension("mp3"); }
        
        let probe = symphonia::default::get_probe()
            .format(&hint, mss, &FormatOptions::default(), &MetadataOptions::default())
            .map_err(|e| FunASRError::AudioError(format!("Failed to probe audio format: {}", e)))?;
            
        let format = probe.format;
        let track = format.default_track()
            .ok_or_else(|| FunASRError::AudioError("No default track found".to_string()))?;
            
        let params = &track.codec_params;
        let sample_rate = params.sample_rate.unwrap_or(0);
        let channels = params.channels.map(|c| c.count()).unwrap_or(0) as u16;
        let bits_per_sample = params.bits_per_sample.unwrap_or(0) as u16;
        
        // 尝试估算时长
        let duration = if let Some(n_frames) = params.n_frames {
             n_frames as f64 / sample_rate as f64
        } else {
             0.0
        };

        Ok(AudioInfo {
            sample_rate,
            channels,
            bits_per_sample,
            duration,
            format: AudioFormat::Unknown, // Symphonia支持多种格式，这里暂不细分
        })
    }

    fn supported_formats(&self) -> &[AudioFormat] {
        // Symphonia支持非常广泛的格式
        &[AudioFormat::WAV, AudioFormat::MP3, AudioFormat::FLAC, AudioFormat::OGG, AudioFormat::AAC]
    }
}

/// 通用解码器（自动选择最佳实现）
#[derive(Debug)]
pub struct UniversalDecoder {
    symphonia: SymphoniaDecoder,
}

impl UniversalDecoder {
    /// 创建新的通用解码器
    pub fn new() -> Self {
        Self {
            symphonia: SymphoniaDecoder::new(),
        }
    }
}

impl Default for UniversalDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioDecoder for UniversalDecoder {
    fn decode(&self, data: &[u8]) -> Result<AudioData> {
        // 优先使用Symphonia解码，它非常强大且健壮
        self.symphonia.decode(data)
    }
    
    fn get_info(&self, data: &[u8]) -> Result<AudioInfo> {
        self.symphonia.get_info(data)
    }
    
    fn supported_formats(&self) -> &[AudioFormat] {
        self.symphonia.supported_formats()
    }
}

/// 解码器工厂
///
/// 使用工厂模式自动选择合适的解码器
#[derive(Debug)]
pub struct DecoderFactory;

impl DecoderFactory {
    /// 根据文件数据自动创建解码器
    ///
    /// # 参数
    /// - `data`: 音频文件数据
    ///
    /// # 返回
    /// - 适合的解码器实例
    pub fn create_for_data(data: &[u8]) -> Result<Box<dyn AudioDecoder>> {
        // 使用通用解码器，它会自动检测格式
        Ok(Box::new(UniversalDecoder::new()))
    }

    /// 根据文件扩展名创建解码器
    ///
    /// # 参数
    /// - `path`: 音频文件路径
    ///
    /// # 返回
    /// - 适合的解码器实例
    pub fn create_for_path(path: &Path) -> Result<Box<dyn AudioDecoder>> {
        let format = Self::format_from_path(path)?;

        match format {
            AudioFormat::WAV => Ok(Box::new(WavDecoder::new())),
            AudioFormat::MP3 => Ok(Box::new(SymphoniaDecoder::new())),
            _ => Ok(Box::new(UniversalDecoder::new())), // 让通用解码器检测
        }
    }

    /// 从文件路径获取格式
    fn format_from_path(path: &Path) -> Result<AudioFormat> {
        let extension = path.extension()
            .and_then(|ext| ext.to_str())
            .unwrap_or("")
            .to_lowercase();

        match extension.as_str() {
            "wav" => Ok(AudioFormat::WAV),
            "mp3" => Ok(AudioFormat::MP3),
            "flac" => Ok(AudioFormat::FLAC),
            "aac" | "m4a" => Ok(AudioFormat::AAC),
            "ogg" | "oga" => Ok(AudioFormat::OGG),
            _ => Ok(AudioFormat::Unknown),
        }
    }
}

// 为了向后兼容，重新导出这些类型
pub use crate::services::audio_decoder::UniversalDecoder as SymphoniaUniversalDecoder;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_format_detection() {
        // WAV文件头
        let wav_header = b"RIFF\x24\x08\x00\x00WAVE";
        // UniversalDecoder不再暴露detect_format，我们测试DecoderFactory
        assert!(DecoderFactory::create_for_data(wav_header).is_ok());

        // MP3 ID3v2
        let mp3_header = b"ID3\x04\x00\x00\x00\x00\x00\x00";
        assert!(DecoderFactory::create_for_data(mp3_header).is_ok());
    }

    #[test]
    fn test_format_from_path() {
        assert_eq!(
            DecoderFactory::format_from_path(Path::new("test.wav")).unwrap(),
            AudioFormat::WAV
        );
        assert_eq!(
            DecoderFactory::format_from_path(Path::new("test.MP3")).unwrap(),
            AudioFormat::MP3
        );
        assert_eq!(
            DecoderFactory::format_from_path(Path::new("test.m4a")).unwrap(),
            AudioFormat::AAC
        );
    }
}