//! MP3解码测试
//!
//! 测试新的MP3解码功能

use std::path::Path;
use crate::services::audio_processor::AudioProcessorService;
use crate::infrastructure::error::Result;

/// 测试MP3文件解码
pub fn test_mp3_decode() -> Result<()> {
    println!("Testing MP3 decoding...");

    // 创建音频处理器
    let processor = AudioProcessorService::new();

    // 测试MP3文件路径
    let mp3_path = "resources/test_media/罗文-尘缘.mp3";

    if Path::new(mp3_path).exists() {
        println!("Found MP3 file: {}", mp3_path);

        // 尝试加载MP3文件
        match processor.load_file_sync(mp3_path) {
            Ok(audio) => {
                println!("✓ MP3文件解码成功!");
                println!("  - 采样数: {}", audio.samples.len());
                println!("  - 采样率: {} Hz", audio.sample_rate);
                println!("  - 声道数: {}", audio.channels);
                println!("  - 时长: {:.2} 秒", audio.duration());

                // 显示前10个采样值
                println!("  - 前10个采样值:");
                for (i, &sample) in audio.samples.iter().take(10).enumerate() {
                    println!("    [{}]: {:.6}", i, sample);
                }
            }
            Err(e) => {
                println!("✗ MP3解码失败: {}", e);
                return Err(e);
            }
        }
    } else {
        println!("Warning: MP3文件不存在: {}", mp3_path);
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mp3_support() {
        test_mp3_decode().unwrap();
    }
}