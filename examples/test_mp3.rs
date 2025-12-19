//! MP3解码测试示例
//!
//! 运行命令: cargo run --example test_mp3 -- [可选: MP3文件路径]

use funasr_ort_rust::core::FeatureExtractor;
use funasr_ort_rust::services::audio_processor::AudioProcessorService;
use std::env;
use std::path::Path;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 初始化日志
    tracing_subscriber::fmt::init();

    println!("🚀 FunASR Rust - MP3 Decoder Test");
    println!("=================================");

    // 创建音频处理器
    let processor = AudioProcessorService::new();

    // 获取命令行参数或使用默认路径
    let args: Vec<String> = env::args().collect();
    // let default_path = "resources/test_media/罗文尘缘.mp3";
    let default_path = "resources/test_media/苏有朋背包.mp3";
    let mp3_path = if args.len() > 1 {
        &args[1]
    } else {
        default_path
    };

    if Path::new(mp3_path).exists() {
        println!("📂 Loading file: {}", mp3_path);

        // 尝试加载MP3文件
        match processor.load_file(mp3_path).await {
            Ok(audio) => {
                println!("✅ MP3 Decoding Successful!");
                println!("   - Samples: {}", audio.samples.len());
                println!("   - Sample Rate: {} Hz", audio.sample_rate);
                println!("   - Channels: {}", audio.channels);
                println!("   - Duration: {:.2} seconds", audio.duration());

                // 显示前10个采样值
                println!("   - First 10 samples:");
                for (i, &sample) in audio.samples.iter().take(10).enumerate() {
                    println!("     [{}] {:.6}", i, sample);
                }

                // 测试FBank特征提取
                println!("\n📊 Testing FBank Feature Extraction...");
                match funasr_ort_rust::services::AudioProcessorService::create_fbank_extractor(80) {
                    Ok(builder) => match builder.build() {
                        Ok(extractor) => match extractor.extract(&audio) {
                            Ok(features) => {
                                let (frames, dims) = features.dim();
                                println!("✅ FBank Extraction Successful!");
                                println!("   - Frames: {}", frames);
                                println!("   - Dimensions: {}", dims);
                            }
                            Err(e) => {
                                eprintln!("❌ FBank extraction failed: {}", e);
                            }
                        },
                        Err(e) => {
                            eprintln!("❌ Failed to build FBank extractor: {}", e);
                        }
                    },
                    Err(e) => {
                        eprintln!("❌ Failed to create FBank extractor builder: {}", e);
                    }
                }
            }
            Err(e) => {
                eprintln!("❌ MP3 decoding failed: {}", e);
                return Err(e.into());
            }
        }
    } else {
        eprintln!("⚠️  File not found: {}", mp3_path);
        if mp3_path == default_path {
            eprintln!("   Please provide a valid MP3 file path as an argument:");
            eprintln!("   cargo run --example test_mp3 -- <path/to/file.mp3>");
        }
    }

    println!("\n🎉 Test completed!");
    Ok(())
}
