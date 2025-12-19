//! 通用文件识别示例
//!
//! 这个示例展示了如何使用FunASR Rust SDK识别任意音频文件（MP3, WAV等）。
//! 支持通过命令行参数指定输入文件。
//!
//! 运行命令: 
//! cargo run --example file_recognition -- <audio_file_path> [enable_vad]
//! 
//! 示例:
//! cargo run --example file_recognition -- resources/test_media/罗文-尘缘.mp3 false

use funasr_ort_rust::services::asr::{ASRConfig, ASRService};
use funasr_ort_rust::core::models::base::DeviceType;
use std::env;
use std::path::Path;
use std::time::Instant;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 初始化日志
    tracing_subscriber::fmt()
        .with_max_level(tracing::Level::INFO)
        .init();

    // 解析命令行参数
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        println!("用法: cargo run --example file_recognition -- <audio_file_path> [enable_vad]");
        println!("示例: cargo run --example file_recognition -- test.mp3 false");
        return Ok(());
    }

    let audio_path = &args[1];
    // 默认禁用VAD以更好地处理音乐/长音频，除非显式启用
    let enable_vad = if args.len() > 2 {
        args[2].parse().unwrap_or(false)
    } else {
        false
    };

    println!("🚀 FunASR 文件识别工具");
    println!("========================================");
    println!("📁 输入文件: {}", audio_path);
    println!("⚙️  VAD启用: {}", enable_vad);

    if !Path::new(audio_path).exists() {
        println!("❌ 错误: 文件不存在!");
        return Ok(());
    }

    // 1. 配置服务
    println!("\n📋 正在初始化模型...");
    let start_init = Instant::now();
    
    // 使用默认模型路径（请确保已下载模型）
    let config = ASRConfig::new()
        .with_asr_model_path("resources/test_models/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-onnx/model_quant.onnx")
        .with_vocab_path("resources/test_models/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-onnx/tokens.txt")
        .with_vad_model_path("resources/test_models/speech_fsmn_vad_zh-cn-16k-common-onnx/model_quant.onnx")
        .with_device(DeviceType::CPU)
        .with_sample_rate(16000)
        .with_vad(enable_vad);

    let service = ASRService::new(config);
    service.initialize().await?;
    
    println!("✅ 模型初始化完成 (耗时: {:.2}s)", start_init.elapsed().as_secs_f64());

    // 2. 识别音频
    println!("\n🔍 正在识别...");
    let start_rec = Instant::now();

    // 先手动加载音频以获取信息（用于调试）
    // 注意：ASRService.recognize_file 内部也会重新加载，这里为了演示目的单独加载一次
    let processor = funasr_ort_rust::services::audio_processor::AudioProcessorService::new();
    match processor.load_file(audio_path).await {
        Ok(audio) => {
            println!("📊 音频信息:");
            println!("   - 采样率: {} Hz", audio.sample_rate);
            println!("   - 声道数: {}", audio.channels);
            println!("   - 采样点: {}", audio.samples.len());
            println!("   - 时长: {:.2} 秒", audio.duration());
        }
        Err(e) => println!("⚠️  无法读取音频信息: {}", e),
    }

    match service.recognize_file(audio_path).await {
        Ok(result) => {
            let duration = start_rec.elapsed();
            println!("\n✅ 识别成功!");
            println!("----------------------------------------");
            println!("📝 识别结果: {}", result.text);
            println!("----------------------------------------");
            println!("⏱️  处理时间: {:.2}s", duration.as_secs_f64());
            
            // 如果结果为空，给出提示
            if result.text.trim().is_empty() {
                println!("\n⚠️  注意: 识别结果为空。");
                if enable_vad {
                    println!("   可能是VAD过滤了所有音频。尝试禁用VAD: ");
                    println!("   cargo run --example file_recognition -- {} false", audio_path);
                } else {
                    println!("   可能是模型无法识别该音频内容（如纯音乐或背景噪音）。");
                }
            }
        }
        Err(e) => {
            println!("\n❌ 识别失败: {}", e);
        }
    }

    Ok(())
}
