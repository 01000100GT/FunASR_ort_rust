//! FunASR Rust - 基础使用示例
//!
//! 演示如何使用FunASR进行基础的语音识别

use funasr_ort_rust::{ASRConfig, AutoModel, DeviceType};
use std::path::Path;
use std::time::Instant;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 初始化日志
    tracing_subscriber::fmt::init();

    println!("🚀 FunASR Rust - 基础使用示例");
    println!("========================================");

    // 1. 配置模型
    println!("\n📋 步骤 1: 配置模型");
    let config = ASRConfig::default()
        .with_sample_rate(16000)
        .with_device(DeviceType::CPU)
        .with_batch_size(16)
        .with_vad(true);

    println!("✅ 配置完成:");
    println!("   - 采样率: {}Hz", config.sample_rate);
    println!("   - 批处理大小: {}", config.batch_size);
    println!("   - VAD启用: {}", config.enable_vad);

    // 2. 初始化模型
    println!("\n📦 步骤 2: 加载模型");
    let start_time = Instant::now();
    let model = AutoModel::from_asr_config(config).await?;
    let load_time = start_time.elapsed();

    println!("✅ 模型加载成功!");
    println!("   - 加载时间: {:?}", load_time);

    // 3. 获取模型统计信息
    println!("\n📊 模型统计信息:");
    let stats = model.get_stats().await?;
    println!("   - 总请求数: {}", stats.total_requests);
    println!("   - 成功请求: {}", stats.successful_requests);
    println!("   - 平均处理时间: {:?}", stats.avg_processing_time);

    // 4. 识别测试音频文件
    // let test_files = vec![
    //     "resources/test_models/speech_campplus_speaker-diarization_common/examples/2speakers_example.wav",
    // ];
    let test_files = vec![
        "resources/test_media/罗文 - 尘缘.mp3",
    ];

    for (i, audio_path) in test_files.iter().enumerate() {
        println!("\n🎵 测试文件 {}: {}", i + 1, audio_path);

        // 检查文件是否存在
        if !Path::new(audio_path).exists() {
            println!("❌ 文件不存在，跳过");
            continue;
        }

        // 执行识别
        println!("🔍 正在识别...");
        let start_time = Instant::now();

        let result = match model.recognize_file(audio_path).await {
            Ok(result) => result,
            Err(e) => {
                println!("❌ 识别失败: {}", e);
                continue;
            }
        };

        let process_time = start_time.elapsed();

        // 显示结果
        println!("✅ 识别成功!");
        println!("   📝 识别文本: {}", result.text);
        println!("   🎯 置信度: {:.2}%", result.confidence * 100.0);
        println!("   ⏱️  处理时间: {:?}", process_time);
        println!(
            "   🖥️  实时倍数: {:.1}x",
            get_audio_duration(audio_path) / process_time.as_secs_f64()
        );

        // 显示时间戳（如果有）
        if let Some(timestamps) = &result.timestamps {
            println!("   ⏰ 时间戳:");
            for (i, (start, end)) in timestamps.iter().enumerate() {
                println!("     词 {}: [{:.2}s - {:.2}s]", i + 1, start, end);
            }
        }

        // 显示说话人标签（如果有）
        if let Some(speaker_labels) = &result.speaker_labels {
            println!("   🗣️  说话人: {:?}", speaker_labels);
        }

        // 显示置信度
        println!("   🎯 置信度: {:.2}%", result.confidence * 100.0);
        println!("   ⏱️  处理时间: {:?}", result.processing_time);
    }

    // 5. 字节流识别示例
    println!("\n📊 字节流识别示例");
    if let Some(audio_path) = test_files.first() {
        if Path::new(audio_path).exists() {
            println!("🔍 读取文件并使用字节流识别...");

            let audio_data = std::fs::read(audio_path)?;
            let format = funasr_ort_rust::AudioFormat::from_path(audio_path)?;

            let start_time = Instant::now();
            let result = model.recognize_bytes(&audio_data, format).await?;
            let process_time = start_time.elapsed();

            println!("✅ 字节流识别成功!");
            println!("   📝 识别文本: {}", result.text);
            println!("   ⏱️  处理时间: {:?}", process_time);
        }
    }

    // 6. 重置模型示例
    println!("\n🔄 重置模型状态");
    model.reset().await?;
    println!("✅ 模型已重置");

    // 7. 最终统计
    println!("\n📈 最终统计信息:");
    let final_stats = model.get_stats().await?;
    println!("   - 总请求数: {}", final_stats.total_requests);
    println!("   - 成功请求: {}", final_stats.successful_requests);
    println!("   - 失败请求: {}", final_stats.failed_requests);
    println!("   - 平均处理时间: {:?}", final_stats.avg_processing_time);
    println!("   - 总处理时间: {:?}", final_stats.total_processing_time);
    println!("   - 成功率: {:.2}%", final_stats.success_rate() * 100.0);

    println!("\n🎉 基础使用示例完成!");
    println!("💡 提示: 查看 examples/batch_processing.rs 了解批量处理");
    println!("💡 提示: 查看 examples/streaming_asr.rs 了解实时流处理");

    Ok(())
}

/// 获取音频文件时长（近似计算）
fn get_audio_duration(file_path: &str) -> f64 {
    // 这里使用简单的估算，实际应用中应该使用音频库获取精确时长
    // 假设测试音频文件时长为30秒
    if file_path.contains("尘缘") {
        30.0 // 测试音频文件大约30秒
    } else {
        10.0 // 默认10秒
    }
}
