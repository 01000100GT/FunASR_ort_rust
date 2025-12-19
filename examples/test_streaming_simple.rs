//! 简化版流式架构测试
//!
//! 验证流式处理组件的基本功能

use std::time::{Duration, Instant};
use funasr_ort_rust::core::streaming::*;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 初始化日志
    tracing_subscriber::fmt::init();

    println!("🎵 Testing Streaming Components (Simple Version)...");

    // 1. 测试流式缓冲区
    println!("\n=== Testing Stream Buffer ===");
    test_stream_buffer().await?;

    // 2. 测试流式重采样器
    println!("\n=== Testing Streaming Resampler ===");
    test_streaming_resampler().await?;

    // 3. 测试流式控制器
    println!("\n=== Testing Stream Controller ===");
    test_stream_controller().await?;

    println!("\n✅ Streaming Components Tests Completed Successfully!");

    Ok(())
}

/// 测试流式缓冲区
async fn test_stream_buffer() -> Result<(), Box<dyn std::error::Error>> {
    let config = BufferConfig {
        buffer_size: 8192,
        enable_prefill: true,
        prefill_size: 4096,
        ..Default::default()
    };

    let buffer = StreamBuffer::new(config)?;
    println!("✓ Created stream buffer with prefill");

    // 测试写入
    let write_data = vec![0.5f32; 1000];
    let written = buffer.write(&write_data).await?;
    println!("✓ Written {} samples to buffer", written);

    // 测试读取
    let read_data = buffer.read(500).await?;
    println!("✓ Read {} samples from buffer", read_data.len());

    // 测试健康检查
    let health = buffer.health_check().await?;
    println!("✓ Buffer health score: {:.2}", health.health_score);

    // 测试统计信息
    let stats = buffer.get_stats().await;
    println!("✓ Buffer stats: total_written={}, total_read={}",
             stats.total_written, stats.total_read);

    Ok(())
}

/// 测试流式重采样器
async fn test_streaming_resampler() -> Result<(), Box<dyn std::error::Error>> {
    let config = StreamConfig {
        input_rate: 16000,
        output_rate: 44100,
        chunk_size: 512,
        enable_adaptive_chunk_size: false,
        ..Default::default()
    };

    let resampler = StreamingResampler::new(config)?;
    println!("✓ Created streaming resampler: 16kHz -> 44.1kHz");

    // 启动重采样器
    resampler.start().await?;
    println!("✓ Started streaming resampler");

    // 写入测试数据
    let test_audio = create_test_audio(16000 * 1); // 1秒 @ 16kHz
    let written = resampler.write_input(&test_audio).await?;
    println!("✓ Written {} input samples", written);

    // 等待处理
    tokio::time::sleep(Duration::from_millis(100)).await;

    // 读取输出数据
    let output_data = resampler.read_output(written * 2).await?;
    println!("✓ Read {} output samples", output_data.len());

    // 获取统计信息
    let stats = resampler.get_stats().await;
    println!("✓ Resampler stats:");
    println!("  • Total processed: {} samples", stats.total_samples_processed);
    println!("  • Avg latency: {:.2}ms", stats.avg_latency_ms);
    println!("  • Real-time ratio: {:.2}", stats.real_time_ratio);

    // 停止重采样器
    resampler.stop().await?;
    println!("✓ Stopped streaming resampler");

    Ok(())
}

/// 测试流式控制器
async fn test_stream_controller() -> Result<(), Box<dyn std::error::Error>> {
    let config = ControllerConfig {
        max_sessions: 5,
        session_timeout_seconds: 60,
        auto_cleanup: true,
        ..Default::default()
    };

    let controller = StreamController::new(config)?;
    println!("✓ Created stream controller");

    // 创建会话
    let session_id = controller.create_session(None).await?;
    println!("✓ Created session: {}", session_id);

    // 列出会话
    let sessions = controller.list_sessions().await?;
    println!("✓ Total sessions: {}", sessions.len());

    // 测试会话音频处理
    let session = controller.get_session(&session_id).await?;

    // 写入音频数据
    let test_audio = create_test_audio(8000); // 0.5秒音频
    let written = session.write_audio(&test_audio).await?;
    println!("✓ Written {} samples to session", written);

    // 等待处理
    tokio::time::sleep(Duration::from_millis(50)).await;

    // 读取输出
    let output = session.read_audio(written * 2).await?;
    println!("✓ Read {} output samples from session", output.len());

    // 获取统计信息
    let stats = controller.get_stats().await?;
    println!("✓ Controller stats:");
    println!("  • Total sessions: {}", stats.total_sessions);
    println!("  • Active sessions: {}", stats.active_sessions);

    // 清理会话
    controller.delete_session(&session_id).await?;
    println!("✓ Cleaned up session");

    controller.shutdown().await?;
    println!("✓ Controller shutdown completed");

    Ok(())
}

/// 创建测试音频数据
fn create_test_audio(sample_count: usize) -> Vec<f32> {
    let mut audio = Vec::with_capacity(sample_count);

    // 生成简单的正弦波测试音频
    for i in 0..sample_count {
        let t = i as f64 / 16000.0; // 假设16kHz采样率
        let sample = (t * 2.0 * std::f64::consts::PI * 440.0).sin(); // A4音符
        audio.push((sample * 0.3) as f32); // 降低音量
    }

    audio
}