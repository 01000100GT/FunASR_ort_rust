//! FunASR Rust - 实时流处理示例
//!
//! 演示如何进行实时语音识别，包括连续音频流处理

use funasr_ort_rust::core::streaming::StreamConfig;
use funasr_ort_rust::{ASRConfig, AutoModel, DeviceType};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::time::{interval, MissedTickBehavior};

#[derive(Debug, Clone)]
struct AudioChunk {
    data: Vec<f32>,
    timestamp: Duration,
}

#[derive(Debug)]
struct StreamingStats {
    total_chunks: usize,
    processed_chunks: usize,
    total_audio_duration: Duration,
    total_processing_time: Duration,
    partial_results: usize,
    final_results: usize,
    max_chunk_processing_time: Duration,
    min_chunk_processing_time: Duration,
}

impl Default for StreamingStats {
    fn default() -> Self {
        Self {
            total_chunks: 0,
            processed_chunks: 0,
            total_audio_duration: Duration::ZERO,
            total_processing_time: Duration::ZERO,
            partial_results: 0,
            final_results: 0,
            max_chunk_processing_time: Duration::ZERO,
            min_chunk_processing_time: Duration::MAX,
        }
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 初始化日志
    tracing_subscriber::fmt::init();

    println!("🎙️  FunASR Rust - 实时流处理示例");
    println!("=================================");

    // 1. 配置流处理模型
    println!("\n⚙️  配置流处理模型");
    let asr_config = ASRConfig::default()
        .with_sample_rate(16000)
        .with_device(DeviceType::CPU)
        .with_vad(true);

    let stream_config = StreamConfig {
        input_rate: 16000,
        output_rate: 16000,
        chunk_size: 1600, // 100ms
        ..Default::default()
    };

    println!("✅ 配置完成");

    // 2. 初始化模型
    println!("\n📦 初始化流处理模型...");
    let start_time = Instant::now();
    let model = AutoModel::from_asr_config(asr_config).await?;
    let load_time = start_time.elapsed();
    println!("✅ 模型加载时间: {:?}", load_time);

    // 3. 统计信息
    let stats = Arc::new(Mutex::new(StreamingStats::default()));

    // 4. 模拟实时音频流
    println!("\n🎵 开始模拟实时音频流...");
    println!("💡 按 Ctrl+C 停止流处理");

    // 模拟10秒的音频流
    let stream_duration = Duration::from_secs(10);
    let chunk_interval = Duration::from_millis(100); // 100ms一个块
    let start_time = Instant::now();

    // 创建音频流模拟器
    let audio_stream = create_mock_audio_stream(stream_duration, chunk_interval, 16000, 1600);

    let mut interval = interval(chunk_interval);
    interval.set_missed_tick_behavior(MissedTickBehavior::Skip);

    // 处理音频流
    for (i, chunk) in audio_stream.iter().enumerate() {
        // 检查是否超时
        if start_time.elapsed() > stream_duration {
            break;
        }

        interval.tick().await;

        let process_start = Instant::now();
        let chunk_timestamp = start_time.elapsed();

        // 更新统计信息
        {
            let mut stats_guard = stats.lock().unwrap();
            stats_guard.total_chunks += 1;
            stats_guard.total_audio_duration += chunk_interval;
        }

        // 处理音频块
        match model.recognize_stream(&chunk.data).await {
            Ok(results) => {
                let process_time = process_start.elapsed();

                // 更新统计
                {
                    let mut stats_guard = stats.lock().unwrap();
                    stats_guard.processed_chunks += 1;
                    stats_guard.total_processing_time += process_time;
                    if !results.is_empty() {
                        stats_guard.final_results += 1;
                    }

                    // 更新最大最小处理时间
                    if process_time > stats_guard.max_chunk_processing_time {
                        stats_guard.max_chunk_processing_time = process_time;
                    }
                    if process_time < stats_guard.min_chunk_processing_time {
                        stats_guard.min_chunk_processing_time = process_time;
                    }
                }

                // 显示结果
                if !results.is_empty() {
                    println!("\n🎯 [{:>6.2}s] 识别结果:", chunk_timestamp.as_secs_f64());
                    for result in results {
                        println!("      - Text: {}", result.text);
                        if result.confidence > 0.0 {
                            println!("        置信度: {:.2}%", result.confidence * 100.0);
                        }
                    }
                } else {
                    // print!("."); // Progress dot
                }
            }
            Err(e) => {
                eprintln!("\n❌ 处理音频块失败: {}", e);
            }
        }
    }

    println!("\n\n🏁 音频流结束");

    // 6. 显示统计信息
    println!("\n📊 流处理统计:");
    println!("=================");
    let stats_guard = stats.lock().unwrap();

    println!("📦 总音频块: {}", stats_guard.total_chunks);
    println!("✅ 成功处理: {}", stats_guard.processed_chunks);
    println!("🎯 最终结果: {}", stats_guard.final_results);
    println!(
        "📊 成功率: {:.1}%",
        if stats_guard.total_chunks > 0 {
            (stats_guard.processed_chunks as f64 / stats_guard.total_chunks as f64) * 100.0
        } else {
            0.0
        }
    );

    if stats_guard.processed_chunks > 0 {
        println!(
            "⚡ 平均处理延迟: {:.2}ms",
            stats_guard.total_processing_time.as_millis() as f64
                / stats_guard.processed_chunks as f64
        );
        println!(
            "⚡ 最大处理延迟: {:?}",
            stats_guard.max_chunk_processing_time
        );
        println!(
            "⚡ 最小处理延迟: {:?}",
            stats_guard.min_chunk_processing_time
        );
    }

    println!("🎵 总音频时长: {:?}", stats_guard.total_audio_duration);
    if stats_guard.total_processing_time.as_secs_f64() > 0.0 {
        println!(
            "⚡ 实时倍数: {:.1}x",
            stats_guard.total_audio_duration.as_secs_f64()
                / stats_guard.total_processing_time.as_secs_f64()
        );
    }

    println!("\n🎉 实时流处理示例完成!");

    Ok(())
}

/// 创建模拟音频流
fn create_mock_audio_stream(
    duration: Duration,
    chunk_interval: Duration,
    sample_rate: u32,
    chunk_size: usize,
) -> Vec<AudioChunk> {
    let mut chunks = Vec::new();
    let num_chunks = (duration.as_millis() / chunk_interval.as_millis()) as usize;
    let samples_per_chunk = chunk_size;

    let mut timestamp = Duration::ZERO;

    for i in 0..num_chunks {
        let mut chunk_data = Vec::with_capacity(samples_per_chunk);

        // 生成模拟音频数据
        // 使用多种频率的组合来模拟真实语音
        for j in 0..samples_per_chunk {
            let t = (i * samples_per_chunk + j) as f32 / sample_rate as f32;

            // 基础语音频率 (80-300 Hz)
            let base_freq = 100.0 + 150.0 * (t * 0.5).sin();

            // 谐波
            let harmonic1 = (base_freq * 2.0 * std::f32::consts::PI * t).sin() * 0.3;
            let harmonic2 = (base_freq * 3.0 * std::f32::consts::PI * t).sin() * 0.2;

            // 添加语音包络
            let envelope = (t * 0.3).sin() * 0.5 + 0.5;

            // 添加一些噪声 (deterministic)
            let noise = ((i * j) % 100) as f32 * 0.0001;

            let sample = (harmonic1 + harmonic2 + noise) * envelope;
            chunk_data.push(sample);
        }

        chunks.push(AudioChunk {
            data: chunk_data,
            timestamp,
        });

        timestamp += chunk_interval;
    }

    chunks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_audio_chunk_creation() {
        let chunks = create_mock_audio_stream(
            Duration::from_secs(1),
            Duration::from_millis(100),
            16000,
            1600, // 100ms at 16kHz is 1600 samples
        );

        assert_eq!(chunks.len(), 10); // 1秒 / 100ms = 10个块
        assert_eq!(chunks[0].data.len(), 1600);
    }

    #[test]
    fn test_streaming_stats() {
        let stats = StreamingStats::default();
        assert_eq!(stats.total_chunks, 0);
        assert_eq!(stats.processed_chunks, 0);
    }
}
