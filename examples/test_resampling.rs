//! 重采样功能测试示例
//!
//! 运行命令: cargo run --example test_resampling

use funasr_ort_rust::services::audio_processor::{AudioProcessorService, AudioData};
use funasr_ort_rust::services::resampler::{ResamplingStrategy, ResamplingConfig};
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 初始化日志
    tracing_subscriber::fmt::init();

    println!("Testing Resampling Functionality...");

    // 创建测试音频数据
    let samples: Vec<f32> = (0..16000) // 1秒的16kHz音频
        .map(|i| (i as f32 * 2.0 * std::f32::consts::PI / 1000.0).sin())
        .collect();

    let audio = AudioData::new(samples, 16000, 1);
    println!("Original audio: {} samples, {} Hz, {} channels",
             audio.samples.len(), audio.sample_rate, audio.channels);
    println!("Duration: {:.3} seconds", audio.duration());

    // 测试重采样策略对比
    test_strategies(&audio)?;

    // 测试批量处理
    test_batch_processing()?;

    Ok(())
}

fn test_strategies(audio: &AudioData) -> Result<(), Box<dyn std::error::Error>> {
    println!("\n=== Testing Different Resampling Strategies ===");

    let target_rate = 44100;

    let strategies = vec![
        (ResamplingStrategy::Fast, "Fast"),
        (ResamplingStrategy::Balanced, "Balanced"),
        (ResamplingStrategy::HighQuality, "High Quality"),
        (ResamplingStrategy::Adaptive, "Adaptive"),
    ];

    for (strategy, name) in strategies {
        println!("\nTesting {} strategy...", name);

        let start = Instant::now();
        let resampled = audio.resample_with_strategy(target_rate, strategy)?;
        let duration = start.elapsed();

        println!("  ✓ Resampled to {} Hz", resampled.sample_rate);
        println!("  ✓ Output samples: {}", resampled.samples.len());
        println!("  ✓ Duration: {:.2} ms", duration.as_millis());
        println!("  ✓ Speed ratio: {:.2}x", audio.duration() / resampled.duration());

        // 计算失真（简单测试）
        let thd = calculate_simple_thd(&resampled.samples);
        println!("  ✓ Simple THD estimate: {:.2}%", thd * 100.0);
    }

    Ok(())
}

fn test_batch_processing() -> Result<(), Box<dyn std::error::Error>> {
    println!("\n=== Testing Batch Processing ===");

    let input_rate = 48000;
    let output_rate = 16000;

    // 创建多个音频片段
    let segment1 = vec![0.0f32; 1024];
    let segment2 = vec![1.0f32; 1024];
    let segment3 = vec![0.5f32; 1024];
    let segment4 = vec![-0.5f32; 1024];
    let audio_segments: Vec<&[f32]> = vec![
        &segment1,
        &segment2,
        &segment3,
        &segment4,
    ];

    let config = ResamplingConfig::new()
        .with_strategy(ResamplingStrategy::Balanced)
        .with_multithreading(true)
        .with_chunk_size(512);

    println!("Creating batch resampler...");
    let mut batch_resampler = funasr_ort_rust::services::resampler::BatchResampler::new(
        audio_segments.len(),
        config
    )?;

    println!("Processing {} audio segments...", audio_segments.len());

    let start = Instant::now();
    let inputs: Vec<(&[f32], u32, u32)> = audio_segments.iter()
        .map(|samples| (*samples, input_rate, output_rate))
        .collect();

    let results = batch_resampler.process_batch(inputs)?;
    let duration = start.elapsed();

    println!("✓ Batch processing completed in {:.2} ms", duration.as_millis());
    println!("  ✓ Processed {} segments", results.len());
    println!("  ✓ Average time per segment: {:.2} ms", duration.as_millis() as f64 / results.len() as f64);

    for (i, result) in results.iter().enumerate() {
        println!("  - Segment {}: {} output samples", i + 1, result.len());
    }

    Ok(())
}

/// 计算简单的THD+N估计
fn calculate_simple_thd(samples: &[f32]) -> f32 {
    if samples.len() < 2 {
        return 0.0;
    }

    // 找到最大值
    let max_value = samples.iter()
        .map(|x| x.abs())
        .fold(0.0f32, f32::max);

    if max_value == 0.0 {
        return 0.0;
    }

    // 简单的高次谐波失真估计
    let mut harmonic_energy = 0.0;
    let mut total_energy = 0.0;

    // 假设基频是100Hz，检查前5个谐波
    let sample_rate = 44100.0;
    let fundamental_freq = 100.0;
    let samples_per_cycle = (sample_rate / fundamental_freq) as usize;

    for harmonic in 1..=5 {
        let freq = fundamental_freq * harmonic as f32;
        let samples_per_harmonic = (sample_rate / freq) as usize;

        if samples_per_harmonic >= samples.len() {
            continue;
        }

        let mut harmonic_power = 0.0;
        for i in 0..samples_per_harmonic {
            harmonic_power += samples[i].powi(2);
        }

        harmonic_energy += harmonic_power;
    }

    for sample in samples {
        total_energy += sample.powi(2);
    }

    if total_energy == 0.0 {
        return 0.0;
    }

    (harmonic_energy / total_energy).sqrt()
}