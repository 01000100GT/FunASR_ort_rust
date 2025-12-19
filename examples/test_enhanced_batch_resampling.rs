//! 增强批量重采样功能测试示例
//!
//! 运行命令: cargo run --example test_enhanced_batch_resampling

use funasr_ort_rust::services::{
    EnhancedBatchResampler, BatchResamplingConfig, BatchStrategy, PerformanceStats,
    ResamplingStrategy
};
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 初始化日志
    tracing_subscriber::fmt::init();

    println!("Testing Enhanced Batch Resampling...");

    // 创建不同长度的测试音频数据
    let test_cases = create_test_cases();

    // 测试统一策略
    test_unified_strategy(&test_cases)?;

    // 测试自适应策略
    test_adaptive_strategy(&test_cases)?;

    // 测试分组策略
    test_grouped_strategy(&test_cases)?;

    // 性能对比
    performance_comparison(&test_cases)?;

    Ok(())
}

fn create_test_cases() -> Vec<(Vec<f32>, u32, u32)> {
    let input_rate = 16000;
    let output_rate = 44100;

    vec![
        // 短音频 (0.1秒)
        (generate_sine_wave(input_rate, 1600, 1000.0), input_rate, output_rate),
        // 中等音频 (0.5秒)
        (generate_sine_wave(input_rate, 8000, 440.0), input_rate, output_rate),
        // 长音频 (1秒)
        (generate_sine_wave(input_rate, 16000, 220.0), input_rate, output_rate),
        // 超长音频 (2秒)
        (generate_sine_wave(input_rate, 32000, 110.0), input_rate, output_rate),
    ]
}

fn generate_sine_wave(sample_rate: u32, num_samples: usize, frequency: f64) -> Vec<f32> {
    (0..num_samples)
        .map(|i| (i as f64 * 2.0 * std::f64::consts::PI * frequency / sample_rate as f64).sin() as f32)
        .collect()
}

fn test_unified_strategy(test_cases: &[(Vec<f32>, u32, u32)]) -> Result<(), Box<dyn std::error::Error>> {
    println!("\n=== Testing Unified Strategy ===");

    let config = BatchResamplingConfig {
        batch_size: 4,
        batch_strategy: BatchStrategy::Unified,
        ..Default::default()
    };

    let mut batch_resampler = EnhancedBatchResampler::new(config)?;

    // 准备输入数据
    let inputs: Vec<(&[f32], u32, u32)> = test_cases
        .iter()
        .map(|(audio, input_rate, output_rate)| (audio.as_slice(), *input_rate, *output_rate))
        .collect();

    let start = Instant::now();
    let results = batch_resampler.process_batch_unified(
        inputs,
        ResamplingStrategy::Balanced
    )?;
    let duration = start.elapsed();

    println!("✓ Unified strategy completed in {:?}", duration);
    println!("  ✓ Processed {} audio segments", results.len());
    for (i, result) in results.iter().enumerate() {
        println!("  - Segment {}: {} output samples", i + 1, result.len());
    }

    // 显示性能统计
    if let Some(stats) = batch_resampler.get_performance_stats(BatchStrategy::Unified) {
        println!("  ✓ Success rate: {:.1}%", stats.success_rate() * 100.0);
        println!("  ✓ Average processing time: {:.2} ms", stats.avg_processing_time_ms);
    }

    Ok(())
}

fn test_adaptive_strategy(test_cases: &[(Vec<f32>, u32, u32)]) -> Result<(), Box<dyn std::error::Error>> {
    println!("\n=== Testing Adaptive Strategy ===");

    let config = BatchResamplingConfig {
        batch_size: 4,
        batch_strategy: BatchStrategy::Adaptive,
        ..Default::default()
    };

    let mut batch_resampler = EnhancedBatchResampler::new(config)?;

    // 准备输入数据
    let inputs: Vec<(&[f32], u32, u32)> = test_cases
        .iter()
        .map(|(audio, input_rate, output_rate)| (audio.as_slice(), *input_rate, *output_rate))
        .collect();

    let start = Instant::now();
    let results = batch_resampler.process_batch_adaptive(
        inputs,
        ResamplingStrategy::Balanced
    )?;
    let duration = start.elapsed();

    println!("✓ Adaptive strategy completed in {:?}", duration);
    println!("  ✓ Processed {} audio segments", results.len());
    for (i, result) in results.iter().enumerate() {
        println!("  - Segment {}: {} output samples", i + 1, result.len());
    }

    // 显示性能统计
    if let Some(stats) = batch_resampler.get_performance_stats(BatchStrategy::Adaptive) {
        println!("  ✓ Success rate: {:.1}%", stats.success_rate() * 100.0);
        println!("  ✓ Average processing time: {:.2} ms", stats.avg_processing_time_ms);
    }

    Ok(())
}

fn test_grouped_strategy(test_cases: &[(Vec<f32>, u32, u32)]) -> Result<(), Box<dyn std::error::Error>> {
    println!("\n=== Testing Grouped Strategy ===");

    let config = BatchResamplingConfig {
        batch_size: 4,
        batch_strategy: BatchStrategy::Grouped,
        ..Default::default()
    };

    let mut batch_resampler = EnhancedBatchResampler::new(config)?;

    // 准备输入数据
    let inputs: Vec<(&[f32], u32, u32)> = test_cases
        .iter()
        .map(|(audio, input_rate, output_rate)| (audio.as_slice(), *input_rate, *output_rate))
        .collect();

    let start = Instant::now();
    let results = batch_resampler.process_batch_grouped(
        inputs,
        ResamplingStrategy::Balanced
    )?;
    let duration = start.elapsed();

    println!("✓ Grouped strategy completed in {:?}", duration);
    println!("  ✓ Processed {} audio segments", results.len());
    for (i, result) in results.iter().enumerate() {
        println!("  - Segment {}: {} output samples", i + 1, result.len());
    }

    // 显示性能统计
    if let Some(stats) = batch_resampler.get_performance_stats(BatchStrategy::Grouped) {
        println!("  ✓ Success rate: {:.1}%", stats.success_rate() * 100.0);
        println!("  ✓ Average processing time: {:.2} ms", stats.avg_processing_time_ms);
    }

    Ok(())
}

fn performance_comparison(test_cases: &[(Vec<f32>, u32, u32)]) -> Result<(), Box<dyn std::error::Error>> {
    println!("\n=== Performance Comparison ===");

    let strategies = vec![
        BatchStrategy::Unified,
        BatchStrategy::Adaptive,
        BatchStrategy::Grouped,
    ];

    let mut results = Vec::new();

    for strategy in strategies {
        let config = BatchResamplingConfig {
            batch_size: 4,
            batch_strategy: strategy,
            ..Default::default()
        };

        let mut batch_resampler = EnhancedBatchResampler::new(config)?;

        // 准备输入数据
        let inputs: Vec<(&[f32], u32, u32)> = test_cases
            .iter()
            .map(|(audio, input_rate, output_rate)| (audio.as_slice(), *input_rate, *output_rate))
            .collect();

        // 运行多次取平均值
        let mut total_time = 0.0;
        let mut successful_runs = 0;

        for run in 0..3 {
            let start = Instant::now();
            match batch_resampler.process_batch_adaptive(
                inputs.clone(),
                ResamplingStrategy::Balanced
            ) {
                Ok(_) => {
                    total_time += start.elapsed().as_millis() as f64;
                    successful_runs += 1;
                }
                Err(e) => {
                    println!("  {:?} - Run {} failed: {}", strategy, run + 1, e);
                }
            }

            // 重置统计
            batch_resampler.reset_performance_stats();
        }

        if successful_runs > 0 {
            let avg_time = total_time / successful_runs as f64;
            let stats = batch_resampler.get_all_performance_stats();

            println!("  {:?}:", strategy);
            println!("    ✓ Average time: {:.2} ms", avg_time);
            println!("    ✓ Successful runs: {}/3", successful_runs);

            if let Some(stat) = stats.get(&strategy) {
                println!("    ✓ Success rate: {:.1}%", stat.success_rate() * 100.0);
            }

            results.push((strategy, avg_time, successful_runs));
        }
    }

    // 找出最快的策略
    if let Some((fastest_strategy, fastest_time, _)) = results.iter().min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal)) {
        println!("\n🏆 Fastest strategy: {:?} ({:.2} ms)", fastest_strategy, fastest_time);
    }

    Ok(())
}