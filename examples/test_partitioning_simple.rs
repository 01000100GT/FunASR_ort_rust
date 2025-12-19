//! 音频分区处理策略简化测试示例
//!
//! 运行命令: cargo run --example test_partitioning_simple

use std::time::Instant;
use funasr_ort_rust::{
    services::{ResamplingConfig, ResamplingStrategy},
    core::partitioning::{PartitionStrategy, PartitionConfig, AudioPartitioner},
};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 初始化日志
    tracing_subscriber::fmt::init();

    println!("🎵 Testing Audio Partitioning Strategies (Simple Version)...");

    // 创建测试音频数据
    let test_audio = create_test_audio_data(16000 * 10); // 10秒 @ 16kHz
    println!("✓ Created test audio: {} samples ({} seconds)", test_audio.len(), test_audio.len() as f64 / 16000.0);

    // 测试不同分区策略
    println!("\n=== Partition Strategy Comparison ===");
    test_partition_strategies_simple(&test_audio)?;

    // 测试分区配置优化
    println!("\n=== Partition Configuration Optimization ===");
    test_config_optimization(&test_audio)?;

    println!("\n✅ Audio Partitioning Tests Completed Successfully!");

    Ok(())
}

/// 创建测试音频数据
fn create_test_audio_data(sample_count: usize) -> Vec<f32> {
    let mut audio = Vec::with_capacity(sample_count);

    // 生成包含语音和静音的音频
    for i in 0..sample_count {
        let phase = (i as f64 * 2.0 * std::f64::consts::PI * 440.0 / 16000.0).sin();
        let envelope = if (i / 16000) % 4 == 0 { 1.0 } else { 0.1 }; // 每隔3秒有语音
        audio.push((phase * envelope * 0.5) as f32);
    }

    audio
}

/// 简化版分区策略测试
fn test_partition_strategies_simple(audio: &[f32]) -> Result<(), Box<dyn std::error::Error>> {
    let strategies = vec![
        (PartitionStrategy::FixedSize, "Fixed Size"),
        (PartitionStrategy::TimeWindow, "Time Window"),
        (PartitionStrategy::Adaptive, "Adaptive"),
        (PartitionStrategy::VADBased, "VAD Based"),
    ];

    for (strategy, name) in strategies {
        println!("\n--- Testing {} Strategy ---", name);

        let config = strategy.recommended_config();
        println!("Config: target_size={}, min_size={}, max_size={}",
                 config.target_partition_size,
                 config.min_partition_size,
                 config.max_partition_size);

        let mut partitioner = AudioPartitioner::new(config);

        let start = Instant::now();
        let partitions = partitioner.partition(audio, 16000)?;
        let duration = start.elapsed();

        let stats = partitioner.get_stats();

        println!("  ✓ Partitioned into {} segments in {:?}", partitions.len(), duration);
        println!("  • Average partition size: {:.1} samples", stats.avg_partition_size);
        println!("  • Total overlap samples: {}", stats.total_overlap_samples);
        println!("  • Processing rate: {:.0} samples/ms", audio.len() as f64 / duration.as_millis() as f64);

        // 分析分区质量
        analyze_partition_quality_simple(&partitions);

        // 演示分区优势
        demonstrate_partitioning_benefits(strategy, &partitions);
    }

    Ok(())
}

/// 测试配置优化
fn test_config_optimization(audio: &[f32]) -> Result<(), Box<dyn std::error::Error>> {
    println!("\n--- Configuration Optimization Test ---");

    // 测试不同配置参数
    let configs = vec![
        ("Small Partitions", 8000, 4000, 12000),    // 小分区
        ("Medium Partitions", 16000, 8000, 24000),  // 中等分区
        ("Large Partitions", 32000, 16000, 48000),  // 大分区
    ];

    for (name, target, min_size, max_size) in configs {
        println!("\n  {}:", name);

        let config = PartitionConfig {
            strategy: PartitionStrategy::Adaptive,
            target_partition_size: target,
            min_partition_size: min_size,
            max_partition_size: max_size,
            overlap_size: 1600,
            ..Default::default()
        };

        let mut partitioner = AudioPartitioner::new(config);

        let start = Instant::now();
        let partitions = partitioner.partition(audio, 16000)?;
        let duration = start.elapsed();

        let stats = partitioner.get_stats();

        println!("    • Partitions: {}", partitions.len());
        println!("    • Avg size: {:.1} samples", stats.avg_partition_size);
        println!("    • Processing time: {:?}", duration);

        // 计算效率指标
        let efficiency = calculate_partitioning_efficiency(&partitions);
        println!("    • Load balance score: {:.2} (1.0 = perfect)", efficiency);
    }

    Ok(())
}

/// 分析分区质量（简化版）
fn analyze_partition_quality_simple(partitions: &[funasr_ort_rust::core::partitioning::strategies::AudioPartition]) {
    if partitions.is_empty() {
        return;
    }

    let sizes: Vec<usize> = partitions.iter().map(|p| p.length()).collect();
    let avg_size = sizes.iter().sum::<usize>() as f64 / sizes.len() as f64;
    let max_size = *sizes.iter().max().unwrap();
    let min_size = *sizes.iter().min().unwrap();

    // 计算变异系数（标准化离散程度）
    let variance = sizes.iter()
        .map(|&size| (size as f64 - avg_size).powi(2))
        .sum::<f64>() / sizes.len() as f64;
    let std_dev = variance.sqrt();
    let cv = std_dev / avg_size; // 变异系数

    println!("  • Size distribution: min={}, max={}, avg={:.1}", min_size, max_size, avg_size);
    println!("  • Load balance: coefficient of variation = {:.2}", cv);

    if cv < 0.3 {
        println!("  ✓ Excellent load balance");
    } else if cv < 0.5 {
        println!("  ✓ Good load balance");
    } else {
        println!("  ⚠ Load balance needs improvement");
    }
}

/// 计算分区效率
fn calculate_partitioning_efficiency(partitions: &[funasr_ort_rust::core::partitioning::strategies::AudioPartition]) -> f64 {
    if partitions.is_empty() {
        return 0.0;
    }

    let sizes: Vec<usize> = partitions.iter().map(|p| p.length()).collect();
    let mean = sizes.iter().sum::<usize>() as f64 / sizes.len() as f64;

    // 使用标准差的倒数作为负载均衡分数（标准差越小，负载越均衡）
    let variance = sizes.iter()
        .map(|&size| (size as f64 - mean).powi(2))
        .sum::<f64>() / sizes.len() as f64;
    let std_dev = variance.sqrt();

    if std_dev < 0.01 {
        1.0 // 完美均衡
    } else {
        (1.0 / (1.0 + std_dev / mean)).min(1.0)
    }
}

/// 演示分区处理的优势
fn demonstrate_partitioning_benefits(strategy: PartitionStrategy, partitions: &[funasr_ort_rust::core::partitioning::strategies::AudioPartition]) {
    println!("  🚀 {} Strategy Benefits:", format!("{:?}", strategy));

    match strategy {
        PartitionStrategy::FixedSize => {
            println!("    • Predictable processing time");
            println!("    • Simple implementation");
            println!("    • Good for uniform audio content");
        }
        PartitionStrategy::TimeWindow => {
            println!("    • Consistent temporal processing");
            println!("    • Easy to understand boundaries");
            println!("    • Good for real-time applications");
        }
        PartitionStrategy::Adaptive => {
            println!("    • Intelligent sizing based on content");
            println!("    • Optimizes for audio complexity");
            println!("    • Balances performance and quality");
        }
        PartitionStrategy::VADBased => {
            println!("    • Focuses on speech segments");
            println!("    • Reduces unnecessary processing");
            println!("    • Ideal for speech recognition");
        }
        PartitionStrategy::Hybrid => {
            println!("    • Combines multiple strategies");
            println!("    • Best of all approaches");
            println!("    • Maximizes overall efficiency");
        }
    }

    if !partitions.is_empty() {
        let total_samples: usize = partitions.iter().map(|p| p.length()).sum();
        let total_overlap: usize = partitions.iter()
            .map(|p| p.metadata.overlap_info.front_overlap + p.metadata.overlap_info.back_overlap)
            .sum();

        let overlap_ratio = total_overlap as f64 / total_samples as f64;
        println!("    • Overhead efficiency: {:.1}% waste", overlap_ratio * 100.0);

        if overlap_ratio < 0.1 {
            println!("  ✓ Low overhead partitioning");
        } else if overlap_ratio < 0.2 {
            println!("  ✓ Moderate overhead");
        } else {
            println!("  ⚠ High overhead detected");
        }
    }
}