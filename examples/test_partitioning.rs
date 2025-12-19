//! 音频分区处理策略测试示例
//!
//! 运行命令: cargo run --example test_partitioning

use std::time::Instant;
use std::sync::Arc;
use funasr_ort_rust::{
    services::{ResamplingConfig, ResamplingStrategy},
    core::partitioning::{
        PartitionStrategy, PartitionConfig, AudioPartitioner, AudioPartition,
        PartitionScheduler, SchedulingStrategy, TaskPriority,
        scheduler::TaskStatus,
    },
};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 初始化日志
    tracing_subscriber::fmt::init();

    println!("🎵 Testing Audio Partitioning Strategies...");

    // 创建测试音频数据
    let test_audio = create_test_audio_data(16000 * 30); // 30秒 @ 16kHz
    println!("✓ Created test audio: {} samples ({} seconds)", test_audio.len(), test_audio.len() as f64 / 16000.0);

    // 测试1: 不同分区策略对比
    println!("\n=== Test 1: Partition Strategy Comparison ===");
    test_partition_strategies(&test_audio).await?;

    // 测试2: 分区调度器测试
    println!("\n=== Test 2: Partition Scheduler Test ===");
    test_partition_scheduler(&test_audio).await?;

    // 测试3: 混合策略测试
    println!("\n=== Test 3: Hybrid Strategy Test ===");
    test_hybrid_strategy(&test_audio).await?;

    // 测试4: 性能统计对比
    println!("\n=== Test 4: Performance Statistics ===");
    test_performance_statistics(&test_audio).await?;

    // 测试5: 大规模分区测试
    println!("\n=== Test 5: Large-Scale Partitioning ===");
    test_large_scale_partitioning(&test_audio).await?;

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

/// 测试不同分区策略
async fn test_partition_strategies(audio: &[f32]) -> Result<(), Box<dyn std::error::Error>> {
    let strategies = vec![
        PartitionStrategy::FixedSize,
        PartitionStrategy::TimeWindow,
        PartitionStrategy::Adaptive,
        PartitionStrategy::VADBased,
        PartitionStrategy::Hybrid,
    ];

    for strategy in strategies {
        println!("\n--- Testing {:?} Strategy ---", strategy);
        println!("Description: {}", strategy.description());

        let config = strategy.recommended_config();
        let mut partitioner = AudioPartitioner::new(config);

        let start = Instant::now();
        let partitions = partitioner.partition(audio, 16000)?;
        let duration = start.elapsed();

        let stats = partitioner.get_stats();

        println!("  ✓ Partitioned into {} segments in {:?}", partitions.len(), duration);
        println!("  • Average partition size: {:.1} samples", stats.avg_partition_size);
        println!("  • Total overlap samples: {}", stats.total_overlap_samples);

        if strategy == PartitionStrategy::VADBased {
            println!("  • Speech segments detected: {}", stats.speech_segments_detected);
        }

        // 分析分区质量
        analyze_partition_quality(&partitions);
    }

    Ok(())
}

/// 测试分区调度器
async fn test_partition_scheduler(audio: &[f32]) -> Result<(), Box<dyn std::error::Error>> {
    println!("\n--- Testing Partition Scheduler ---");

    // 创建分区器
    let config = PartitionConfig::default();
    let mut partitioner = AudioPartitioner::new(config);
    let partitions = partitioner.partition(audio, 16000)?;

    println!("✓ Created {} partitions for scheduling", partitions.len());

    // 测试不同调度策略
    let scheduling_strategies = vec![
        SchedulingStrategy::FIFO,
        SchedulingStrategy::ShortestFirst,
        SchedulingStrategy::WeightedPriority,
    ];

    for strategy in scheduling_strategies {
        println!("\n  Testing {:?} scheduling:", strategy);

        let mut scheduler = PartitionScheduler::new(strategy);

        // 取前10个分区进行调度测试
        let test_partitions: Vec<_> = partitions.iter().take(10).cloned().collect();
        let start = Instant::now();

        let mut receivers = Vec::new();
        for partition in test_partitions {
            let receiver = scheduler.schedule_partition(partition).await?;
            receivers.push(receiver);
        }

        let total_tasks = receivers.len();

        // 等待所有任务完成
        let mut completed = 0;
        let mut total_time = 0.0;

        for receiver in receivers {
            match receiver.await {
                Ok(result) => {
                    if result.status == TaskStatus::Completed {
                        completed += 1;
                        total_time += result.actual_duration_ms;
                    }
                }
                Err(_) => {
                    println!("    ⚠ Task cancelled");
                }
            }
        }

        let duration = start.elapsed();
        println!("    ✓ Completed {}/{} tasks in {:?}", completed, total_tasks, duration);
        if completed > 0 {
            println!("    • Average task execution time: {:.2}ms", total_time / completed as f64);
        }

        let stats = scheduler.get_stats().await;
        println!("    • Completion rate: {:.1}%", stats.completion_rate * 100.0);
        println!("    • Average wait time: {:.2}ms", stats.avg_wait_time_ms);
    }

    Ok(())
}

/// 测试混合策略
async fn test_hybrid_strategy(audio: &[f32]) -> Result<(), Box<dyn std::error::Error>> {
    println!("\n--- Testing Hybrid Strategy ---");

    // 创建混合策略配置
    let config = PartitionConfig {
        strategy: PartitionStrategy::Hybrid,
        target_partition_size: 16000 * 8,  // 8秒
        min_partition_size: 16000 * 2,
        max_partition_size: 16000 * 20,
        overlap_size: 16000 * 1,
        vad_threshold: 0.4,
        min_silence_length: 16000 * 1,
        ..Default::default()
    };

    let mut partitioner = AudioPartitioner::new(config);
    let partitions = partitioner.partition(audio, 16000)?;

    println!("✓ Hybrid strategy created {} partitions", partitions.len());

    // 分析混合策略的优势
    let speech_partitions = partitions.iter()
        .filter(|p| p.metadata.contains_speech)
        .count();
    let avg_speech_size = partitions.iter()
        .filter(|p| p.metadata.contains_speech)
        .map(|p| p.length())
        .sum::<usize>() / speech_partitions.max(1) as usize;

    println!("  • Speech partitions: {}", speech_partitions);
    println!("  • Average speech partition size: {} samples", avg_speech_size);

    // 展示智能分区效果
    demonstrate_intelligent_partitioning(&partitions).await;

    Ok(())
}

/// 测试性能统计
async fn test_performance_statistics(audio: &[f32]) -> Result<(), Box<dyn std::error::Error>> {
    println!("\n--- Performance Statistics ---");

    let strategies = vec![
        (PartitionStrategy::FixedSize, "Fixed Size"),
        (PartitionStrategy::Adaptive, "Adaptive"),
        (PartitionStrategy::Hybrid, "Hybrid"),
    ];

    for (strategy, name) in strategies {
        println!("\n  {} Strategy:", name);

        let mut total_time = 0.0;
        let mut total_partitions = 0;
        let mut avg_size = 0.0;

        // 多次测试以获得稳定的统计数据
        for _ in 0..3 {
            let config = strategy.recommended_config();
            let mut partitioner = AudioPartitioner::new(config);

            let start = Instant::now();
            let partitions = partitioner.partition(audio, 16000)?;
            let duration = start.elapsed().as_millis() as f64;

            let stats = partitioner.get_stats();

            total_time += duration;
            total_partitions += partitions.len();
            avg_size += stats.avg_partition_size;
        }

        let runs = 3;
        println!("    • Average partitioning time: {:.2}ms", total_time / runs as f64);
        println!("    • Average partitions created: {:.1}", total_partitions as f64 / runs as f64);
        println!("    • Average partition size: {:.1} samples", avg_size / runs as f64);

        // 计算效率指标
        let partitioning_rate = audio.len() as f64 / (total_time / runs as f64);
        println!("    • Partitioning rate: {:.0} samples/ms", partitioning_rate);
    }

    Ok(())
}

/// 测试大规模分区处理
async fn test_large_scale_partitioning(audio: &[f32]) -> Result<(), Box<dyn std::error::Error>> {
    println!("\n--- Large-Scale Partitioning ---");

    // 创建大音频数据（5分钟）
    let large_audio = create_large_test_audio(16000 * 60 * 5); // 5分钟 @ 16kHz
    println!("✓ Created large test audio: {} samples ({} minutes)",
             large_audio.len(), large_audio.len() as f64 / 16000.0 / 60.0);

    // 测试不同策略在大规模数据上的表现
    let strategies = vec![
        (PartitionStrategy::Adaptive, "Adaptive"),
        (PartitionStrategy::Hybrid, "Hybrid"),
    ];

    for (strategy, name) in strategies {
        println!("\n  {} with large audio:", name);

        let config = PartitionConfig {
            strategy,
            target_partition_size: 16000 * 10,  // 10秒
            max_concurrent_partitions: 16,
            ..Default::default()
        };

        let mut partitioner = AudioPartitioner::new(config);

        // 内存使用监控
        let start = Instant::now();
        let partitions = partitioner.partition(&large_audio, 16000)?;
        let duration = start.elapsed();

        println!("    ✓ Partitioned {} samples into {} partitions in {:?}",
                 large_audio.len(), partitions.len(), duration);

        // 大规模分区分析
        analyze_large_scale_partitions(&partitions);

        // 测试并发调度
        test_concurrent_scheduling(&partitions).await?;
    }

    Ok(())
}

/// 创建大型测试音频
fn create_large_test_audio(sample_count: usize) -> Vec<f32> {
    let mut audio = Vec::with_capacity(sample_count);

    for i in 0..sample_count {
        let t = i as f64 / 16000.0;

        // 混合多个频率以创建更复杂的音频
        let signal = (t * 440.0 * 2.0 * std::f64::consts::PI).sin() * 0.3 +
                     (t * 880.0 * 2.0 * std::f64::consts::PI).sin() * 0.2 +
                     (t * 220.0 * 2.0 * std::f64::consts::PI).sin() * 0.1;

        // 添加语音和静音模式
        let envelope = if ((i / 16000) % 10) < 7 { 1.0 } else { 0.05 };

        // 添加噪声
        let noise: f64 = (i % 100) as f64 * 0.0001; // 简单的确定性噪声

        audio.push((signal * envelope + noise) as f32);
    }

    audio
}

/// 分析分区质量
fn analyze_partition_quality(partitions: &[AudioPartition]) {
    if partitions.is_empty() {
        return;
    }

    let sizes: Vec<usize> = partitions.iter().map(|p| p.length()).collect();
    let avg_size = sizes.iter().sum::<usize>() as f64 / sizes.len() as f64;
    let max_size = *sizes.iter().max().unwrap();
    let min_size = *sizes.iter().min().unwrap();
    let variance = sizes.iter()
        .map(|&size| (size as f64 - avg_size).powi(2))
        .sum::<f64>() / sizes.len() as f64;

    println!("  • Size distribution: min={}, max={}, avg={:.1}, variance={:.1}",
             min_size, max_size, avg_size, variance);

    let speech_count = partitions.iter().filter(|p| p.metadata.contains_speech).count();
    println!("  • Speech partitions: {}/{} ({:.1}%)",
             speech_count, partitions.len(), speech_count as f64 / partitions.len() as f64 * 100.0);
}

/// 展示智能分区效果
async fn demonstrate_intelligent_partitioning(partitions: &[AudioPartition]) {
    println!("  Intelligent partitioning benefits:");

    // 计算负载均衡度
    let sizes: Vec<f64> = partitions.iter().map(|p| p.length() as f64).collect();
    let mean = sizes.iter().sum::<f64>() / sizes.len() as f64;
    let cv = (sizes.iter().map(|&s| (s - mean).powi(2)).sum::<f64>() / sizes.len() as f64).sqrt() / mean;

    println!("    • Load balancing coefficient of variation: {:.2}", cv);
    println!("    • Optimal CV < 0.3, {}{}",
             if cv < 0.3 { "✓ " } else { "✗ " },
             if cv < 0.3 { "Well balanced" } else { "Needs improvement" });

    // 计算重叠效率
    let total_overlap: usize = partitions.iter()
        .map(|p| p.metadata.overlap_info.front_overlap + p.metadata.overlap_info.back_overlap)
        .sum();
    let overlap_ratio = total_overlap as f64 / partitions.iter().map(|p| p.length()).sum::<usize>() as f64;

    println!("    • Overlap ratio: {:.1}% (optimal: 5-15%)", overlap_ratio * 100.0);
}

/// 分析大规模分区
fn analyze_large_scale_partitions(partitions: &[AudioPartition]) {
    println!("    Large-scale partition analysis:");

    // 分区大小分布
    let mut size_ranges = HashMap::new();
    for partition in partitions {
        let size = partition.length();
        let range = match size {
            s if s < 16000 * 5 => "Small (<5s)",
            s if s < 16000 * 15 => "Medium (5-15s)",
            s if s < 16000 * 30 => "Large (15-30s)",
            _ => "XLarge (>30s)",
        };
        *size_ranges.entry(range).or_insert(0) += 1;
    }

    for (range, count) in size_ranges {
        println!("      • {}: {} partitions", range, count);
    }

    // 内存效率
    let total_samples: usize = partitions.iter().map(|p| p.length()).sum();
    let overlap_samples: usize = partitions.iter()
        .map(|p| p.metadata.overlap_info.front_overlap + p.metadata.overlap_info.back_overlap)
        .sum();

    let memory_efficiency = 1.0 - (overlap_samples as f64 / total_samples as f64);
    println!("    • Memory efficiency: {:.1}%", memory_efficiency * 100.0);
}

/// 测试并发调度
async fn test_concurrent_scheduling(partitions: &[AudioPartition]) -> Result<(), Box<dyn std::error::Error>> {
    println!("  Concurrent scheduling test:");

    let mut scheduler = PartitionScheduler::new(SchedulingStrategy::LoadBalanced);

    // 限制测试分区数量以避免超时
    let test_partitions: Vec<_> = partitions.iter().take(50).cloned().collect();

    let start = Instant::now();
    let receivers = scheduler.schedule_batch(test_partitions).await?;
    let total_tasks = receivers.len();

    // 并发等待结果
    let mut completed = 0;
    let mut total_time = 0.0;

    for receiver in receivers {
        match receiver.await {
            Ok(result) => {
                if result.status == TaskStatus::Completed {
                    completed += 1;
                    total_time += result.actual_duration_ms;
                }
            }
            Err(_) => {}
        }
    }

    let duration = start.elapsed();
    println!("    • Completed {}/{} tasks concurrently in {:?}", completed, total_tasks, duration);

    if completed > 0 {
        let throughput = completed as f64 / duration.as_secs_f64();
        println!("    • Concurrent throughput: {:.1} tasks/sec", throughput);
        println!("    • Average task time: {:.2}ms", total_time / completed as f64);
    }

    Ok(())
}

// 需要添加rand依赖和HashMap导入
use std::collections::HashMap;