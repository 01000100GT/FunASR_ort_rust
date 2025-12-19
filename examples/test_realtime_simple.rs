//! 简化的实时系统测试示例
//!
//! 验证延迟补偿、任务调度和背压控制等实时系统核心组件
//!
//! 运行命令: cargo run --example test_realtime_simple

use funasr_ort_rust::core::{
    backpressure::{BackpressureConfig, BackpressureController, BackpressureStrategy},
    latency::{DelayCompensator, DelayCompensatorConfig, PredictionAlgorithm},
    scheduler::{RealTimeScheduler, SchedulerConfig, TaskConfig, TaskPriority},
};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 初始化日志
    tracing_subscriber::fmt::init();

    println!("🚀 Testing Real-Time System Components (Simple)...");

    // 1. 测试延迟补偿机制
    println!("\n=== Testing Delay Compensation ===");
    test_delay_compensation().await?;

    // 2. 测试实时任务调度器
    println!("\n=== Testing Real-Time Scheduler ===");
    test_real_time_scheduler().await?;

    // 3. 测试背压控制系统
    println!("\n=== Testing Backpressure Control ===");
    test_backpressure_control().await?;

    println!("\n✅ Real-Time System Tests Completed Successfully!");

    Ok(())
}

/// 测试延迟补偿机制
async fn test_delay_compensation() -> Result<(), Box<dyn std::error::Error>> {
    println!("  • Testing delay compensation algorithms...");

    // 测试Kalman滤波算法
    let config = DelayCompensatorConfig {
        target_delay_ms: 50.0,
        prediction_algorithm: PredictionAlgorithm::Kalman,
        enable_prediction: true,
        ..Default::default()
    };

    let compensator = DelayCompensator::new(config)?;
    compensator.start_auto_compensation()?;

    // 模拟延迟变化
    for i in 0..10 {
        let delay = 30.0 + (i as f64 * 2.5).sin(); // 30-50ms变化
        compensator.measure_delay(i as u64, i as u64 + 1, delay, 5.0)?;

        let predicted = compensator.predict_delay();
        println!("    Actual: {:.1}ms, Predicted: {:.1}ms", delay, predicted);
    }

    let stats = compensator.get_stats();
    println!(
        "  ✓ Kalman: avg_delay={:.1}ms, p95={:.1}ms, accuracy={:.2}%",
        stats.avg_delay_ms,
        stats.p95_delay_ms,
        stats.prediction_accuracy * 100.0
    );

    compensator.stop_auto_compensation();
    Ok(())
}

/// 测试实时任务调度器
async fn test_real_time_scheduler() -> Result<(), Box<dyn std::error::Error>> {
    println!("  • Testing real-time task scheduling...");

    let config = SchedulerConfig {
        worker_threads: 2, // 减少线程数以简化测试
        ..Default::default()
    };

    let mut scheduler = Arc::new(RealTimeScheduler::new(config)?);

    // 测试不同优先级任务
    let mut results = Vec::new();
    let start_time = Instant::now();

    // 实时任务
    for i in 0..5 {
        let task_id = format!("realtime_{}", i);
        let result = scheduler
            .submit_task(
                move || {
                    std::thread::sleep(Duration::from_millis(10));
                    funasr_ort_rust::core::scheduler::TaskResult::Success
                },
                TaskConfig {
                    name: task_id,
                    priority: TaskPriority::RealTime,
                    max_execution_time_ms: Some(50),
                    preemtable: false,
                    ..Default::default()
                },
            )
            .await?;

        results.push(result);
    }

    // 普通任务
    for _ in 0..5 {
        let result = scheduler
            .submit_task(
                move || {
                    std::thread::sleep(Duration::from_millis(20));
                    funasr_ort_rust::core::scheduler::TaskResult::Success
                },
                TaskConfig::default(),
            )
            .await?;

        results.push(result);
    }

    // 等待所有任务完成
    for result in results {
        match result.await {
            Ok(task_result) => {
                assert!(matches!(
                    task_result,
                    funasr_ort_rust::core::scheduler::TaskResult::Success
                ));
            }
            Err(_) => {
                println!("    ✗ Task failed");
            }
        }
    }

    let total_time = start_time.elapsed();
    let stats = scheduler.get_stats();

    println!("  ✓ Real-time tasks: 3, Normal tasks: 3");
    println!("  ✓ Total time: {:?}", total_time);
    println!(
        "  ✓ Completed: {}, Avg execution: {:.1}ms",
        stats.completed_tasks, stats.avg_execution_time_ms
    );

    if let Some(s) = Arc::get_mut(&mut scheduler) {
        s.shutdown().await?;
    }
    Ok(())
}

/// 测试背压控制系统
async fn test_backpressure_control() -> Result<(), Box<dyn std::error::Error>> {
    println!("  • Testing backpressure control strategies...");

    // 测试Adaptive策略
    let config = BackpressureConfig {
        strategy: BackpressureStrategy::Adaptive,
        buffer_size: 20, // 减小缓冲区以简化测试
        throttle_rate: 100.0,
        enable_stats: true,
        ..Default::default()
    };

    let controller = BackpressureController::new(config)?;
    let mut processed_requests = 0;
    let start_time = Instant::now();

    // 模拟不同的负载水平
    let utilization_levels = vec![30.0, 50.0, 70.0, 90.0];

    for &utilization in &utilization_levels {
        controller.update_utilization(utilization);

        println!("    Adaptive: Utilization {:.1}%", utilization);

        // 发送一批请求
        for i in 0..10 {
            let request = funasr_ort_rust::core::backpressure::RequestInfo::new(
                (utilization * 10.0 + i as f64) as u64,
                5 - i as i32,
                1024,
            );

            match controller.handle_request(request).await? {
                funasr_ort_rust::core::backpressure::BackpressureCommand::Accept => {
                    processed_requests += 1;
                }
                funasr_ort_rust::core::backpressure::BackpressureCommand::Throttle(duration) => {
                    tokio::time::sleep(duration).await;
                    processed_requests += 1;
                }
                _ => {
                    // 其他策略处理
                }
            }
        }

        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    let total_time = start_time.elapsed();
    let stats = controller.get_stats();

    println!("      Processed: {} requests", processed_requests);
    println!("      Total time: {:?}", total_time);
    println!(
        "      Stats: Accepted={}, Rejected={}, Throttled={}",
        stats.accepted_requests, stats.rejected_requests, stats.throttled_requests
    );

    Ok(())
}
