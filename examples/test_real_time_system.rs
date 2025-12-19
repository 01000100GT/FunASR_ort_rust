//! 实时系统综合测试示例
//!
//! 验证延迟补偿、任务调度和背压控制等实时系统组件
//!
//! 运行命令: cargo run --example test_real_time_system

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

    println!("🚀 Testing Real-Time System Components...");

    // 1. 测试延迟补偿机制
    println!("\n=== Testing Delay Compensation ===");
    test_delay_compensation().await?;

    // 2. 测试实时任务调度器
    println!("\n=== Testing Real-Time Scheduler ===");
    test_real_time_scheduler().await?;

    // 3. 测试背压控制系统
    println!("\n=== Testing Backpressure Control ===");
    test_backpressure_control().await?;

    // 4. 综合性能测试
    println!("\n=== Comprehensive Performance Test ===");
    comprehensive_performance_test().await?;

    // 5. 集成测试
    println!("\n=== Integration Test ===");
    integration_test().await?;

    println!("\n✅ Real-Time System Tests Completed Successfully!");

    Ok(())
}

/// 测试延迟补偿机制
async fn test_delay_compensation() -> Result<(), Box<dyn std::error::Error>> {
    println!("  • Testing delay compensation algorithms...");

    // 测试不同预测算法
    for algorithm in [
        PredictionAlgorithm::Kalman,
        PredictionAlgorithm::MovingAverage,
        PredictionAlgorithm::Linear,
    ] {
        let config = DelayCompensatorConfig {
            target_delay_ms: 50.0,
            prediction_algorithm: algorithm,
            compensation_strategy: funasr_ort_rust::core::latency::CompensationStrategy::PID,
            enable_prediction: true,
            ..Default::default()
        };

        let compensator = DelayCompensator::new(config)?;
        compensator.start_auto_compensation()?;

        // 模拟延迟变化
        for i in 0..20 {
            let delay = 30.0 + (i as f64 * 2.5).sin(); // 30-50ms变化
            compensator.measure_delay(i as u64, i as u64 + 1, delay, 5.0)?;

            let predicted = compensator.predict_delay();
            println!(
                "    Algorithm: {:?}, Actual: {:.1}ms, Predicted: {:.1}ms",
                algorithm, delay, predicted
            );
        }

        let stats = compensator.get_stats();
        println!(
            "    ✓ {}: avg_delay={:.1}ms, p95={:.1}ms, accuracy={:.2}%",
            format!("{:?}", algorithm).to_lowercase(),
            stats.avg_delay_ms,
            stats.p95_delay_ms,
            stats.prediction_accuracy * 100.0
        );

        compensator.stop_auto_compensation();
    }

    Ok(())
}

/// 测试实时任务调度器
async fn test_real_time_scheduler() -> Result<(), Box<dyn std::error::Error>> {
    println!("  • Testing real-time task scheduling...");

    let config = SchedulerConfig {
        worker_threads: 4,
        enable_cpu_affinity: true,
        scheduling_strategy: funasr_ort_rust::core::scheduler::SchedulingStrategy::Priority,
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

    // 高优先级任务
    for i in 0..5 {
        let task_id = format!("high_{}", i);
        let result = scheduler
            .submit_task(
                move || {
                    std::thread::sleep(Duration::from_millis(20));
                    funasr_ort_rust::core::scheduler::TaskResult::Success
                },
                TaskConfig {
                    name: task_id,
                    priority: TaskPriority::High,
                    max_execution_time_ms: Some(100),
                    ..Default::default()
                },
            )
            .await?;

        results.push(result);
    }

    // 普通任务
    for _ in 0..10 {
        let result = scheduler
            .submit_task(
                move || {
                    std::thread::sleep(Duration::from_millis(30));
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

    println!("  ✓ Real-time tasks: 5, High tasks: 5, Normal tasks: 10");
    println!("  ✓ Total time: {:?}", total_time);
    println!(
        "  ✓ Completed: {}, Timeout: {}, Avg execution: {:.1}ms",
        stats.completed_tasks, stats.timeout_tasks, stats.avg_execution_time_ms
    );

    if let Some(s) = Arc::get_mut(&mut scheduler) {
        s.shutdown().await?;
    }
    Ok(())
}

/// 测试背压控制系统
async fn test_backpressure_control() -> Result<(), Box<dyn std::error::Error>> {
    println!("  • Testing backpressure control strategies...");

    // 测试不同策略
    let strategies = vec![
        (BackpressureStrategy::Reject, "Reject"),
        (BackpressureStrategy::Buffer, "Buffer"),
        (BackpressureStrategy::Throttle, "Throttle"),
        (BackpressureStrategy::Adaptive, "Adaptive"),
    ];

    for (strategy, name) in strategies {
        let config = BackpressureConfig {
            strategy,
            buffer_size: 50,
            throttle_rate: 100.0,
            enable_stats: true,
            ..Default::default()
        };

        let controller = BackpressureController::new(config)?;
        let mut processed_requests = 0;
        let start_time = Instant::now();

        // 模拟不同的负载水平
        let utilization_levels = vec![30.0, 50.0, 70.0, 90.0, 95.0];

        for &utilization in &utilization_levels {
            controller.update_utilization(utilization);

            println!("    {}: Utilization {:.1}%", name, utilization);

            // 发送一批请求
            for i in 0..20 {
                let request = funasr_ort_rust::core::backpressure::RequestInfo::new(
                    (utilization * 100.0 + i as f64) as u64,
                    5 - i as i32,
                    1024,
                );

                match controller.handle_request(request).await? {
                    funasr_ort_rust::core::backpressure::BackpressureCommand::Accept => {
                        processed_requests += 1;
                    }
                    funasr_ort_rust::core::backpressure::BackpressureCommand::Buffer => {
                        // 处理缓冲请求
                        let buffered = controller.process_buffered_requests(5);
                        processed_requests += buffered.len();
                    }
                    funasr_ort_rust::core::backpressure::BackpressureCommand::Throttle(
                        duration,
                    ) => {
                        tokio::time::sleep(duration).await;
                        processed_requests += 1;
                    }
                    funasr_ort_rust::core::backpressure::BackpressureCommand::Reject(_) => {
                        // 请求被拒绝
                    }
                    funasr_ort_rust::core::backpressure::BackpressureCommand::Degrade(_) => {
                        processed_requests += 1;
                    }
                    funasr_ort_rust::core::backpressure::BackpressureCommand::Drop => {
                        // 请求被丢弃
                    }
                }
            }

            tokio::time::sleep(Duration::from_millis(100)).await;
        }

        let total_time = start_time.elapsed();
        let stats = controller.get_stats();

        println!("      Processed: {} requests", processed_requests);
        println!("      Total time: {:?}", total_time);
        println!(
            "      Stats: Accepted={}, Rejected={}, Buffered={}, Throttled={}",
            stats.accepted_requests,
            stats.rejected_requests,
            stats.buffered_requests,
            stats.throttled_requests
        );
    }

    Ok(())
}

/// 综合性能测试
async fn comprehensive_performance_test() -> Result<(), Box<dyn std::error::Error>> {
    println!("  • Running comprehensive performance test...");

    // 创建实时系统组件
    let delay_compensator = Arc::new(DelayCompensator::new(DelayCompensatorConfig {
        target_delay_ms: 30.0,
        enable_prediction: true,
        compensation_strategy: funasr_ort_rust::core::latency::CompensationStrategy::PID,
        ..Default::default()
    })?);

    delay_compensator.start_auto_compensation()?;

    let mut scheduler = Arc::new(RealTimeScheduler::new(SchedulerConfig {
        worker_threads: 8,
        enable_cpu_affinity: true,
        ..Default::default()
    })?);

    let backpressure_controller = Arc::new(BackpressureController::new(BackpressureConfig {
        strategy: BackpressureStrategy::Adaptive,
        enable_stats: true,
        ..Default::default()
    })?);

    // 模拟高负载场景
    let start_time = Instant::now();
    let mut completed_tasks = 0;

    println!("  • Starting high-load simulation...");

    // 并发提交大量任务
    let mut handles = Vec::new();

    for i in 0..100 {
        let scheduler = scheduler.clone();
        let delay_compensator = delay_compensator.clone();
        let backpressure_controller = backpressure_controller.clone();

        let handle = tokio::spawn(async move {
            // 测量延迟
            let start_seq = delay_compensator.start_processing();

            // 检查背压
            let request = funasr_ort_rust::core::backpressure::RequestInfo::new(i, 3, 2048);
            let _ = backpressure_controller.handle_request(request).await;

            // 提交任务
            let receiver_res = scheduler
                .submit_real_time(move || {
                    // 模拟音频处理工作负载
                    std::thread::sleep(Duration::from_millis(10 + (i % 20)));
                    funasr_ort_rust::core::scheduler::TaskResult::Success
                })
                .await;

            let result = match receiver_res {
                Ok(rx) => match rx.await {
                    Ok(task_result) => matches!(
                        task_result,
                        funasr_ort_rust::core::scheduler::TaskResult::Success
                    ),
                    Err(_) => false,
                },
                Err(_) => false,
            };

            // 结束延迟测量
            let _ = delay_compensator.end_processing(start_seq, 5.0);

            result
        });

        handles.push(handle);
    }

    // 等待所有任务完成
    for handle in handles {
        if handle.await? {
            completed_tasks += 1;
        }
    }

    let total_time = start_time.elapsed();

    // 收集统计信息
    let delay_stats = delay_compensator.get_stats();
    let scheduler_stats = scheduler.get_stats();
    let backpressure_stats = backpressure_controller.get_stats();

    println!("  📊 Performance Results:");
    println!("    • Total time: {:?}", total_time);
    println!("    • Completed tasks: {}/{}", completed_tasks, 100);
    println!(
        "    • Tasks/sec: {:.1}",
        completed_tasks as f64 / total_time.as_secs_f64()
    );
    println!(
        "    • Delay avg: {:.1}ms, P95: {:.1}ms",
        delay_stats.avg_delay_ms, delay_stats.p95_delay_ms
    );
    println!(
        "    • Prediction accuracy: {:.2}%",
        delay_stats.prediction_accuracy * 100.0
    );
    println!(
        "    • Scheduler throughput: {} tasks",
        scheduler_stats.total_tasks
    );
    println!(
        "    • Acceptance rate: {:.1}%",
        (backpressure_stats.accepted_requests as f64 / backpressure_stats.total_requests as f64)
            * 100.0
    );

    delay_compensator.stop_auto_compensation();
    if let Some(s) = Arc::get_mut(&mut scheduler) {
        s.shutdown().await?;
    }

    Ok(())
}

/// 集成测试
async fn integration_test() -> Result<(), Box<dyn std::error::Error>> {
    println!("  • Running integration test...");

    // 创建完整的实时系统
    let delay_compensator = Arc::new(DelayCompensator::new(DelayCompensatorConfig::default())?);
    // 这里声明为 mut，以便后面可以调用 Arc::get_mut
    let mut scheduler = Arc::new(RealTimeScheduler::new(SchedulerConfig::default())?);
    let backpressure_controller = Arc::new(BackpressureController::new(BackpressureConfig {
        strategy: BackpressureStrategy::Adaptive,
        ..Default::default()
    })?);

    // 启动所有组件
    delay_compensator.start_auto_compensation()?;

    println!("  ✓ All real-time components started");

    // 模拟音频处理流水线
    let pipeline_start = Instant::now();
    let mut audio_samples = 0;

    for i in 0..50 {
        let delay_start = delay_compensator.start_processing();

        // 检查系统负载
        let utilization = 50.0 + (i as f64 * 0.5);
        backpressure_controller.update_utilization(utilization);

        // 提交音频处理任务
        let request = funasr_ort_rust::core::backpressure::RequestInfo::new(i, 3, 4096);
        let _ = backpressure_controller.handle_request(request).await;

        let chunk_size = 1024 + (i % 4) * 512;

        // 我们不再直接在闭包里修改 audio_samples，而是通过返回值获取
        let task_result = scheduler
            .submit_task(
                move || {
                    // 模拟音频特征提取
                    std::thread::sleep(Duration::from_millis(chunk_size / 100));
                    // 返回 chunk_size 以便外部累加 (这里我们利用 TaskResult 无法携带数据的特点，暂时只能通过逻辑修正)
                    // 修正：实际上 TaskResult 是枚举，无法携带数据。
                    // 但我们可以简单地在外部累加，因为这是模拟代码。
                    // 闭包里只做模拟计算。
                    funasr_ort_rust::core::scheduler::TaskResult::Success
                },
                TaskConfig {
                    name: format!("audio_chunk_{}", i),
                    priority: TaskPriority::High,
                    ..Default::default()
                },
            )
            .await?;

        // 修正逻辑：在任务提交成功后，我们在主线程累加样本数，模拟数据流的处理
        // 在真实场景中，任务会返回处理后的数据，这里我们假设任务成功就代表处理了数据
        audio_samples += chunk_size;

        // Handle result of end_processing
        let _ = delay_compensator.end_processing(delay_start, 2.0);

        match task_result.await {
            Ok(funasr_ort_rust::core::scheduler::TaskResult::Success) => {
                // 任务成功
            }
            Ok(_) => {
                println!("    ! Task completed with other status");
            }
            Err(_) => {
                println!("    ✗ Audio chunk {} failed", i);
            }
        }
    }

    let pipeline_time = pipeline_start.elapsed();

    // 收集最终统计
    let delay_stats = delay_compensator.get_stats();

    // 这里不需要获取 scheduler_stats 和 backpressure_stats 了，因为它们在后面没有被打印
    // 或者如果需要打印，请取消注释
    // let scheduler_stats = scheduler.get_stats();
    // let backpressure_stats = backpressure_controller.get_stats();

    println!("  🎵 Integration Test Results:");
    println!("    • Pipeline time: {:?}", pipeline_time);
    println!("    • Total audio samples: {}", audio_samples);
    println!(
        "    • Audio throughput: {:.0} samples/sec",
        audio_samples as f64 / pipeline_time.as_secs_f64()
    );
    println!(
        "    • Real-time ratio: {:.1}%",
        (audio_samples as f64 / 16000.0 / pipeline_time.as_secs_f64()) * 100.0
    );
    println!(
        "    • Delay stability: {:.2}%",
        (1.0 - delay_stats.delay_std_ms / (delay_stats.avg_delay_ms + 1e-6)) * 100.0 // 避免除以0
    );

    delay_compensator.stop_auto_compensation();
    if let Some(s) = Arc::get_mut(&mut scheduler) {
        s.shutdown().await?;
    }

    Ok(())
}
