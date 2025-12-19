//! 流式音频处理架构测试示例
//!
//! 演示完整的流式处理系统，包括缓冲区、重采样器、控制器和管道

use std::time::{Duration, Instant};
                              use std::sync::Arc;
use funasr_ort_rust::core::streaming::*;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 初始化日志
    tracing_subscriber::fmt::init();

    println!("🎵 Testing Streaming Audio Processing Architecture...");

    // 1. 测试流式缓冲区
    println!("\n=== Testing Stream Buffer ===");
    test_stream_buffer().await?;

    // 2. 测试流式重采样器
    println!("\n=== Testing Streaming Resampler ===");
    test_streaming_resampler().await?;

    // 3. 测试流式控制器
    println!("\n=== Testing Stream Controller ===");
    test_stream_controller().await?;

    // 4. 测试流式管道
    println!("\n=== Testing Stream Pipeline ===");
    test_stream_pipeline().await?;

    // 5. 测试完整流式架构
    println!("\n=== Testing Complete Streaming Architecture ===");
    test_complete_architecture().await?;

    println!("\n✅ Streaming Architecture Tests Completed Successfully!");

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
        enable_adaptive_chunk_size: true,
        ..Default::default()
    };

    let resampler = StreamingResampler::new(config)?;
    println!("✓ Created streaming resampler: 16kHz -> 44.1kHz");

    // 启动重采样器
    resampler.start().await?;
    println!("✓ Started streaming resampler");

    // 写入测试数据
    let test_audio = create_test_audio(16000 * 2); // 2秒 @ 16kHz
    let written = resampler.write_input(&test_audio).await?;
    println!("✓ Written {} input samples", written);

    // 等待处理
    tokio::time::sleep(Duration::from_millis(100)).await;

    // 读取输出数据
    let output_data = resampler.read_output(8192).await?;
    println!("✓ Read {} output samples", output_data.len());

    // 获取统计信息
    let stats = resampler.get_stats().await;
    println!("✓ Resampler stats:");
    println!("  • Total processed: {} samples", stats.total_samples_processed);
    println!("  • Avg latency: {:.2}ms", stats.avg_latency_ms);
    println!("  • Real-time ratio: {:.2}", stats.real_time_ratio);

    // 健康检查
    let health = resampler.health_check().await?;
    println!("✓ Overall health score: {:.2}", health.overall_health_score);

    // 停止重采样器
    resampler.stop().await?;
    println!("✓ Stopped streaming resampler");

    Ok(())
}

/// 测试流式控制器
async fn test_stream_controller() -> Result<(), Box<dyn std::error::Error>> {
    let config = ControllerConfig {
        max_sessions: 10,
        session_timeout_seconds: 60,
        auto_cleanup: true,
        ..Default::default()
    };

    let controller = StreamController::new(config)?;
    println!("✓ Created stream controller");

    // 创建多个会话
    let session_ids = vec![
        controller.create_session(None).await?,
        controller.create_session(None).await?,
        controller.create_session(None).await?,
    ];
    println!("✓ Created {} sessions", session_ids.len());

    // 列出会话
    let sessions = controller.list_sessions().await?;
    println!("✓ Total sessions: {}", sessions.len());

    // 测试会话音频处理
    for (i, session_id) in session_ids.iter().enumerate() {
        let session = controller.get_session(session_id).await?;

        // 写入不同大小的音频数据
        let test_audio = create_test_audio(16000 * (i + 1)); // (i+1)秒音频
        let written = session.write_audio(&test_audio).await?;
        println!("✓ Session {}: written {} samples", i + 1, written);

        // 等待处理
        tokio::time::sleep(Duration::from_millis(50)).await;

        // 读取输出
        let output = session.read_audio(written * 2).await?;
        println!("✓ Session {}: read {} output samples", i + 1, output.len());
    }

    // 健康检查所有会话
    let health_map = controller.health_check(None).await?;
    println!("✓ Health checked {} sessions", health_map.len());

    // 获取统计信息
    let stats = controller.get_stats().await?;
    println!("✓ Controller stats:");
    println!("  • Total sessions: {}", stats.total_sessions);
    println!("  • Active sessions: {}", stats.active_sessions);
    println!("  • Avg session duration: {:.2}s", stats.avg_session_duration_seconds);

    // 清理会话
    for session_id in &session_ids {
        controller.delete_session(session_id).await?;
    }
    println!("✓ Cleaned up all sessions");

    controller.shutdown().await?;
    println!("✓ Controller shutdown completed");

    Ok(())
}

/// 测试流式管道
async fn test_stream_pipeline() -> Result<(), Box<dyn std::error::Error>> {
    let config = PipelineConfig {
        stages: vec![
            PipelineStage::Resampling,
            PipelineStage::FeatureExtraction,
            PipelineStage::Normalization,
        ],
        concurrency: 2,
        enable_batching: true,
        batch_size: 3,
        ..Default::default()
    };

    let pipeline = StreamPipeline::new(config)?;
    println!("✓ Created stream pipeline with {} stages", 3);

    // 创建会话
    let session_config = PipelineSessionConfig {
        input_sample_rate: 16000,
        output_sample_rate: 22050,
        enabled_stages: vec![
            PipelineStage::Resampling,
            PipelineStage::FeatureExtraction,
        ],
        ..Default::default()
    };

    let session_id = pipeline.create_session(Some(session_config)).await?;
    println!("✓ Created pipeline session: {}", session_id);

    // 单个音频处理
    let test_audio = create_test_audio(16000); // 1秒音频
    let processed = pipeline.process_audio(&session_id, test_audio.clone()).await?;
    println!("✓ Processed single audio: {} -> {} samples",
             test_audio.len(), processed.len());

    // 批量处理
    let batch_data = vec![
        create_test_audio(8000),
        create_test_audio(8000),
        create_test_audio(8000),
    ];

    let start = Instant::now();
    let batch_results = pipeline.process_batch(&session_id, batch_data).await?;
    let duration = start.elapsed();

    println!("✓ Processed batch of {} audio chunks in {:?}",
             batch_results.len(), duration);

    // 获取管道状态
    let status = pipeline.get_status().await?;
    println!("✓ Pipeline status:");
    println!("  • Is running: {}", status.is_running);
    println!("  • Active sessions: {}", status.active_sessions);
    println!("  • Error rate: {:.2}%", status.error_rate * 100.0);
    println!("  • Avg latency: {:.2}ms", status.avg_latency_ms);
    println!("  • Throughput: {:.0} samples/sec", status.throughput_samples_per_sec);

    // 获取统计信息
    let stats = pipeline.get_stats().await?;
    println!("✓ Pipeline stats:");
    println!("  • Total requests: {}", stats.total_requests);
    println!("  • Success rate: {:.1}%",
             (stats.successful_requests as f64 / stats.total_requests as f64) * 100.0);
    println!("  • Total samples: {}", stats.total_samples_processed);
    println!("  • Avg batch size: {:.1}", stats.avg_batch_size);

    pipeline.shutdown().await?;
    println!("✓ Pipeline shutdown completed");

    Ok(())
}

/// 测试完整流式架构
async fn test_complete_architecture() -> Result<(), Box<dyn std::error::Error>> {
    println!("🚀 Testing Complete Streaming Architecture Integration...");

    // 1. 创建高级配置
    let controller_config = ControllerConfig {
        max_sessions: 20,
        session_timeout_seconds: 120,
        health_check_interval_ms: 10000,
        auto_cleanup: true,
        ..Default::default()
    };

    let pipeline_config = PipelineConfig {
        controller_config: controller_config.clone(),
        stages: vec![
            PipelineStage::Resampling,
            PipelineStage::VAD,
            PipelineStage::FeatureExtraction,
            PipelineStage::Normalization,
        ],
        concurrency: 4,
        enable_batching: true,
        batch_size: 5,
        ..Default::default()
    };

    // 2. 创建组件
    let controller = StreamController::new(controller_config)?;
    let pipeline = Arc::new(StreamPipeline::new(pipeline_config)?);
    println!("✓ Created complete streaming architecture");

    // 3. 创建多个会话进行压力测试
    let mut session_ids: Vec<String> = Vec::new();
    let num_sessions = 10;

    for i in 0..num_sessions {
        let session_config = PipelineSessionConfig {
            input_sample_rate: if i % 2 == 0 { 8000 } else { 16000 },
            output_sample_rate: if i % 3 == 0 { 44100 } else { 22050 },
            enabled_stages: vec![
                PipelineStage::Resampling,
                PipelineStage::FeatureExtraction,
            ],
            ..Default::default()
        };

        let session_id = pipeline.create_session(Some(session_config)).await?;
        session_ids.push(session_id);
    }

    println!("✓ Created {} concurrent sessions", num_sessions);

    // 4. 并发音频处理
    let start_time = Instant::now();
    let mut handles = Vec::new();

    for (i, session_id) in session_ids.iter().enumerate() {
        let session_id = session_id.clone();
        let pipeline = pipeline.clone();
        let handle = tokio::spawn(async move {
            // 每个会话处理不同数量的音频
            let num_chunks = (i % 3) + 1;
            let mut total_processed = 0;

            for j in 0..num_chunks {
                let audio_size = 16000 * (j + 1); // 1秒, 2秒, 3秒
                let test_audio = create_test_audio(audio_size);

                match pipeline.process_audio(&session_id, test_audio).await {
                    Ok(processed) => {
                        total_processed += processed.len();
                    }
                    Err(e) => {
                        eprintln!("Session {} chunk {} failed: {}", session_id, j, e);
                    }
                }

                // 模拟实时间隔
                tokio::time::sleep(Duration::from_millis(50)).await;
            }

            (session_id, total_processed)
        });

        handles.push(handle);
    }

    // 等待所有处理完成
    let mut total_output_samples = 0;
    for handle in handles {
        let (session_id, processed_samples) = handle.await?;
        total_output_samples += processed_samples;
        println!("✓ Session {} processed {} output samples", session_id, processed_samples);
    }

    let total_duration = start_time.elapsed();

    // 5. 性能分析
    println!("📊 Performance Analysis:");
    println!("  • Total processing time: {:?}", total_duration);
    println!("  • Total output samples: {}", total_output_samples);
    println!("  • Average throughput: {:.0} samples/sec",
             total_output_samples as f64 / total_duration.as_secs_f64());

    // 6. 健康检查
    println!("🏥 Health Checks:");

    // 控制器健康检查
    let controller_health = controller.health_check(None).await?;
    println!("✓ Controller: {} healthy sessions", controller_health.len());

    // 管道状态
    let pipeline_status = pipeline.get_status().await?;
    println!("✓ Pipeline health:");
    println!("  • Error rate: {:.3}%", pipeline_status.error_rate * 100.0);
    println!("  • Avg latency: {:.2}ms", pipeline_status.avg_latency_ms);

    // 管道统计
    let pipeline_stats = pipeline.get_stats().await?;
    println!("✓ Pipeline performance:");
    println!("  • Success rate: {:.1}%",
             (pipeline_stats.successful_requests as f64 / pipeline_stats.total_requests as f64) * 100.0);
    println!("  • Total samples processed: {}", pipeline_stats.total_samples_processed);

    // 7. 清理资源
    println!("🧹 Cleanup Resources...");

    // 清理会话
    for session_id in &session_ids {
        let _ = controller.delete_session(session_id).await;
    }

    // 关闭组件
    pipeline.shutdown().await?;
    controller.shutdown().await?;

    println!("✓ Complete architecture test completed successfully!");

    Ok(())
}

/// 创建测试音频数据
fn create_test_audio(sample_count: usize) -> Vec<f32> {
    let mut audio = Vec::with_capacity(sample_count);

    // 生成包含多个频率分量的测试音频
    for i in 0..sample_count {
        let t = i as f64 / 16000.0; // 假设16kHz采样率

        // 基频 + 谐波 + 包络
        let fundamental = (t * 2.0 * std::f64::consts::PI * 440.0).sin(); // A4
        let harmonic2 = (t * 2.0 * std::f64::consts::PI * 880.0).sin() * 0.5; // A5
        let harmonic3 = (t * 2.0 * std::f64::consts::PI * 1320.0).sin() * 0.25; // E6

        // 动态包络
        let envelope = if (i / 1600) % 4 == 0 {
            1.0
        } else if (i / 1600) % 4 == 1 {
            0.8
        } else if (i / 1600) % 4 == 2 {
            0.3
        } else {
            0.1
        };

        let sample = (fundamental + harmonic2 + harmonic3) * envelope * 0.3;
        audio.push(sample as f32);
    }

    // 添加少量随机噪声
    use rand::Rng;
    let mut rng = rand::thread_rng();
    for sample in audio.iter_mut() {
        *sample += rng.gen_range(-0.01..0.01);
    }

    audio
}

/// 模拟实时音频流
async fn simulate_realtime_stream(
    session_id: &str,
    controller: &StreamController,
    duration_seconds: u64,
) -> Result<(), Box<dyn std::error::Error>> {
    let session = controller.get_session(&session_id.to_string()).await?;

    let chunk_size = 1600; // 100ms @ 16kHz
    let chunk_interval = Duration::from_millis(100);
    let total_chunks = (duration_seconds * 1000) / 100;

    println!("🎵 Starting realtime stream for {} seconds...", duration_seconds);

    for i in 0..total_chunks {
        // 生成音频块
        let audio_chunk = create_test_audio(chunk_size);

        // 写入会话
        let written = session.write_audio(&audio_chunk).await?;

        // 读取输出（如果可用）
        if let Ok(output) = session.read_audio(written * 2).await {
            if !output.is_empty() {
                // 模拟处理输出（这里只是打印长度）
                if i % 10 == 0 {
                    println!("  Chunk {}: {} -> {} samples", i, written, output.len());
                }
            }
        }

        // 实时间隔
        tokio::time::sleep(chunk_interval).await;
    }

    println!("✓ Realtime stream completed");
    Ok(())
}