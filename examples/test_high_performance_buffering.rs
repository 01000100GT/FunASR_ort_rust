//! 高性能缓冲区组件测试示例
//!
//! 验证无锁循环缓冲区、内存池和零拷贝缓冲区的性能和功能

use std::sync::Arc;
use std::time::{Duration, Instant};
use funasr_ort_rust::core::buffering::*;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 初始化日志
    tracing_subscriber::fmt::init();

    println!("🚀 Testing High-Performance Buffering Components...");

    // 1. 测试无锁循环缓冲区
    println!("\n=== Testing Lockfree Ring Buffer ===");
    test_lockfree_ring_buffer().await?;

    // 2. 测试内存池
    println!("\n=== Testing Memory Pool ===");
    test_memory_pool().await?;

    // 3. 测试零拷贝缓冲区
    println!("\n=== Testing Zero-Copy Buffer ===");
    test_zero_copy_buffer().await?;

    // 4. 性能对比测试
    println!("\n=== Performance Comparison ===");
    performance_comparison().await?;

    // 5. 并发压力测试
    println!("\n=== Concurrency Stress Test ===");
    concurrency_stress_test().await?;

    println!("\n✅ High-Performance Buffering Tests Completed Successfully!");

    Ok(())
}

/// 测试无锁循环缓冲区
async fn test_lockfree_ring_buffer() -> Result<(), Box<dyn std::error::Error>> {
    let config = LockfreeBufferConfig {
        capacity: 16384,
        enable_stats: true,
        batch_size: 1024,
        ..Default::default()
    };

    let buffer = LockfreeRingBuffer::new(config)?;
    println!("✓ Created lockfree ring buffer with capacity: {}", buffer.capacity());

    // 基本读写测试
    let test_data: Vec<f32> = (0..1000).map(|i| i as f32 * 0.1).collect();
    let written = buffer.write(&test_data).await?;
    println!("✓ Written {} samples", written);

    let read_data = buffer.read(500).await?;
    println!("✓ Read {} samples", read_data.len());
    assert_eq!(read_data, &test_data[..500]);

    // 零拷贝操作测试
    let mut write_region = buffer.write_region(200).await?;
    unsafe {
        for (i, sample) in write_region.as_mut_slice().iter_mut().enumerate() {
            *sample = (i + 100) as f32 * 0.1;
        }
    }
    buffer.commit_write(200)?;
    println!("✓ Zero-copy write of 200 samples");

    let read_region = buffer.read_region(100).await?;
    let zero_copy_data = unsafe { read_region.as_slice().to_vec() };
    buffer.commit_read(100)?;
    println!("✓ Zero-copy read of 100 samples");

    // 统计信息
    let stats = buffer.get_stats().await;
    println!("✓ Buffer stats:");
    println!("  • Total writes: {}", stats.total_writes);
    println!("  • Total reads: {}", stats.total_reads);
    println!("  • Occupancy rate: {:.2}%", stats.occupancy_rate * 100.0);
    println!("  • Avg write latency: {}ns", stats.avg_write_latency_ns);

    Ok(())
}

/// 测试内存池
async fn test_memory_pool() -> Result<(), Box<dyn std::error::Error>> {
    let config = MemoryPoolConfig {
        enable_prealloc: true,
        prealloc_count: 10,
        enable_stats: true,
        ..Default::default()
    };

    let pool = MemoryPool::new(config)?;
    println!("✓ Created memory pool with preallocation");

    // 分配不同大小的块
    let mut blocks = Vec::new();
    let sizes = vec![64, 256, 1024, 4096];

    for size in sizes {
        let block = pool.allocate(size)?;
        {
            let block_guard = block.lock().unwrap();
            println!("✓ Allocated block: {} samples (requested: {})", block_guard.size(), size);
        }
        blocks.push(block);
    }

    // 测试块复用
    pool.deallocate(blocks.pop().unwrap())?;
    let reused_block = pool.allocate(4000)?;
    let reused_guard = reused_block.lock().unwrap();
    println!("✓ Reused block: {} samples", reused_guard.size());

    // 统计信息
    let stats = pool.get_stats();
    println!("✓ Memory pool stats:");
    println!("  • Total allocations: {}", stats.total_allocations);
    println!("  • Total deallocations: {}", stats.total_deallocations);
    println!("  • Active blocks: {}", stats.active_blocks);
    println!("  • Idle blocks: {}", stats.idle_blocks);
    println!("  • Hit rate: {:.2}%", stats.hit_rate * 100.0);

    // 清理剩余块
    for block in blocks {
        pool.deallocate(block)?;
    }

    Ok(())
}

/// 测试零拷贝缓冲区
async fn test_zero_copy_buffer() -> Result<(), Box<dyn std::error::Error>> {
    let shared_buffer = Arc::new(SharedAudioBuffer::new(8192)?);
    println!("✓ Created shared audio buffer");

    // 创建多视图
    let multi_buffer = MultiViewAudioBuffer::new(8192)?;

    let producer_config = BufferViewConfig {
        name: "producer".to_string(),
        read_mode: ReadMode::Latest,
        write_mode: WriteMode::Append,
        enable_cache: true,
        cache_size: 1024,
    };

    let consumer_config = BufferViewConfig {
        name: "consumer".to_string(),
        read_mode: ReadMode::Sequential,
        write_mode: WriteMode::Append,
        enable_cache: true,
        cache_size: 1024,
    };

    multi_buffer.add_view(producer_config)?;
    multi_buffer.add_view(consumer_config)?;
    println!("✓ Created multi-view buffer with producer and consumer");

    // 写入测试数据
    let test_data: Vec<f32> = (0..2000).map(|i| (i % 100) as f32).collect();
    let written = shared_buffer.write(&test_data)?;
    println!("✓ Written {} samples to shared buffer", written);

    // 通过视图读取
    let producer_view = multi_buffer.get_view("producer").unwrap();
    let latest_data = producer_view.read_zero_copy(100)?;
    println!("✓ Producer read latest {} samples", latest_data.len());

    let consumer_view = multi_buffer.get_view("consumer").unwrap();
    let sequential_data = consumer_view.read_zero_copy(50)?;
    println!("✓ Consumer read sequential {} samples", sequential_data.len());

    // 同步所有视图
    multi_buffer.sync_all_views()?;
    println!("✓ Synced all view caches");

    // 统计信息
    let stats = shared_buffer.get_stats();
    println!("✓ Shared buffer stats:");
    println!("  • Total writes: {}", stats.total_writes);
    println!("  • Total reads: {}", stats.total_reads);
    println!("  • Peak length: {}", stats.peak_len);

    Ok(())
}

/// 性能对比测试
async fn performance_comparison() -> Result<(), Box<dyn std::error::Error>> {
    println!("📊 Performance Comparison between Buffer Types");

    const DATA_SIZE: usize = 100_000;
    const ITERATIONS: usize = 100;

    let test_data: Vec<f32> = (0..DATA_SIZE).map(|i| i as f32).collect();

    // 1. 无锁循环缓冲区性能
    let lockfree_config = LockfreeBufferConfig {
        capacity: DATA_SIZE * 2,
        enable_stats: false, // 禁用统计以获得最佳性能
        ..Default::default()
    };
    let lockfree_buffer = LockfreeRingBuffer::new(lockfree_config)?;

    let start = Instant::now();
    for _ in 0..ITERATIONS {
        lockfree_buffer.write(&test_data).await?;
        let _ = lockfree_buffer.read(DATA_SIZE).await?;
    }
    let lockfree_time = start.elapsed();

    // 2. 内存池性能
    let memory_pool = MemoryPool::new(MemoryPoolConfig::default())?;

    let start = Instant::now();
    for _ in 0..ITERATIONS {
        let block = memory_pool.allocate(DATA_SIZE)?;
        {
            let mut block_guard = block.lock().unwrap();
            let slice = unsafe { block_guard.as_mut_slice() };
            slice.copy_from_slice(&test_data);
        }
        memory_pool.deallocate(block)?;
    }
    let pool_time = start.elapsed();

    // 3. 零拷贝缓冲区性能
    let multi_buffer = MultiViewAudioBuffer::new(DATA_SIZE * 2)?;
    let producer_config = BufferViewConfig {
        name: "perf_test".to_string(),
        read_mode: ReadMode::Latest,
        write_mode: WriteMode::Append,
        enable_cache: false,
        cache_size: 0,
    };
    multi_buffer.add_view(producer_config)?;
    let view = multi_buffer.get_view("perf_test").unwrap();

    let start = Instant::now();
    for _ in 0..ITERATIONS {
        multi_buffer.shared_buffer().write(&test_data)?;
        let _ = view.read_zero_copy(DATA_SIZE)?;
    }
    let zero_copy_time = start.elapsed();

    // 性能结果
    println!("\n🏁 Performance Results:");
    println!("  Lockfree Ring Buffer: {:?} ({:.0} ops/sec)",
             lockfree_time, ITERATIONS as f64 / lockfree_time.as_secs_f64());
    println!("  Memory Pool: {:?} ({:.0} ops/sec)",
             pool_time, ITERATIONS as f64 / pool_time.as_secs_f64());
    println!("  Zero-Copy Buffer: {:?} ({:.0} ops/sec)",
             zero_copy_time, ITERATIONS as f64 / zero_copy_time.as_secs_f64());

    // 吞吐量比较
    let total_samples = (DATA_SIZE * ITERATIONS) as f64;
    println!("\n📈 Throughput:");
    println!("  Lockfree: {:.0} samples/sec", total_samples / lockfree_time.as_secs_f64());
    println!("  Memory Pool: {:.0} samples/sec", total_samples / pool_time.as_secs_f64());
    println!("  Zero-Copy: {:.0} samples/sec", total_samples / zero_copy_time.as_secs_f64());

    Ok(())
}

/// 并发压力测试
async fn concurrency_stress_test() -> Result<(), Box<dyn std::error::Error>> {
    println!("🔥 Concurrency Stress Test");

    let buffer = Arc::new(LockfreeRingBuffer::new(LockfreeBufferConfig {
        capacity: 32768,
        enable_stats: true,
        ..Default::default()
    })?);

    let pool = global_memory_pool();
    let shared_buffer = Arc::new(SharedAudioBuffer::new(32768)?);

    let num_writers = 4;
    let num_readers = 2;
    let operations_per_task = 100;

    println!("  • Writers: {}, Readers: {}, Operations per task: {}",
             num_writers, num_readers, operations_per_task);

    let start_time = Instant::now();
    let mut writer_handles = Vec::new();
    let mut reader_handles = Vec::new();
    let mut pool_handles = Vec::new();
    let mut shared_handles = Vec::new();

    // 启动写入任务
    for i in 0..num_writers {
        let buffer = buffer.clone();
        let handle = tokio::spawn(async move {
            for j in 0..operations_per_task {
                let data: Vec<f32> = ((i * 1000 + j * 100)..(i * 1000 + j * 100 + 100))
                    .map(|k| k as f32).collect();

                if let Err(e) = buffer.write(&data).await {
                    eprintln!("Writer {} error: {}", i, e);
                }

                // 模拟处理延迟
                tokio::time::sleep(Duration::from_micros(100)).await;
            }
        });
        writer_handles.push(handle);
    }

    // 启动读取任务
    for i in 0..num_readers {
        let buffer = buffer.clone();
        let handle = tokio::spawn(async move {
            let mut total_read = 0;
            for _ in 0..operations_per_task {
                if let Ok(data) = buffer.read(200).await {
                    total_read += data.len();
                }
                tokio::time::sleep(Duration::from_micros(50)).await;
            }
            total_read
        });
        reader_handles.push(handle);
    }

    // 内存池并发测试
    for i in 0..num_writers {
        let pool = pool.clone();
        let handle = tokio::spawn(async move {
            for _ in 0..operations_per_task {
                let block = pool.allocate(512).unwrap();
                // 模拟使用
                tokio::time::sleep(Duration::from_micros(200)).await;
                pool.deallocate(block).unwrap();
            }
        });
        pool_handles.push(handle);
    }

    // 零拷贝缓冲区并发测试
    for i in 0..num_writers {
        let shared_buffer = shared_buffer.clone();
        let handle = tokio::spawn(async move {
            for j in 0..operations_per_task {
                let data: Vec<f32> = ((i * 500 + j * 50)..(i * 500 + j * 50 + 50))
                    .map(|k| k as f32).collect();
                shared_buffer.write(&data).unwrap();
                tokio::time::sleep(Duration::from_micros(150)).await;
            }
        });
        shared_handles.push(handle);
    }

    // 等待所有任务完成
    futures::future::join_all(writer_handles).await;
    let results = futures::future::join_all(reader_handles).await;
    futures::future::join_all(pool_handles).await;
    futures::future::join_all(shared_handles).await;

    let total_time = start_time.elapsed();

    // 统计结果
    let read_results: Vec<usize> = results.iter()
        .take(num_readers)
        .filter_map(|r| r.as_ref().ok())
        .cloned()
        .collect();

    println!("\n📊 Stress Test Results:");
    println!("  • Total time: {:?}", total_time);
    println!("  • Completed tasks: {}/{}", results.iter().filter(|r| r.is_ok()).count(), results.len());

    if !read_results.is_empty() {
        let total_read: usize = read_results.iter().sum();
        println!("  • Total samples read: {}", total_read);
        println!("  • Average per reader: {:.0}", total_read as f64 / read_results.len() as f64);
    }

    // 获取最终统计信息
    let buffer_stats = buffer.get_stats().await;
    println!("\n📈 Final Statistics:");
    println!("  • Buffer occupancy: {:.2}%", buffer_stats.occupancy_rate * 100.0);
    println!("  • Overflows: {}", buffer_stats.overflow_count);
    println!("  • Underflows: {}", buffer_stats.underflow_count);

    let pool_stats = pool.get_stats();
    println!("  • Pool hit rate: {:.2}%", pool_stats.hit_rate * 100.0);
    println!("  • Active blocks: {}", pool_stats.active_blocks);

    let shared_stats = shared_buffer.get_stats();
    println!("  • Shared buffer writes: {}", shared_stats.total_writes);

    Ok(())
}

/// 创建测试音频数据
fn create_test_audio_data(sample_count: usize) -> Vec<f32> {
    (0..sample_count)
        .map(|i| {
            // 生成包含多个频率分量的复杂音频信号
            let t = i as f64 / 16000.0;
            let fundamental = (t * 2.0 * std::f64::consts::PI * 440.0).sin();
            let harmonic = (t * 2.0 * std::f64::consts::PI * 880.0).sin() * 0.5;
            let envelope = (t * 0.5).sin() * 0.5 + 0.5;
            ((fundamental + harmonic) * envelope) as f32
        })
        .collect()
}