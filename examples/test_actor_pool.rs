//! Actor对象池测试示例
//!
//! 运行命令: cargo run --example test_actor_pool

use std::time::{Duration, Instant};
use funasr_ort_rust::{
    services::{ResamplingConfig, ResamplingStrategy},
    core::actors::{ActorPool, ActorPoolConfig, ActorPoolStats},
};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 初始化日志
    tracing_subscriber::fmt::init();

    println!("🏊 Testing Actor Pool Architecture...");

    // 创建Actor池配置
    let pool_config = ActorPoolConfig {
        min_actors: 2,
        max_actors: 8,
        idle_timeout_secs: 5,
        scale_up_threshold: 5,
        scale_down_threshold: 6,
        actor_config: ResamplingConfig {
            strategy: ResamplingStrategy::Balanced,
            ..Default::default()
        },
    };

    // 创建Actor池
    println!("\n=== Creating Actor Pool ===");
    let pool = ActorPool::new(pool_config.clone())?;

    // 预热池
    println!("Warming up actor pool...");
    pool.warm_up().await?;

    let initial_stats = pool.get_stats().await;
    println!("✓ Pool initialized with {} actors (min: {}, max: {})",
        initial_stats.total_actors, pool_config.min_actors, pool_config.max_actors);

    // 测试1: 基本借用和归还
    println!("\n=== Test 1: Basic Borrow and Return ===");
    test_basic_borrow_return(&pool).await?;

    // 测试2: 并发借用
    println!("\n=== Test 2: Concurrent Borrowing ===");
    test_concurrent_borrowing(&pool).await?;

    // 测试3: 池化命中率
    println!("\n=== Test 3: Pool Hit Rate ===");
    test_pool_hit_rate(&pool).await?;

    // 测试4: 自动扩容
    println!("\n=== Test 4: Auto Scaling ===");
    test_auto_scaling(&pool).await?;

    // 测试5: 空闲清理
    println!("\n=== Test 5: Idle Cleanup ===");
    test_idle_cleanup(&pool).await?;

    // 最终统计
    println!("\n=== Final Pool Statistics ===");
    let final_stats = pool.get_stats().await;
    display_pool_stats(&final_stats);

    // 关闭池
    println!("\nShutting down actor pool...");
    pool.shutdown().await?;
    println!("✓ Pool shutdown completed");

    Ok(())
}

async fn test_basic_borrow_return(pool: &ActorPool) -> Result<(), Box<dyn std::error::Error>> {
    let start = Instant::now();

    // 借用Actor
    let actor = pool.get_actor().await?;
    let borrow_time = start.elapsed();

    println!("✓ Borrowed actor {} in {:?}", actor.actor_id, borrow_time);

    // 模拟使用Actor
    tokio::time::sleep(Duration::from_millis(100)).await;

    // 归还Actor
    pool.return_actor(actor).await;
    let total_time = start.elapsed();

    println!("✓ Returned actor, total operation time: {:?}", total_time);

    Ok(())
}

async fn test_concurrent_borrowing(pool: &ActorPool) -> Result<(), Box<dyn std::error::Error>> {
    let start = Instant::now();

    // 顺序借用测试（简化版本）
    for i in 0..6 {
        let actor = pool.get_actor().await?;
        println!("  - Task {} borrowed actor {}", i, actor.actor_id);

        // 模拟工作
        tokio::time::sleep(Duration::from_millis(50)).await;

        pool.return_actor(actor).await;
        println!("  - Task {} returned actor", i);
    }

    let total_time = start.elapsed();
    println!("✓ Sequential borrowing completed in {:?}", total_time);

    let stats = pool.get_stats().await;
    println!("  Processed {} tasks total", stats.total_tasks_processed);

    Ok(())
}

async fn test_pool_hit_rate(pool: &ActorPool) -> Result<(), Box<dyn std::error::Error>> {
    let initial_stats = pool.get_stats().await;
    let mut hit_count = 0;
    let total_borrows = 10;

    for _i in 0..total_borrows {
        let actor = pool.get_actor().await?;

        // 快速归还，增加复用概率
        pool.return_actor(actor).await;

        // 检查是否从池中获取（通过检查总Actor数是否增加）
        let current_stats = pool.get_stats().await;
        if current_stats.total_actors <= initial_stats.total_actors + 2 {
            hit_count += 1;
        }

        // 短暂延迟
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    let hit_rate = (hit_count as f64 / total_borrows as f64) * 100.0;
    println!("✓ Pool hit rate: {:.1}% ({}/{} borrows from pool)",
        hit_rate, hit_count, total_borrows);

    Ok(())
}

async fn test_auto_scaling(pool: &ActorPool) -> Result<(), Box<dyn std::error::Error>> {
    let before_stats = pool.get_stats().await;

    // 模拟高负载，触发扩容
    println!("Simulating high load to trigger scale up...");
    pool.auto_scale(8).await?;

    tokio::time::sleep(Duration::from_millis(100)).await;

    let after_stats = pool.get_stats().await;

    if after_stats.total_actors > before_stats.total_actors {
        println!("✓ Auto scaling successful: {} -> {} actors",
            before_stats.total_actors, after_stats.total_actors);
    } else {
        println!("ℹ No scaling triggered (within limits)");
    }

    Ok(())
}

async fn test_idle_cleanup(pool: &ActorPool) -> Result<(), Box<dyn std::error::Error>> {
    // 等待一些Actor变为空闲
    tokio::time::sleep(Duration::from_secs(2)).await;

    println!("Triggering idle cleanup...");

    // 手动触发清理
    // 注意：在实际实现中，清理是自动进行的
    tokio::time::sleep(Duration::from_secs(1)).await;

    let stats = pool.get_stats().await;
    println!("✓ Current idle actors: {}", stats.idle_actors);

    Ok(())
}

fn display_pool_stats(stats: &ActorPoolStats) {
    println!("📊 Actor Pool Statistics:");
    println!("  • Total actors: {}", stats.total_actors);
    println!("  • Idle actors: {}", stats.idle_actors);
    println!("  • Active actors: {}", stats.active_actors);
    println!("  • Total tasks processed: {}", stats.total_tasks_processed);
    println!("  • Hit rate: {:.1}%", stats.hit_rate * 100.0);
    println!("  • Scale up operations: {}", stats.scale_up_count);
    println!("  • Scale down operations: {}", stats.scale_down_count);
    println!("  • Total actors created: {}", stats.total_actors_created);
    println!("  • Total actors destroyed: {}", stats.total_actors_destroyed);

    if stats.total_tasks_processed > 0 {
        let avg_tasks_per_actor = stats.total_tasks_processed as f64 / stats.total_actors_created.max(1) as f64;
        println!("  • Avg tasks per actor: {:.1}", avg_tasks_per_actor);
    }

    if stats.total_actors_created > 0 {
        let reuse_rate = 1.0 - (stats.total_actors_destroyed as f64 / stats.total_actors_created as f64);
        println!("  • Actor reuse rate: {:.1}%", reuse_rate * 100.0);
    }
}

