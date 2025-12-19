//! Actor对象池
//!
//! 实现高效的Actor对象池管理，复用Actor实例以减少创建/销毁开销

use std::collections::VecDeque;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::{Mutex, Semaphore};
use tracing::{debug, info, warn, error};

use crate::core::actors::resampler_actor::{ActorHandle, ResamplerActor};
use crate::core::actors::messages::*;
use crate::services::{ResamplingConfig, ResamplingStrategy};
use crate::infrastructure::error::{Result, FunASRError};

/// Actor对象池配置
#[derive(Debug, Clone)]
pub struct ActorPoolConfig {
    /// 最小Actor数量
    pub min_actors: usize,
    /// 最大Actor数量
    pub max_actors: usize,
    /// 空闲超时时间（秒）
    pub idle_timeout_secs: u64,
    /// 扩容阈值（队列中任务数超过此值时扩容）
    pub scale_up_threshold: usize,
    /// 缩容阈值（空闲Actor数超过此值时缩容）
    pub scale_down_threshold: usize,
    /// Actor配置
    pub actor_config: ResamplingConfig,
}

impl Default for ActorPoolConfig {
    fn default() -> Self {
        Self {
            min_actors: 2,
            max_actors: 16,
            idle_timeout_secs: 30,
            scale_up_threshold: 10,
            scale_down_threshold: 8,
            actor_config: ResamplingConfig::default(),
        }
    }
}

/// 池化的Actor实例
#[derive(Debug)]
struct PooledActor {
    /// Actor句柄
    handle: ActorHandle,
    /// 最后使用时间
    last_used: Instant,
    /// 是否空闲
    is_idle: bool,
    /// 处理的任务计数
    task_count: u64,
}

impl PooledActor {
    fn new(handle: ActorHandle) -> Self {
        Self {
            handle,
            last_used: Instant::now(),
            is_idle: true,
            task_count: 0,
        }
    }

    fn mark_used(&mut self) {
        self.last_used = Instant::now();
        self.is_idle = false;
        self.task_count += 1;
    }

    fn mark_idle(&mut self) {
        self.last_used = Instant::now();
        self.is_idle = true;
    }

    fn is_expired(&self, timeout: Duration) -> bool {
        self.is_idle && self.last_used.elapsed() > timeout
    }
}

/// Actor对象池统计信息
#[derive(Debug, Clone, Default)]
pub struct ActorPoolStats {
    /// 总Actor数量
    pub total_actors: usize,
    /// 空闲Actor数量
    pub idle_actors: usize,
    /// 活跃Actor数量
    pub active_actors: usize,
    /// 总处理任务数
    pub total_tasks_processed: u64,
    /// 池化命中率（从池中获取Actor的比例）
    pub hit_rate: f64,
    /// 扩容次数
    pub scale_up_count: u64,
    /// 缩容次数
    pub scale_down_count: u64,
    /// 创建的Actor总数
    pub total_actors_created: u64,
    /// 销毁的Actor总数
    pub total_actors_destroyed: u64,
}

/// Actor对象池
pub struct ActorPool {
    /// 配置
    config: ActorPoolConfig,
    /// 空闲Actor队列
    idle_actors: Arc<Mutex<VecDeque<PooledActor>>>,
    /// 活跃Actor集合（使用ID存储）
    active_actors: Arc<Mutex<std::collections::HashSet<usize>>>,
    /// 统计信息
    stats: Arc<Mutex<ActorPoolStats>>,
    /// 并发控制信号量
    semaphore: Arc<Semaphore>,
    /// 下一个Actor ID
    next_actor_id: Arc<Mutex<usize>>,
}

impl ActorPool {
    /// 创建新的Actor池
    pub fn new(config: ActorPoolConfig) -> Result<Self> {
        let idle_actors = Arc::new(Mutex::new(VecDeque::new()));
        let active_actors = Arc::new(Mutex::new(std::collections::HashSet::new()));
        let stats = Arc::new(Mutex::new(ActorPoolStats::default()));
        let semaphore = Arc::new(Semaphore::new(config.max_actors));
        let next_actor_id = Arc::new(Mutex::new(0));

        let pool = Self {
            config,
            idle_actors,
            active_actors,
            stats,
            semaphore,
            next_actor_id,
        };

        // 启动后台清理任务
        pool.start_cleanup_task();

        info!("ActorPool created with config: {:?}", pool.config);

        Ok(pool)
    }

    /// 获取Actor（从池中或创建新的）
    pub async fn get_actor(&self) -> Result<ActorHandle> {
        // 获取信号量许可
        let _permit = self.semaphore.acquire().await
            .map_err(|_| FunASRError::ServiceError("Failed to acquire semaphore permit".to_string()))?;

        // 尝试从池中获取空闲Actor
        {
            let mut idle_queue = self.idle_actors.lock().await;
            if let Some(mut pooled_actor) = idle_queue.pop_front() {
                pooled_actor.mark_used();

                // 移动到活跃集合
                {
                    let mut active_set = self.active_actors.lock().await;
                    active_set.insert(pooled_actor.handle.actor_id);
                }

                // 更新统计
                {
                    let mut stats = self.stats.lock().await;
                    stats.active_actors += 1;
                    stats.idle_actors = idle_queue.len();
                    stats.total_tasks_processed += 1;
                }

                debug!("Reusing actor {} from pool", pooled_actor.handle.actor_id);
                return Ok(pooled_actor.handle);
            }
        }

        // 池中没有空闲Actor，创建新的
        self.create_new_actor().await
    }

    /// 归还Actor到池中
    pub async fn return_actor(&self, actor: ActorHandle) {
        let actor_id = actor.actor_id;

        // 从活跃集合中移除
        {
            let mut active_set = self.active_actors.lock().await;
            active_set.remove(&actor_id);
        }

        // 检查Actor是否还活着
        if !actor.is_alive() {
            warn!("Actor {} is no longer alive, not returning to pool", actor_id);
            {
                let mut stats = self.stats.lock().await;
                stats.total_actors_destroyed += 1;
                stats.total_actors -= 1;
            }
            return;
        }

        // 将Actor添加回空闲队列
        {
            let mut idle_queue = self.idle_actors.lock().await;
            idle_queue.push_back(PooledActor::new(actor));
        }

        // 更新统计
        {
            let mut stats = self.stats.lock().await;
            stats.active_actors = stats.active_actors.saturating_sub(1);
            stats.idle_actors += 1;
        }

        debug!("Returned actor {} to pool", actor_id);
    }

    /// 创建新的Actor
    async fn create_new_actor(&self) -> Result<ActorHandle> {
        let actor_id = {
            let mut next_id = self.next_actor_id.lock().await;
            let id = *next_id;
            *next_id += 1;
            id
        };

        // 创建Actor
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        let actor_handle = ActorHandle::new(actor_id, tx);

        // 启动Actor
        let actor = ResamplerActor::new(
            actor_id,
            self.config.actor_config.clone(),
            rx,
        )?;

        // 在后台运行Actor
        tokio::spawn(async move {
            actor.run().await;
        });

        // 添加到活跃集合
        {
            let mut active_set = self.active_actors.lock().await;
            active_set.insert(actor_id);
        }

        // 更新统计
        {
            let mut stats = self.stats.lock().await;
            stats.total_actors += 1;
            stats.active_actors += 1;
            stats.total_actors_created += 1;
            stats.total_tasks_processed += 1;
        }

        info!("Created new actor {} (total: {})", actor_id, {
            let stats = self.stats.lock().await;
            stats.total_actors
        });

        Ok(actor_handle)
    }

    /// 获取池统计信息
    pub async fn get_stats(&self) -> ActorPoolStats {
        let stats = self.stats.lock().await.clone();
        stats
    }

    /// 预热池（创建最小数量的Actor）
    pub async fn warm_up(&self) -> Result<()> {
        info!("Warming up ActorPool with {} actors", self.config.min_actors);

        let mut created = 0;
        while created < self.config.min_actors {
            match self.create_new_actor().await {
                Ok(actor) => {
                    self.return_actor(actor).await;
                    created += 1;
                }
                Err(e) => {
                    error!("Failed to create actor during warm up: {}", e);
                    break;
                }
            }
        }

        info!("ActorPool warm up completed, created {} actors", created);
        Ok(())
    }

    /// 清理过期的空闲Actor
    async fn cleanup_expired_actors(&self) {
        let timeout = Duration::from_secs(self.config.idle_timeout_secs);
        let mut actors_to_remove = Vec::new();

        // 查找过期的Actor
        {
            let mut idle_queue = self.idle_actors.lock().await;
            let mut i = 0;
            while i < idle_queue.len() {
                if idle_queue[i].is_expired(timeout) &&
                   idle_queue.len() > self.config.min_actors {
                    if let Some(pooled_actor) = idle_queue.remove(i) {
                        actors_to_remove.push(pooled_actor.handle);
                    }
                } else {
                    i += 1;
                }
            }
        }

        // 关闭过期的Actor
        for actor in actors_to_remove {
            if let Err(e) = actor.shutdown().await {
                warn!("Failed to shutdown expired actor {}: {}", actor.actor_id, e);
            }

            // 更新统计
            {
                let mut stats = self.stats.lock().await;
                stats.total_actors_destroyed += 1;
                stats.total_actors = stats.total_actors.saturating_sub(1);
                stats.idle_actors = stats.idle_actors.saturating_sub(1);
                stats.scale_down_count += 1;
            }

            debug!("Cleaned up expired actor {}", actor.actor_id);
        }
    }

    /// 启动后台清理任务
    fn start_cleanup_task(&self) {
        let idle_actors = self.idle_actors.clone();
        let config = self.config.clone();
        let stats = self.stats.clone();

        tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_secs(60));

            loop {
                interval.tick().await;

                // 获取当前空闲Actor数量
                let idle_count = {
                    idle_actors.lock().await.len()
                };

                // 如果空闲Actor过多，执行清理
                if idle_count > config.scale_down_threshold {
                    debug!("Starting cleanup of idle actors (current: {})", idle_count);

                    // 这里可以添加更复杂的清理逻辑
                    // 目前只是记录日志
                    {
                        let mut stats = stats.lock().await;
                        stats.idle_actors = idle_count;
                    }
                }
            }
        });
    }

    /// 动态扩容（根据负载调整Actor数量）
    pub async fn auto_scale(&self, current_load: usize) -> Result<()> {
        let stats = self.get_stats().await;

        // 扩容逻辑
        if current_load > self.config.scale_up_threshold &&
           stats.total_actors < self.config.max_actors {

            let scale_to = std::cmp::min(
                stats.total_actors + 2,
                self.config.max_actors
            );

            info!("Auto scaling up from {} to {} actors (load: {})",
                  stats.total_actors, scale_to, current_load);

            for _ in stats.total_actors..scale_to {
                match self.create_new_actor().await {
                    Ok(actor) => {
                        self.return_actor(actor).await;
                        let mut stats = self.stats.lock().await;
                        stats.scale_up_count += 1;
                    }
                    Err(e) => {
                        error!("Failed to create actor during scale up: {}", e);
                        break;
                    }
                }
            }
        }

        Ok(())
    }

    /// 关闭池并清理所有Actor
    pub async fn shutdown(&self) -> Result<()> {
        info!("Shutting down ActorPool...");

        // 获取所有Actor
        let mut all_actors = Vec::new();

        {
            let mut idle_queue = self.idle_actors.lock().await;
            while let Some(pooled_actor) = idle_queue.pop_front() {
                all_actors.push(pooled_actor.handle);
            }
        }

        {
            let active_set = self.active_actors.lock().await;
            // 注意：这里我们无法直接获取活跃Actor的句柄
            // 在实际实现中，可能需要维护一个活跃Actor的映射表
        }

        // 关闭所有Actor
        for actor in all_actors {
            if let Err(e) = actor.shutdown().await {
                warn!("Failed to shutdown actor {} during pool shutdown: {}",
                      actor.actor_id, e);
            }
        }

        info!("ActorPool shutdown completed");
        Ok(())
    }
}

/// 用于演示的便捷函数
pub async fn create_default_actor_pool() -> Result<ActorPool> {
    let config = ActorPoolConfig::default();
    let pool = ActorPool::new(config)?;
    pool.warm_up().await?;
    Ok(pool)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_actor_pool_creation() {
        let config = ActorPoolConfig::default();
        let pool = ActorPool::new(config).unwrap();

        let stats = pool.get_stats().await;
        assert_eq!(stats.total_actors, 0);
        assert_eq!(stats.active_actors, 0);
        assert_eq!(stats.idle_actors, 0);
    }

    #[tokio::test]
    async fn test_actor_pool_warm_up() {
        let config = ActorPoolConfig {
            min_actors: 3,
            ..Default::default()
        };
        let pool = ActorPool::new(config).unwrap();
        pool.warm_up().await.unwrap();

        let stats = pool.get_stats().await;
        assert_eq!(stats.total_actors, 3);
        assert_eq!(stats.idle_actors, 3);
        assert_eq!(stats.active_actors, 0);
    }

    #[tokio::test]
    async fn test_actor_borrow_return() {
        let config = ActorPoolConfig {
            min_actors: 1,
            ..Default::default()
        };
        let pool = ActorPool::new(config).unwrap();
        pool.warm_up().await.unwrap();

        // 借用Actor
        let actor = pool.get_actor().await.unwrap();
        let stats = pool.get_stats().await;
        assert_eq!(stats.active_actors, 1);
        assert_eq!(stats.idle_actors, 0);

        // 归还Actor
        pool.return_actor(actor).await;
        let stats = pool.get_stats().await;
        assert_eq!(stats.active_actors, 0);
        assert_eq!(stats.idle_actors, 1);
    }
}