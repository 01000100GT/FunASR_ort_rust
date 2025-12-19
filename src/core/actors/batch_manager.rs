//! 批量处理Actor管理器
//!
//! 管理多个重采样器Actor，处理批量重采样任务

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::{mpsc, Semaphore};
use tracing::{debug, info, warn, error};
use crate::core::actors::messages::*;
use crate::core::actors::resampler_actor::{ActorHandle};
use crate::services::{ResamplingStrategy, ResamplingConfig};
use crate::infrastructure::error::{Result, FunASRError};
use crate::services::resampler::Resampler;

/// 批量Actor管理器
pub struct BatchActorManager {
    /// 管理器ID
    manager_id: usize,
    /// Actor句柄映射
    actors: HashMap<usize, ActorHandle>,
    /// 下一个Actor ID
    next_actor_id: usize,
    /// 负载均衡策略
    load_balancer: LoadBalancer,
    /// 管理统计
    stats: ManagerStats,
}

/// 负载均衡策略
#[derive(Debug, Clone)]
pub struct LoadBalancer {
    /// 策略类型
    strategy: LoadBalancingStrategy,
    /// 每个Actor的任务计数
    task_counts: HashMap<usize, u64>,
}

/// 负载均衡策略类型
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadBalancingStrategy {
    /// 轮询
    RoundRobin,
    /// 最少任务数
    LeastTasks,
    /// 加权轮询
    WeightedRoundRobin,
}

/// 管理器统计信息
#[derive(Debug, Clone, Default)]
pub struct ManagerStats {
    /// 处理的总批量任务数
    pub total_batch_tasks: u64,
    /// 成功的批量任务数
    pub successful_batch_tasks: u64,
    /// 失败的批量任务数
    pub failed_batch_tasks: u64,
    /// 处理的总音频数
    pub total_audio_processed: u64,
    /// 总处理时间（毫秒）
    pub total_processing_time_ms: f64,
    /// 当前活跃Actor数
    pub active_actors: usize,
}

impl BatchActorManager {
    /// 创建新的批量Actor管理器
    pub fn new(
        manager_id: usize,
        initial_actor_count: usize,
        strategy: ResamplingConfig,
        load_balancing: LoadBalancingStrategy,
    ) -> Result<Self> {
        let mut manager = Self {
            manager_id,
            actors: HashMap::new(),
            next_actor_id: 0,
            load_balancer: LoadBalancer {
                strategy: load_balancing,
                task_counts: HashMap::new(),
            },
            stats: ManagerStats::default(),
        };

        // 创建初始Actor
        for _ in 0..initial_actor_count {
            manager.add_actor(strategy.clone())?;
        }

        info!("BatchActorManager {} created with {} actors",
            manager_id, initial_actor_count);

        Ok(manager)
    }

    /// 添加新的Actor
    pub fn add_actor(&mut self, config: ResamplingConfig) -> Result<usize> {
        let actor_id = self.next_actor_id;
        self.next_actor_id += 1;

        let (tx, rx) = mpsc::unbounded_channel();
        let actor_handle = ActorHandle::new(actor_id, tx);

        // 启动Actor
        let resampler_actor = crate::core::actors::resampler_actor::ResamplerActor::new(
            actor_id,
            config,
            rx,
        )?;

        // 在后台运行Actor
        tokio::spawn(async move {
            resampler_actor.run().await;
        });

        self.actors.insert(actor_id, actor_handle);
        self.load_balancer.task_counts.insert(actor_id, 0);
        self.stats.active_actors += 1;

        info!("Added actor {} to manager {}", actor_id, self.manager_id);
        Ok(actor_id)
    }

    /// 移除Actor
    pub async fn remove_actor(&mut self, actor_id: usize) -> Result<()> {
        if let Some(actor) = self.actors.remove(&actor_id) {
            actor.shutdown().await?;
            self.load_balancer.task_counts.remove(&actor_id);
            self.stats.active_actors -= 1;

            info!("Removed actor {} from manager {}", actor_id, self.manager_id);
            Ok(())
        } else {
            Err(FunASRError::ServiceError(
                format!("Actor {} not found in manager {}", actor_id, self.manager_id)
            ))
        }
    }

    /// 处理批量重采样任务
    pub async fn process_batch(&mut self, task: BatchResamplingTask) -> Result<()> {
        let start_time = Instant::now();
        debug!("BatchActorManager {} processing batch task {} with {} audio segments",
            self.manager_id, task.task_id, task.batch_size());

        // 验证任务
        if let Err(e) = task.validate() {
            let result = BatchResamplingResult {
                task_id: task.task_id,
                status: TaskStatus::Failed,
                audio_results: vec![],
                errors: vec![Some(format!("Invalid task: {}", e))],
                processing_time_ms: 0.0,
                successful_count: 0,
            };
            let _ = task.response_sender.send(result);
            return Err(e);
        }

        let batch_size = task.batch_size();
        let mut audio_results = Vec::with_capacity(batch_size);
        let mut errors = Vec::with_capacity(batch_size);
        let mut successful_count = 0;

        // 串行处理批量任务（简化版本）
        for (index, audio_data) in task.audio_batch.iter().enumerate() {
            let input_rate = task.input_rates[index];
            let output_rate = task.output_rates[index];
            let strategy = task.strategy;

            // 选择Actor
            let selected_actor_id = self.load_balancer.select_actor(&self.actors);
            if let Some(actor) = self.actors.get(&selected_actor_id) {
                // 增加任务计数
                if let Some(count) = self.load_balancer.task_counts.get_mut(&selected_actor_id) {
                    *count += 1;
                }

                // 使用现有的重采样器进行简单处理
                // 这里简化了Actor架构，直接使用同步处理
                match crate::services::resampler::select_chunk_size(strategy, 75, input_rate, output_rate) {
                    chunk_size => {
                        // 创建配置
                        let config = ResamplingConfig {
                            strategy,
                            chunk_size: Some(chunk_size),
                            ..Default::default()
                        };

                        // 创建重采样器
                        if let Ok(mut resampler) = crate::services::resampler::RubatoResampler::new(config) {
                            match resampler.resample(&audio_data, input_rate, output_rate) {
                                Ok(output) => {
                                    audio_results.push(Some(Arc::new(output)));
                                    errors.push(None);
                                    successful_count += 1;
                                }
                                Err(e) => {
                                    audio_results.push(None);
                                    errors.push(Some(e.to_string()));
                                }
                            }
                        } else {
                            audio_results.push(None);
                            errors.push(Some("Failed to create resampler".to_string()));
                        }
                    }
                }
            } else {
                // 没有可用的Actor
                audio_results.push(None);
                errors.push(Some("No available actor".to_string()));
            }
        }

        // 确保结果数量正确
        while audio_results.len() < batch_size {
            audio_results.push(None);
        }
        while errors.len() < batch_size {
            errors.push(Some("Missing result".to_string()));
        }

        let processing_time = start_time.elapsed().as_millis() as f64;
        let status = if successful_count == batch_size {
            TaskStatus::Success
        } else if successful_count > 0 {
            TaskStatus::PartialSuccess
        } else {
            TaskStatus::Failed
        };

        // 更新统计
        self.stats.total_batch_tasks += 1;
        self.stats.total_audio_processed += batch_size as u64;
        self.stats.total_processing_time_ms += processing_time;

        if status.is_success() {
            self.stats.successful_batch_tasks += 1;
        } else {
            self.stats.failed_batch_tasks += 1;
        }

        info!("BatchActorManager {} completed task {} in {:.2}ms, {}/{} successful",
            self.manager_id, task.task_id, processing_time, successful_count, batch_size);

        // 发送结果
        let result = BatchResamplingResult {
            task_id: task.task_id,
            status,
            audio_results,
            errors,
            processing_time_ms: processing_time,
            successful_count,
        };

        if let Err(_) = task.response_sender.send(result) {
            warn!("Failed to send batch result - receiver dropped");
        }

        Ok(())
    }

    /// 获取管理器统计信息
    pub fn get_stats(&self) -> &ManagerStats {
        &self.stats
    }

    /// 获取Actor列表
    pub fn get_actor_ids(&self) -> Vec<usize> {
        self.actors.keys().copied().collect()
    }

    /// 获取负载均衡统计
    pub fn get_load_balancer_stats(&self) -> &HashMap<usize, u64> {
        &self.load_balancer.task_counts
    }

    /// 更新负载均衡策略
    pub fn update_load_balancing_strategy(&mut self, strategy: LoadBalancingStrategy) {
        self.load_balancer.strategy = strategy;
        info!("Updated load balancing strategy to {:?}", strategy);
    }
}

impl LoadBalancer {
    /// 选择最优的Actor
    fn select_actor(&mut self, actors: &HashMap<usize, ActorHandle>) -> usize {
        match self.strategy {
            LoadBalancingStrategy::RoundRobin => {
                // 简单轮询：选择第一个可用的Actor
                if let Some(&actor_id) = actors.keys().next() {
                    actor_id
                } else {
                    0 // 回退到0
                }
            }
            LoadBalancingStrategy::LeastTasks => {
                // 选择任务数最少的Actor
                actors.keys()
                    .min_by_key(|&&id| self.task_counts.get(&id).unwrap_or(&0))
                    .copied()
                    .unwrap_or(0)
            }
            LoadBalancingStrategy::WeightedRoundRobin => {
                // 基于任务数的加权选择（任务少的权重高）
                let weights: Vec<(usize, f64)> = actors.iter()
                    .map(|(&id, _)| {
                        let task_count = *self.task_counts.get(&id).unwrap_or(&0) as f64;
                        let weight = 1.0 / (1.0 + task_count);
                        (id, weight)
                    })
                    .collect();

                // 简化的加权随机选择
                let total_weight: f64 = weights.iter().map(|(_, w)| *w).sum();
                let mut random = rand::random::<f64>() * total_weight;

                for (id, weight) in &weights {
                    random -= weight;
                    if random <= 0.0 {
                        return *id;
                    }
                }

                weights.last().map(|(id, _)| *id).unwrap_or(0)
            }
        }
    }
}

// 需要添加rand依赖到Cargo.toml
// [dependencies]
// rand = "0.8"

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_load_balancer_least_tasks() {
        let mut load_balancer = LoadBalancer {
            strategy: LoadBalancingStrategy::LeastTasks,
            task_counts: HashMap::new(),
        };

        load_balancer.task_counts.insert(1, 5);
        load_balancer.task_counts.insert(2, 2);
        load_balancer.task_counts.insert(3, 8);

        let mut actors = HashMap::new();
        actors.insert(1, ActorHandle::new(1, tokio::sync::mpsc::unbounded_channel().0));
        actors.insert(2, ActorHandle::new(2, tokio::sync::mpsc::unbounded_channel().0));
        actors.insert(3, ActorHandle::new(3, tokio::sync::mpsc::unbounded_channel().0));

        // 应该选择任务数最少的Actor 2
        let selected = load_balancer.select_actor(&actors);
        assert_eq!(selected, 2);
    }

    #[test]
    fn test_manager_stats() {
        let mut stats = ManagerStats::default();

        stats.total_batch_tasks = 10;
        stats.successful_batch_tasks = 8;
        stats.failed_batch_tasks = 2;
        stats.total_audio_processed = 100;

        assert_eq!(stats.active_actors, 0);
    }
}