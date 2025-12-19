//! 重采样器Actor
//!
//! 单个重采样器Actor实现，处理单个重采样任务

use crate::core::actors::messages::*;
use crate::infrastructure::error::{FunASRError, Result};
use crate::services::resampler::Resampler;
use crate::services::{ResamplingConfig, RubatoResampler};
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::mpsc;
use tracing::{debug, error, info, warn};

/// 重采样器Actor
pub struct ResamplerActor {
    /// Actor ID
    pub actor_id: usize,
    /// 接收消息的通道
    receiver: mpsc::UnboundedReceiver<ActorMessage>,
    /// 重采样器实例
    resampler: RubatoResampler,
    /// 当前配置
    config: ResamplingConfig,
    /// 处理统计
    stats: ActorStats,
}

/// Actor处理统计
#[derive(Debug, Clone, Default)]
pub struct ActorStats {
    /// 处理的总任务数
    pub total_tasks: u64,
    /// 成功任务数
    pub successful_tasks: u64,
    /// 失败任务数
    pub failed_tasks: u64,
    /// 总处理时间（毫秒）
    pub total_processing_time_ms: f64,
    /// 平均处理时间
    pub avg_processing_time_ms: f64,
}

impl ActorStats {
    /// 计算成功率
    pub fn success_rate(&self) -> f64 {
        if self.total_tasks == 0 {
            0.0
        } else {
            self.successful_tasks as f64 / self.total_tasks as f64
        }
    }

    /// 更新统计信息
    pub fn update(&mut self, processing_time_ms: f64, success: bool) {
        self.total_tasks += 1;
        self.total_processing_time_ms += processing_time_ms;

        if success {
            self.successful_tasks += 1;
        } else {
            self.failed_tasks += 1;
        }

        // 重新计算平均时间
        self.avg_processing_time_ms = self.total_processing_time_ms / self.total_tasks as f64;
    }

    /// 重置统计信息
    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

impl ResamplerActor {
    /// 创建新的重采样器Actor
    pub fn new(
        actor_id: usize,
        config: ResamplingConfig,
        receiver: mpsc::UnboundedReceiver<ActorMessage>,
    ) -> Result<Self> {
        let resampler = RubatoResampler::new(config.clone())?;

        Ok(Self {
            actor_id,
            receiver,
            resampler,
            config,
            stats: ActorStats::default(),
        })
    }

    /// 启动Actor
    pub async fn run(mut self) -> ActorStats {
        info!("ResamplerActor {} started", self.actor_id);

        while let Some(message) = self.receiver.recv().await {
            match message {
                ActorMessage::Resampling(task) => {
                    if let Err(e) = self.handle_resampling_task(task).await {
                        error!(
                            "Error handling resampling task in actor {}: {}",
                            self.actor_id, e
                        );
                    }
                }
                ActorMessage::BatchResampling(task) => {
                    warn!(
                        "BatchResampling task received by single actor {}, rejecting",
                        self.actor_id
                    );
                    let result = BatchResamplingResult {
                        task_id: task.task_id,
                        status: TaskStatus::Failed,
                        audio_results: vec![],
                        errors: vec![Some(
                            "BatchResampling task should go to BatchActorManager".to_string(),
                        )],
                        processing_time_ms: 0.0,
                        successful_count: 0,
                    };
                    let _ = task.response_sender.send(result);
                }
                ActorMessage::UpdateConfig(update) => {
                    if let Err(e) = self.handle_config_update(update).await {
                        error!(
                            "Error handling config update in actor {}: {}",
                            self.actor_id, e
                        );
                    }
                }
                ActorMessage::HealthCheck => {
                    debug!("Health check for actor {}", self.actor_id);
                }
                ActorMessage::Shutdown => {
                    info!("ResamplerActor {} shutting down", self.actor_id);
                    break;
                }
            }
        }

        info!(
            "ResamplerActor {} stopped. Stats: {:?}",
            self.actor_id, self.stats
        );
        self.stats
    }

    /// 处理单个重采样任务
    async fn handle_resampling_task(&mut self, task: ResamplingTask) -> Result<()> {
        let start_time = Instant::now();
        debug!(
            "Actor {} processing task {} ({} samples)",
            self.actor_id,
            task.task_id,
            task.audio_length()
        );

        // 执行重采样
        let result =
            match self
                .resampler
                .resample(&task.audio_data, task.input_rate, task.output_rate)
            {
                Ok(output) => {
                    let processing_time = start_time.elapsed().as_millis() as f64;
                    self.stats.update(processing_time, true);

                    info!(
                        "Actor {} successfully completed task {} in {:.2}ms",
                        self.actor_id, task.task_id, processing_time
                    );

                    ResamplingResult {
                        task_id: task.task_id,
                        status: TaskStatus::Success,
                        audio_data: Some(Arc::new(output)),
                        error: None,
                        processing_time_ms: processing_time,
                    }
                }
                Err(e) => {
                    let processing_time = start_time.elapsed().as_millis() as f64;
                    self.stats.update(processing_time, false);

                    warn!(
                        "Actor {} failed task {}: {}",
                        self.actor_id, task.task_id, e
                    );

                    ResamplingResult {
                        task_id: task.task_id,
                        status: TaskStatus::Failed,
                        audio_data: None,
                        error: Some(e.to_string()),
                        processing_time_ms: processing_time,
                    }
                }
            };

        // 发送结果
        if let Err(_) = task.response_sender.send(result) {
            warn!(
                "Failed to send result for task {} - receiver dropped",
                task.task_id
            );
        }

        Ok(())
    }

    /// 处理配置更新
    async fn handle_config_update(&mut self, update: ConfigUpdate) -> Result<()> {
        debug!("Actor {} updating config", self.actor_id);

        // 验证新配置
        if let Err(e) = update.config.validate() {
            let result = ConfigUpdateResult {
                status: TaskStatus::Failed,
                error: Some(format!("Invalid config: {}", e)),
            };
            let _ = update.response_sender.send(result);
            return Ok(());
        }

        // 创建新的重采样器实例
        match RubatoResampler::new(update.config.clone()) {
            Ok(new_resampler) => {
                self.resampler = new_resampler;
                self.config = update.config;

                let result = ConfigUpdateResult {
                    status: TaskStatus::Success,
                    error: None,
                };

                if let Err(_) = update.response_sender.send(result) {
                    warn!("Failed to send config update result - receiver dropped");
                }

                info!("Actor {} successfully updated config", self.actor_id);
            }
            Err(e) => {
                let result = ConfigUpdateResult {
                    status: TaskStatus::Failed,
                    error: Some(format!("Failed to create resampler: {}", e)),
                };

                let _ = update.response_sender.send(result);
                error!("Actor {} failed to update config: {}", self.actor_id, e);
            }
        }

        Ok(())
    }

    /// 获取当前统计信息
    pub fn get_stats(&self) -> &ActorStats {
        &self.stats
    }

    /// 获取当前配置
    pub fn get_config(&self) -> &ResamplingConfig {
        &self.config
    }
}

/// Actor句柄，用于向Actor发送消息
#[derive(Debug, Clone)]
pub struct ActorHandle {
    /// Actor ID
    pub actor_id: usize,
    /// 消息发送通道
    sender: mpsc::UnboundedSender<ActorMessage>,
}

impl ActorHandle {
    /// 创建新的Actor句柄
    pub fn new(actor_id: usize, sender: mpsc::UnboundedSender<ActorMessage>) -> Self {
        Self { actor_id, sender }
    }

    /// 发送重采样任务
    pub async fn send_resampling_task(&self, task: ResamplingTask) -> Result<()> {
        self.sender
            .send(ActorMessage::Resampling(task))
            .map_err(|_| FunASRError::ServiceError("Failed to send task to actor".to_string()))?;
        Ok(())
    }

    /// 发送配置更新
    pub async fn send_config_update(&self, update: ConfigUpdate) -> Result<()> {
        self.sender
            .send(ActorMessage::UpdateConfig(update))
            .map_err(|_| {
                FunASRError::ServiceError("Failed to send config update to actor".to_string())
            })?;
        Ok(())
    }

    /// 发送健康检查
    pub async fn send_health_check(&self) -> Result<()> {
        self.sender.send(ActorMessage::HealthCheck).map_err(|_| {
            FunASRError::ServiceError("Failed to send health check to actor".to_string())
        })?;
        Ok(())
    }

    /// 关闭Actor
    pub async fn shutdown(&self) -> Result<()> {
        self.sender.send(ActorMessage::Shutdown).map_err(|_| {
            FunASRError::ServiceError("Failed to send shutdown to actor".to_string())
        })?;
        Ok(())
    }

    /// 检查Actor是否还活着
    pub fn is_alive(&self) -> bool {
        !self.sender.is_closed()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::services::resampler::ResamplingStrategy;

    #[test]
    fn test_actor_stats() {
        let mut stats = ActorStats::default();

        stats.update(10.0, true);
        assert_eq!(stats.total_tasks, 1);
        assert_eq!(stats.successful_tasks, 1);
        assert_eq!(stats.success_rate(), 1.0);
        assert_eq!(stats.avg_processing_time_ms, 10.0);

        stats.update(20.0, false);
        assert_eq!(stats.total_tasks, 2);
        assert_eq!(stats.successful_tasks, 1);
        assert_eq!(stats.failed_tasks, 1);
        assert_eq!(stats.success_rate(), 0.5);
        assert_eq!(stats.avg_processing_time_ms, 15.0);
    }

    #[test]
    fn test_resampling_task() {
        let audio_data = vec![1.0f32; 1000];
        let (task, _receiver) = ResamplingTask::new(
            1,
            audio_data.clone(),
            16000,
            44100,
            ResamplingStrategy::Balanced,
        );

        assert_eq!(task.task_id, 1);
        assert_eq!(task.audio_length(), 1000);
        assert_eq!(task.input_rate, 16000);
        assert_eq!(task.output_rate, 44100);
        assert!(task.estimated_output_samples() > 1000); // 上采样应该增加样本数
    }
}
