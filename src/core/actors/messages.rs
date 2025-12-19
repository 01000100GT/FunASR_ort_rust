//! Actor消息系统
//!
//! 定义Actor间通信的消息类型和协议

use std::sync::Arc;
use crate::services::{ResamplingStrategy, ResamplingConfig};
use crate::infrastructure::error::Result;

/// Actor消息类型
#[derive(Debug)]
pub enum ActorMessage {
    /// 重采样任务消息
    Resampling(ResamplingTask),
    /// 批量重采样任务消息
    BatchResampling(BatchResamplingTask),
    /// 配置更新消息
    UpdateConfig(ConfigUpdate),
    /// 健康检查消息
    HealthCheck,
    /// 关闭消息
    Shutdown,
}

/// 单个重采样任务
#[derive(Debug)]
pub struct ResamplingTask {
    /// 任务ID
    pub task_id: u64,
    /// 输入音频数据
    pub audio_data: Arc<Vec<f32>>,
    /// 输入采样率
    pub input_rate: u32,
    /// 输出采样率
    pub output_rate: u32,
    /// 重采样策略
    pub strategy: ResamplingStrategy,
    /// 响应通道
    pub response_sender: tokio::sync::oneshot::Sender<ResamplingResult>,
}

/// 批量重采样任务
#[derive(Debug)]
pub struct BatchResamplingTask {
    /// 任务ID
    pub task_id: u64,
    /// 输入音频数据列表
    pub audio_batch: Vec<Arc<Vec<f32>>>,
    /// 输入采样率列表
    pub input_rates: Vec<u32>,
    /// 输出采样率列表
    pub output_rates: Vec<u32>,
    /// 重采样策略
    pub strategy: ResamplingStrategy,
    /// 响应通道
    pub response_sender: tokio::sync::oneshot::Sender<BatchResamplingResult>,
}

/// 配置更新消息
#[derive(Debug)]
pub struct ConfigUpdate {
    /// 新的配置
    pub config: ResamplingConfig,
    /// 响应通道
    pub response_sender: tokio::sync::oneshot::Sender<ConfigUpdateResult>,
}

/// 重采样结果
#[derive(Debug, Clone)]
pub struct ResamplingResult {
    /// 任务ID
    pub task_id: u64,
    /// 处理状态
    pub status: TaskStatus,
    /// 输出音频数据（成功时）
    pub audio_data: Option<Arc<Vec<f32>>>,
    /// 错误信息（失败时）
    pub error: Option<String>,
    /// 处理时间（毫秒）
    pub processing_time_ms: f64,
}

/// 批量重采样结果
#[derive(Debug, Clone)]
pub struct BatchResamplingResult {
    /// 任务ID
    pub task_id: u64,
    /// 处理状态
    pub status: TaskStatus,
    /// 输出音频数据列表（成功时）
    pub audio_results: Vec<Option<Arc<Vec<f32>>>>,
    /// 错误信息列表（失败时）
    pub errors: Vec<Option<String>>,
    /// 处理时间（毫秒）
    pub processing_time_ms: f64,
    /// 成功处理的数量
    pub successful_count: usize,
}

/// 配置更新结果
#[derive(Debug, Clone)]
pub struct ConfigUpdateResult {
    /// 更新状态
    pub status: TaskStatus,
    /// 错误信息（失败时）
    pub error: Option<String>,
}

/// 任务状态
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaskStatus {
    /// 成功
    Success,
    /// 失败
    Failed,
    /// 部分成功（批量任务）
    PartialSuccess,
    /// 已取消
    Cancelled,
}

impl TaskStatus {
    /// 判断是否为成功状态
    pub fn is_success(&self) -> bool {
        matches!(self, TaskStatus::Success | TaskStatus::PartialSuccess)
    }

    /// 判断是否为失败状态
    pub fn is_failure(&self) -> bool {
        matches!(self, TaskStatus::Failed | TaskStatus::Cancelled)
    }
}

impl ResamplingTask {
    /// 创建新的重采样任务
    pub fn new(
        task_id: u64,
        audio_data: Vec<f32>,
        input_rate: u32,
        output_rate: u32,
        strategy: ResamplingStrategy,
    ) -> (Self, tokio::sync::oneshot::Receiver<ResamplingResult>) {
        let (tx, rx) = tokio::sync::oneshot::channel();

        let task = Self {
            task_id,
            audio_data: Arc::new(audio_data),
            input_rate,
            output_rate,
            strategy,
            response_sender: tx,
        };

        (task, rx)
    }

    /// 获取音频长度
    pub fn audio_length(&self) -> usize {
        self.audio_data.len()
    }

    /// 计算预计输出样本数
    pub fn estimated_output_samples(&self) -> usize {
        let ratio = self.output_rate as f64 / self.input_rate as f64;
        (self.audio_data.len() as f64 * ratio) as usize
    }
}

impl BatchResamplingTask {
    /// 创建新的批量重采样任务
    pub fn new(
        task_id: u64,
        audio_batch: Vec<Vec<f32>>,
        input_rates: Vec<u32>,
        output_rates: Vec<u32>,
        strategy: ResamplingStrategy,
    ) -> (Self, tokio::sync::oneshot::Receiver<BatchResamplingResult>) {
        let (tx, rx) = tokio::sync::oneshot::channel();

        let arc_batch: Vec<Arc<Vec<f32>>> = audio_batch
            .into_iter()
            .map(|audio| Arc::new(audio))
            .collect();

        let task = Self {
            task_id,
            audio_batch: arc_batch,
            input_rates,
            output_rates,
            strategy,
            response_sender: tx,
        };

        (task, rx)
    }

    /// 获取批量大小
    pub fn batch_size(&self) -> usize {
        self.audio_batch.len()
    }

    /// 验证批量数据一致性
    pub fn validate(&self) -> Result<()> {
        let batch_size = self.batch_size();

        if self.input_rates.len() != batch_size ||
           self.output_rates.len() != batch_size {
            return Err(crate::infrastructure::error::FunASRError::AudioError(
                "Batch size mismatch between audio data and rate vectors".to_string()
            ));
        }

        // 验证采样率范围
        for &rate in &self.input_rates {
            crate::services::resampler::validate_sample_rate(rate)?;
        }

        for &rate in &self.output_rates {
            crate::services::resampler::validate_sample_rate(rate)?;
        }

        Ok(())
    }
}

impl ConfigUpdate {
    /// 创建新的配置更新任务
    pub fn new(
        config: ResamplingConfig,
    ) -> (Self, tokio::sync::oneshot::Receiver<ConfigUpdateResult>) {
        let (tx, rx) = tokio::sync::oneshot::channel();

        let task = Self {
            config,
            response_sender: tx,
        };

        (task, rx)
    }
}