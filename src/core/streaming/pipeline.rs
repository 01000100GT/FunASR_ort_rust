//! 流式管道
//!
//! 实现完整的流式音频处理工作流，支持多阶段处理

use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, oneshot, Mutex};
use tracing::{debug, info, warn, error};

use crate::infrastructure::error::{Result, FunASRError};
use super::{StreamController, ControllerConfig, StreamSession};
use crate::core::streaming::controller::SessionId;

/// 流式管道配置
#[derive(Debug, Clone)]
pub struct PipelineConfig {
    /// 控制器配置
    pub controller_config: ControllerConfig,
    /// 管道阶段
    pub stages: Vec<PipelineStage>,
    /// 并发处理数
    pub concurrency: usize,
    /// 错误重试次数
    pub max_retries: u32,
    /// 超时时间（秒）
    pub timeout_seconds: u64,
    /// 是否启用批处理
    pub enable_batching: bool,
    /// 批处理大小
    pub batch_size: usize,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self {
            controller_config: ControllerConfig::default(),
            stages: vec![
                PipelineStage::Resampling,
                PipelineStage::FeatureExtraction,
                PipelineStage::Normalization,
            ],
            concurrency: 4,
            max_retries: 3,
            timeout_seconds: 30,
            enable_batching: true,
            batch_size: 10,
        }
    }
}

/// 管道处理阶段
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum PipelineStage {
    /// 重采样
    Resampling,
    /// 特征提取
    FeatureExtraction,
    /// 归一化
    Normalization,
    /// VAD检测
    VAD,
    /// 自定义阶段
    Custom(String),
}

/// 管道消息
#[derive(Debug)]
enum PipelineMessage {
    /// 处理音频
    ProcessAudio {
        session_id: SessionId,
        audio_data: Vec<f32>,
        response: oneshot::Sender<Result<Vec<f32>>>,
    },
    /// 处理音频批次
    ProcessBatch {
        session_id: SessionId,
        batch_data: Vec<Vec<f32>>,
        response: oneshot::Sender<Result<Vec<Vec<f32>>>>,
    },
    /// 创建处理会话
    CreateSession {
        pipeline_config: Option<PipelineSessionConfig>,
        response: oneshot::Sender<Result<SessionId>>,
    },
    /// 获取管道状态
    GetStatus {
        response: oneshot::Sender<PipelineStatus>,
    },
    /// 获取统计信息
    GetStats {
        response: oneshot::Sender<PipelineStats>,
    },
    /// 关闭管道
    Shutdown,
}

/// 管道会话配置
#[derive(Debug, Clone)]
pub struct PipelineSessionConfig {
    /// 输入采样率
    pub input_sample_rate: u32,
    /// 输出采样率
    pub output_sample_rate: u32,
    /// 启用的处理阶段
    pub enabled_stages: Vec<PipelineStage>,
    /// 阶段特定配置
    pub stage_configs: std::collections::HashMap<String, serde_json::Value>,
}

impl Default for PipelineSessionConfig {
    fn default() -> Self {
        Self {
            input_sample_rate: 16000,
            output_sample_rate: 16000,
            enabled_stages: vec![
                PipelineStage::Resampling,
                PipelineStage::FeatureExtraction,
            ],
            stage_configs: std::collections::HashMap::new(),
        }
    }
}

/// 管道状态
#[derive(Debug, Clone)]
pub struct PipelineStatus {
    /// 是否运行中
    pub is_running: bool,
    /// 活跃会话数
    pub active_sessions: usize,
    /// 队列大小
    pub queue_size: usize,
    /// 错误率
    pub error_rate: f64,
    /// 平均处理延迟（毫秒）
    pub avg_latency_ms: f64,
    /// 吞吐量（样本/秒）
    pub throughput_samples_per_sec: f64,
}

/// 管道统计信息
#[derive(Debug, Clone, Default)]
pub struct PipelineStats {
    /// 总处理请求数
    pub total_requests: u64,
    /// 成功请求数
    pub successful_requests: u64,
    /// 失败请求数
    pub failed_requests: u64,
    /// 总处理样本数
    pub total_samples_processed: u64,
    /// 总处理时间（毫秒）
    pub total_processing_time_ms: f64,
    /// 平均批处理大小
    pub avg_batch_size: f64,
    /// 各阶段处理时间
    pub stage_processing_times: std::collections::HashMap<PipelineStage, f64>,
}

/// 流式管道
pub struct StreamPipeline {
    /// 配置
    config: PipelineConfig,
    /// 流式控制器
    controller: Arc<StreamController>,
    /// 统计信息
    stats: Arc<Mutex<PipelineStats>>,
    /// 消息发送器
    message_tx: mpsc::UnboundedSender<PipelineMessage>,
    /// 是否运行
    is_running: Arc<Mutex<bool>>,
}

impl StreamPipeline {
    /// 创建新的流式管道
    pub fn new(config: PipelineConfig) -> Result<Self> {
        let controller = Arc::new(StreamController::new(config.controller_config.clone())?);
        let (message_tx, message_rx) = mpsc::unbounded_channel();

        let pipeline = Self {
            config: config.clone(),
            controller,
            stats: Arc::new(Mutex::new(PipelineStats::default())),
            message_tx,
            is_running: Arc::new(Mutex::new(false)),
        };

        // 启动消息处理循环
        pipeline.start_message_loop(message_rx, config.clone())?;

        info!("Stream pipeline created with {} stages", config.stages.len());
        Ok(pipeline)
    }

    /// 创建处理会话
    pub async fn create_session(&self, session_config: Option<PipelineSessionConfig>) -> Result<SessionId> {
        let (response_tx, response_rx) = oneshot::channel();

        self.message_tx.send(PipelineMessage::CreateSession {
            pipeline_config: session_config,
            response: response_tx,
        }).map_err(|_| FunASRError::ServiceError("Failed to send create session message".to_string()))?;

        response_rx.await.map_err(|_| FunASRError::ServiceError("Create session response failed".to_string()))?
    }

    /// 处理音频数据
    pub async fn process_audio(&self, session_id: &SessionId, audio_data: Vec<f32>) -> Result<Vec<f32>> {
        let (response_tx, response_rx) = oneshot::channel();

        self.message_tx.send(PipelineMessage::ProcessAudio {
            session_id: session_id.clone(),
            audio_data,
            response: response_tx,
        }).map_err(|_| FunASRError::ServiceError("Failed to send process audio message".to_string()))?;

        response_rx.await.map_err(|_| FunASRError::ServiceError("Process audio response failed".to_string()))?
    }

    /// 批量处理音频
    pub async fn process_batch(&self, session_id: &SessionId, batch_data: Vec<Vec<f32>>) -> Result<Vec<Vec<f32>>> {
        let (response_tx, response_rx) = oneshot::channel();

        self.message_tx.send(PipelineMessage::ProcessBatch {
            session_id: session_id.clone(),
            batch_data,
            response: response_tx,
        }).map_err(|_| FunASRError::ServiceError("Failed to send process batch message".to_string()))?;

        response_rx.await.map_err(|_| FunASRError::ServiceError("Process batch response failed".to_string()))?
    }

    /// 获取管道状态
    pub async fn get_status(&self) -> Result<PipelineStatus> {
        let (response_tx, response_rx) = oneshot::channel();

        self.message_tx.send(PipelineMessage::GetStatus {
            response: response_tx,
        }).map_err(|_| FunASRError::ServiceError("Failed to send get status message".to_string()))?;

        Ok(response_rx.await.map_err(|_| FunASRError::ServiceError("Get status response failed".to_string()))?)
    }

    /// 获取统计信息
    pub async fn get_stats(&self) -> Result<PipelineStats> {
        let (response_tx, response_rx) = oneshot::channel();

        self.message_tx.send(PipelineMessage::GetStats {
            response: response_tx,
        }).map_err(|_| FunASRError::ServiceError("Failed to send get stats message".to_string()))?;

        Ok(response_rx.await.map_err(|_| FunASRError::ServiceError("Get stats response failed".to_string()))?)
    }

    /// 关闭管道
    pub async fn shutdown(&self) -> Result<()> {
        let _ = self.message_tx.send(PipelineMessage::Shutdown);
        self.controller.shutdown().await?;

        let mut is_running = self.is_running.lock().await;
        *is_running = false;

        info!("Stream pipeline shutdown completed");
        Ok(())
    }

    /// 启动消息处理循环
    fn start_message_loop(&self, mut message_rx: mpsc::UnboundedReceiver<PipelineMessage>, config: PipelineConfig) -> Result<()> {
        let controller = self.controller.clone();
        let stats = self.stats.clone();
        let is_running = self.is_running.clone();

        *is_running.blocking_lock() = true;

        tokio::spawn(async move {
            while *is_running.lock().await {
                match message_rx.recv().await {
                    Some(message) => {
                        match Self::handle_pipeline_message(
                            message,
                            &controller,
                            &stats,
                            &config,
                        ).await {
                            Ok(()) => {}
                            Err(e) => error!("Error handling pipeline message: {}", e),
                        }
                    }
                    None => {
                        debug!("Pipeline message channel closed");
                        break;
                    }
                }
            }

            info!("Pipeline message loop stopped");
        });

        Ok(())
    }

    /// 处理管道消息
    async fn handle_pipeline_message(
        message: PipelineMessage,
        controller: &Arc<StreamController>,
        stats: &Arc<Mutex<PipelineStats>>,
        config: &PipelineConfig,
    ) -> Result<()> {
        match message {
            PipelineMessage::ProcessAudio { session_id, audio_data, response } => {
                let start_time = Instant::now();
                let audio_len = audio_data.len();

                let result = Self::process_audio_pipeline(
                    &session_id,
                    audio_data,
                    controller,
                    config,
                ).await;

                let processing_time = start_time.elapsed().as_millis() as f64;

                // 更新统计信息
                {
                    let mut stats_guard = stats.lock().await;
                    stats_guard.total_requests += 1;
                    stats_guard.total_samples_processed += audio_len as u64;
                    stats_guard.total_processing_time_ms += processing_time;

                    if result.is_ok() {
                        stats_guard.successful_requests += 1;
                    } else {
                        stats_guard.failed_requests += 1;
                    }
                }

                let _ = response.send(result);
            }

            PipelineMessage::ProcessBatch { session_id, batch_data, response } => {
                let start_time = Instant::now();
                let batch_len = batch_data.len();
                let total_batch_samples: u64 = batch_data.iter().map(|data| data.len() as u64).sum();

                let result = if config.enable_batching {
                    Self::process_batch_pipeline(
                        &session_id,
                        batch_data,
                        controller,
                        config,
                    ).await
                } else {
                    // 逐个处理
                    let mut results = Vec::new();
                    for audio_data in batch_data {
                        match Self::process_audio_pipeline(
                            &session_id,
                            audio_data,
                            controller,
                            config,
                        ).await {
                            Ok(processed) => results.push(processed),
                            Err(e) => return Err(e),
                        }
                    }
                    Ok(results)
                };

                let processing_time = start_time.elapsed().as_millis() as f64;

                // 更新统计信息
                {
                    let mut stats_guard = stats.lock().await;
                    stats_guard.total_requests += 1;
                    stats_guard.total_samples_processed += total_batch_samples;
                    stats_guard.total_processing_time_ms += processing_time;
                    stats_guard.avg_batch_size = (stats_guard.avg_batch_size + batch_len as f64) / 2.0;

                    if result.is_ok() {
                        stats_guard.successful_requests += 1;
                    } else {
                        stats_guard.failed_requests += 1;
                    }
                }

                let _ = response.send(result);
            }

            PipelineMessage::CreateSession { pipeline_config, response } => {
                let result = Self::create_pipeline_session(
                    pipeline_config.unwrap_or_default(),
                    controller,
                ).await;

                let _ = response.send(result);
            }

            PipelineMessage::GetStatus { response } => {
                let status = Self::calculate_pipeline_status(controller, stats).await;
                let _ = response.send(status);
            }

            PipelineMessage::GetStats { response } => {
                let stats_guard = stats.lock().await;
                let _ = response.send(stats_guard.clone());
            }

            PipelineMessage::Shutdown => {
                info!("Pipeline shutdown message received");
            }
        }

        Ok(())
    }

    /// 处理音频管道
    async fn process_audio_pipeline(
        session_id: &SessionId,
        audio_data: Vec<f32>,
        controller: &Arc<StreamController>,
        config: &PipelineConfig,
    ) -> Result<Vec<f32>> {
        let session = controller.get_session(session_id).await?;
        let mut current_data = audio_data;

        // 按阶段处理
        for stage in &config.stages {
            let stage_start = Instant::now();

            current_data = match stage {
                PipelineStage::Resampling => {
                    // 写入音频数据到流式重采样器
                    session.write_audio(&current_data).await?;

                    // 等待处理完成
                    tokio::time::sleep(Duration::from_millis(10)).await;

                    // 读取处理后的数据
                    session.read_audio(current_data.len() * 2).await?
                }
                PipelineStage::FeatureExtraction => {
                    // 简化的特征提取（实际应该使用FBank等）
                    Self::extract_features(&current_data)?
                }
                PipelineStage::Normalization => {
                    Self::normalize_audio(&current_data)?
                }
                PipelineStage::VAD => {
                    // 简化的VAD处理
                    Self::apply_vad(&current_data)?
                }
                PipelineStage::Custom(name) => {
                    warn!("Custom stage '{}' not implemented, passing through", name);
                    current_data
                }
            };

            // 记录阶段处理时间
            let stage_time = stage_start.elapsed().as_millis() as f64;
            debug!("Stage {:?} completed in {:.2}ms", stage, stage_time);
        }

        Ok(current_data)
    }

    /// 批量处理音频管道
    async fn process_batch_pipeline(
        session_id: &SessionId,
        batch_data: Vec<Vec<f32>>,
        controller: &Arc<StreamController>,
        config: &PipelineConfig,
    ) -> Result<Vec<Vec<f32>>> {
        let session = controller.get_session(session_id).await?;
        let mut results = Vec::with_capacity(batch_data.len());

        // 并发处理批次
        let semaphore = Arc::new(tokio::sync::Semaphore::new(config.concurrency));
        let mut tasks = Vec::new();

        for audio_data in batch_data {
            let semaphore = semaphore.clone();
            let session = session.clone();
            let stages = config.stages.clone();

            let task = tokio::spawn(async move {
                let _permit = semaphore.acquire().await.unwrap();
                let mut current_data = audio_data;

                for stage in &stages {
                    current_data = match stage {
                        PipelineStage::Resampling => {
                            session.write_audio(&current_data).await?;
                            tokio::time::sleep(Duration::from_millis(5)).await;
                            session.read_audio(current_data.len() * 2).await?
                        }
                        PipelineStage::FeatureExtraction => {
                            Self::extract_features(&current_data)?
                        }
                        PipelineStage::Normalization => {
                            Self::normalize_audio(&current_data)?
                        }
                        PipelineStage::VAD => {
                            Self::apply_vad(&current_data)?
                        }
                        PipelineStage::Custom(_) => current_data,
                    };
                }

                Ok::<Vec<f32>, FunASRError>(current_data)
            });

            tasks.push(task);
        }

        // 等待所有任务完成
        for task in tasks {
            match task.await {
                Ok(result) => results.push(result?),
                Err(e) => return Err(FunASRError::ServiceError(format!("Batch processing task failed: {}", e))),
            }
        }

        Ok(results)
    }

    /// 创建管道会话
    async fn create_pipeline_session(
        session_config: PipelineSessionConfig,
        controller: &Arc<StreamController>,
    ) -> Result<SessionId> {
        // 根据管道配置调整流式配置
        let mut stream_config = crate::core::streaming::StreamConfig::default();

        // 设置采样率
        stream_config.input_rate = session_config.input_sample_rate;
        stream_config.output_rate = session_config.output_sample_rate;

        // 创建流式会话
        let session_id = controller.create_session(Some(stream_config)).await?;

        info!("Created pipeline session: {}", session_id);
        Ok(session_id)
    }

    /// 计算管道状态
    async fn calculate_pipeline_status(
        controller: &Arc<StreamController>,
        stats: &Arc<Mutex<PipelineStats>>,
    ) -> PipelineStatus {
        let controller_stats = controller.get_stats().await.unwrap_or_default();
        let stats_guard = stats.lock().await;

        let error_rate = if stats_guard.total_requests > 0 {
            stats_guard.failed_requests as f64 / stats_guard.total_requests as f64
        } else {
            0.0
        };

        let avg_latency = if stats_guard.total_requests > 0 {
            stats_guard.total_processing_time_ms / stats_guard.total_requests as f64
        } else {
            0.0
        };

        let throughput = if stats_guard.total_processing_time_ms > 0.0 {
            (stats_guard.total_samples_processed as f64) / (stats_guard.total_processing_time_ms / 1000.0)
        } else {
            0.0
        };

        PipelineStatus {
            is_running: true,
            active_sessions: controller_stats.active_sessions,
            queue_size: 0, // 简化实现
            error_rate,
            avg_latency_ms: avg_latency,
            throughput_samples_per_sec: throughput,
        }
    }

    /// 提取特征（简化版）
    fn extract_features(audio_data: &[f32]) -> Result<Vec<f32>> {
        // 这里应该是实际的FBank特征提取
        // 简化实现：返回移动平均值
        let window_size = 3;
        let mut features = Vec::with_capacity(audio_data.len());

        for i in 0..audio_data.len() {
            let start = i.saturating_sub(window_size / 2);
            let end = (i + window_size / 2 + 1).min(audio_data.len());
            let window = &audio_data[start..end];
            let avg = window.iter().sum::<f32>() / window.len() as f32;
            features.push(avg);
        }

        Ok(features)
    }

    /// 音频归一化
    fn normalize_audio(audio_data: &[f32]) -> Result<Vec<f32>> {
        let max_value = audio_data.iter().map(|x| x.abs()).fold(0.0f32, f32::max);

        if max_value > 0.0 {
            Ok(audio_data.iter().map(|&x| x / max_value).collect())
        } else {
            Ok(audio_data.to_vec())
        }
    }

    /// 应用VAD（简化版）
    fn apply_vad(audio_data: &[f32]) -> Result<Vec<f32>> {
        // 简化的VAD：只保留能量超过阈值的音频段
        let threshold = 0.1;
        let frame_size = 1024;
        let mut vad_result = Vec::new();

        for frame in audio_data.chunks(frame_size) {
            let energy = frame.iter().map(|x| x * x).sum::<f32>();
            if energy > threshold {
                vad_result.extend_from_slice(frame);
            } else {
                vad_result.extend(vec![0.0; frame.len()]);
            }
        }

        Ok(vad_result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_pipeline_creation() {
        let config = PipelineConfig::default();
        let pipeline = StreamPipeline::new(config).unwrap();

        let status = pipeline.get_status().await.unwrap();
        assert!(status.is_running);
        assert_eq!(status.active_sessions, 0);
    }

    #[tokio::test]
    async fn test_pipeline_session() {
        let config = PipelineConfig::default();
        let pipeline = StreamPipeline::new(config).unwrap();

        let session_config = PipelineSessionConfig::default();
        let session_id = pipeline.create_session(Some(session_config)).await.unwrap();

        // 处理音频
        let test_audio = vec![0.5f32; 1000];
        let result = pipeline.process_audio(&session_id, test_audio).await.unwrap();

        assert!(!result.is_empty());
    }

    #[tokio::test]
    async fn test_pipeline_batch_processing() {
        let mut config = PipelineConfig::default();
        config.enable_batching = true;
        config.batch_size = 3;

        let pipeline = StreamPipeline::new(config).unwrap();
        let session_id = pipeline.create_session(None).await.unwrap();

        // 创建批处理数据
        let batch_data = vec![
            vec![0.1f32; 500],
            vec![0.2f32; 500],
            vec![0.3f32; 500],
        ];

        let results = pipeline.process_batch(&session_id, batch_data).await.unwrap();
        assert_eq!(results.len(), 3);

        for result in results {
            assert!(!result.is_empty());
        }
    }

    #[tokio::test]
    async fn test_pipeline_stats() {
        let config = PipelineConfig::default();
        let pipeline = StreamPipeline::new(config).unwrap();

        let session_id = pipeline.create_session(None).await.unwrap();
        let test_audio = vec![0.5f32; 1000];

        // 处理一些音频
        let _ = pipeline.process_audio(&session_id, test_audio).await.unwrap();

        let stats = pipeline.get_stats().await.unwrap();
        assert_eq!(stats.total_requests, 1);
        assert_eq!(stats.successful_requests, 1);
        assert!(stats.total_samples_processed > 0);
    }
}