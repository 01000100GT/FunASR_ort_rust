//! 流式控制器
//!
//! 管理多个流式会话，提供统一的流式处理接口

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, oneshot, Mutex, RwLock};
use tracing::{debug, info, warn, error};
use uuid::Uuid;

use crate::infrastructure::error::{Result, FunASRError};
use super::{StreamingResampler, StreamConfig, StreamStatus, StreamHealth};

/// 流式会话ID
pub type SessionId = String;

/// 流式控制器配置
#[derive(Debug, Clone)]
pub struct ControllerConfig {
    /// 最大并发会话数
    pub max_sessions: usize,
    /// 会话超时时间（秒）
    pub session_timeout_seconds: u64,
    /// 健康检查间隔
    pub health_check_interval_ms: u64,
    /// 自动清理失效会话
    pub auto_cleanup: bool,
    /// 默认流式配置
    pub default_stream_config: StreamConfig,
}

impl Default for ControllerConfig {
    fn default() -> Self {
        Self {
            max_sessions: 100,
            session_timeout_seconds: 300, // 5分钟
            health_check_interval_ms: 30000, // 30秒
            auto_cleanup: true,
            default_stream_config: StreamConfig::default(),
        }
    }
}

/// 流式会话
#[derive(Debug)]
pub struct StreamSession {
    /// 会话ID
    pub session_id: SessionId,
    /// 流式重采样器
    pub resampler: Arc<StreamingResampler>,
    /// 创建时间
    pub created_at: Instant,
    /// 最后活动时间
    pub last_activity: Arc<Mutex<Instant>>,
    /// 会话状态
    pub state: Arc<RwLock<SessionState>>,
    /// 会话配置
    pub config: StreamConfig,
}

/// 会话状态
#[derive(Debug, Clone, PartialEq)]
pub enum SessionState {
    /// 初始化中
    Initializing,
    /// 运行中
    Running,
    /// 暂停
    Paused,
    /// 停止
    Stopped,
    /// 错误
    Error(String),
}

/// 控制器消息
#[derive(Debug)]
enum ControllerMessage {
    /// 创建新会话
    CreateSession {
        session_id: SessionId,
        config: Option<StreamConfig>,
        response: oneshot::Sender<Result<SessionId>>,
    },
    /// 获取会话
    GetSession {
        session_id: SessionId,
        response: oneshot::Sender<Result<Arc<StreamSession>>>,
    },
    /// 删除会话
    DeleteSession {
        session_id: SessionId,
        response: oneshot::Sender<Result<()>>,
    },
    /// 列出所有会话
    ListSessions {
        response: oneshot::Sender<Vec<SessionInfo>>,
    },
    /// 健康检查
    HealthCheck {
        session_id: Option<SessionId>,
        response: oneshot::Sender<HashMap<SessionId, StreamHealth>>,
    },
    /// 清理过期会话
    Cleanup,
    /// 获取控制器统计
    GetStats {
        response: oneshot::Sender<ControllerStats>,
    },
    /// 关闭控制器
    Shutdown,
}

/// 会话信息
#[derive(Debug, Clone)]
pub struct SessionInfo {
    pub session_id: SessionId,
    pub state: SessionState,
    pub created_at: Instant,
    pub last_activity: Instant,
    pub config: StreamConfig,
}

/// 控制器统计信息
#[derive(Debug, Clone)]
pub struct ControllerStats {
    /// 总会话数
    pub total_sessions: u64,
    /// 活跃会话数
    pub active_sessions: usize,
    /// 已完成会话数
    pub completed_sessions: u64,
    /// 错误会话数
    pub error_sessions: u64,
    /// 平均会话时长（秒）
    pub avg_session_duration_seconds: f64,
    /// 总处理音频量（样本数）
    pub total_audio_samples: u64,
}

impl Default for ControllerStats {
    fn default() -> Self {
        Self {
            total_sessions: 0,
            active_sessions: 0,
            completed_sessions: 0,
            error_sessions: 0,
            avg_session_duration_seconds: 0.0,
            total_audio_samples: 0,
        }
    }
}

/// 流式控制器
pub struct StreamController {
    /// 配置
    config: ControllerConfig,
    /// 活跃会话
    sessions: Arc<RwLock<HashMap<SessionId, Arc<StreamSession>>>>,
    /// 统计信息
    stats: Arc<Mutex<ControllerStats>>,
    /// 消息发送器
    message_tx: mpsc::UnboundedSender<ControllerMessage>,
    /// 是否运行
    is_running: Arc<Mutex<bool>>,
}

impl StreamController {
    /// 创建新的流式控制器
    pub fn new(config: ControllerConfig) -> Result<Self> {
        let (message_tx, message_rx) = mpsc::unbounded_channel();

        let controller = Self {
            config: config.clone(),
            sessions: Arc::new(RwLock::new(HashMap::new())),
            stats: Arc::new(Mutex::new(ControllerStats::default())),
            message_tx,
            is_running: Arc::new(Mutex::new(false)),
        };

        // 启动消息处理循环
        controller.start_message_loop(message_rx, config.clone())?;

        info!("Stream controller created with max sessions: {}", config.max_sessions);
        Ok(controller)
    }

    /// 创建新会话
    pub async fn create_session(&self, config: Option<StreamConfig>) -> Result<SessionId> {
        let session_id = Uuid::new_v4().to_string();
        let (response_tx, response_rx) = oneshot::channel();

        self.message_tx.send(ControllerMessage::CreateSession {
            session_id: session_id.clone(),
            config,
            response: response_tx,
        }).map_err(|_| FunASRError::ServiceError("Failed to send create session message".to_string()))?;

        response_rx.await.map_err(|_| FunASRError::ServiceError("Create session response failed".to_string()))?
    }

    /// 获取会话
    pub async fn get_session(&self, session_id: &SessionId) -> Result<Arc<StreamSession>> {
        let (response_tx, response_rx) = oneshot::channel();

        self.message_tx.send(ControllerMessage::GetSession {
            session_id: session_id.clone(),
            response: response_tx,
        }).map_err(|_| FunASRError::ServiceError("Failed to send get session message".to_string()))?;

        response_rx.await.map_err(|_| FunASRError::ServiceError("Get session response failed".to_string()))?
    }

    /// 删除会话
    pub async fn delete_session(&self, session_id: &SessionId) -> Result<()> {
        let (response_tx, response_rx) = oneshot::channel();

        self.message_tx.send(ControllerMessage::DeleteSession {
            session_id: session_id.clone(),
            response: response_tx,
        }).map_err(|_| FunASRError::ServiceError("Failed to send delete session message".to_string()))?;

        response_rx.await.map_err(|_| FunASRError::ServiceError("Delete session response failed".to_string()))?
    }

    /// 列出所有会话
    pub async fn list_sessions(&self) -> Result<Vec<SessionInfo>> {
        let (response_tx, response_rx) = oneshot::channel();

        self.message_tx.send(ControllerMessage::ListSessions {
            response: response_tx,
        }).map_err(|_| FunASRError::ServiceError("Failed to send list sessions message".to_string()))?;

        Ok(response_rx.await.map_err(|_| FunASRError::ServiceError("List sessions response failed".to_string()))?)
    }

    /// 健康检查
    pub async fn health_check(&self, session_id: Option<&SessionId>) -> Result<HashMap<SessionId, StreamHealth>> {
        let (response_tx, response_rx) = oneshot::channel();

        self.message_tx.send(ControllerMessage::HealthCheck {
            session_id: session_id.cloned(),
            response: response_tx,
        }).map_err(|_| FunASRError::ServiceError("Failed to send health check message".to_string()))?;

        Ok(response_rx.await.map_err(|_| FunASRError::ServiceError("Health check response failed".to_string()))?)
    }

    /// 获取统计信息
    pub async fn get_stats(&self) -> Result<ControllerStats> {
        let (response_tx, response_rx) = oneshot::channel();

        self.message_tx.send(ControllerMessage::GetStats {
            response: response_tx,
        }).map_err(|_| FunASRError::ServiceError("Failed to send get stats message".to_string()))?;

        Ok(response_rx.await.map_err(|_| FunASRError::ServiceError("Get stats response failed".to_string()))?)
    }

    /// 关闭控制器
    pub async fn shutdown(&self) -> Result<()> {
        let _ = self.message_tx.send(ControllerMessage::Shutdown);

        let mut is_running = self.is_running.lock().await;
        *is_running = false;

        info!("Stream controller shutdown completed");
        Ok(())
    }

    /// 启动消息处理循环
    fn start_message_loop(&self, mut message_rx: mpsc::UnboundedReceiver<ControllerMessage>, config: ControllerConfig) -> Result<()> {
        let sessions = self.sessions.clone();
        let stats = self.stats.clone();
        let is_running = self.is_running.clone();

        *is_running.blocking_lock() = true;

        tokio::spawn(async move {
            // 启动健康检查任务
            let health_check_sessions = sessions.clone();
            let health_check_config = config.clone();
            let health_check_handle = tokio::spawn(async move {
                let mut interval = tokio::time::interval(Duration::from_millis(health_check_config.health_check_interval_ms));
                loop {
                    interval.tick().await;
                    if health_check_config.auto_cleanup {
                        Self::cleanup_expired_sessions(&health_check_sessions, &health_check_config).await;
                    }
                }
            });

            while *is_running.lock().await {
                match message_rx.recv().await {
                    Some(message) => {
                        match Self::handle_controller_message(
                            message,
                            &sessions,
                            &stats,
                            &config,
                        ).await {
                            Ok(()) => {}
                            Err(e) => error!("Error handling controller message: {}", e),
                        }
                    }
                    None => {
                        debug!("Controller message channel closed");
                        break;
                    }
                }
            }

            health_check_handle.abort();
            info!("Controller message loop stopped");
        });

        Ok(())
    }

    /// 处理控制器消息
    async fn handle_controller_message(
        message: ControllerMessage,
        sessions: &Arc<RwLock<HashMap<SessionId, Arc<StreamSession>>>>,
        stats: &Arc<Mutex<ControllerStats>>,
        config: &ControllerConfig,
    ) -> Result<()> {
        match message {
            ControllerMessage::CreateSession { session_id, config: session_config, response } => {
                let result = Self::handle_create_session(
                    &session_id,
                    session_config.unwrap_or_else(|| config.default_stream_config.clone()),
                    sessions,
                    stats,
                    config,
                ).await;

                let _ = response.send(result);
            }

            ControllerMessage::GetSession { session_id, response } => {
                let sessions_guard = sessions.read().await;
                let result = if let Some(session) = sessions_guard.get(&session_id) {
                    Ok(session.clone())
                } else {
                    Err(FunASRError::ServiceError("Session not found".to_string()))
                };
                drop(sessions_guard);

                let _ = response.send(result);
            }

            ControllerMessage::DeleteSession { session_id, response } => {
                let result = Self::handle_delete_session(&session_id, sessions, stats).await;
                let _ = response.send(result);
            }

            ControllerMessage::ListSessions { response } => {
                let sessions_guard = sessions.read().await;
                let session_infos: Vec<SessionInfo> = sessions_guard.values().map(|session| {
                    let state = session.state.blocking_read().clone();
                    SessionInfo {
                        session_id: session.session_id.clone(),
                        state,
                        created_at: session.created_at,
                        last_activity: *session.last_activity.blocking_lock(),
                        config: session.config.clone(),
                    }
                }).collect();
                drop(sessions_guard);

                let _ = response.send(session_infos);
            }

            ControllerMessage::HealthCheck { session_id, response } => {
                let health_map = Self::handle_health_check(&session_id, sessions).await;
                let _ = response.send(health_map);
            }

            ControllerMessage::Cleanup => {
                Self::cleanup_expired_sessions(sessions, config).await;
            }

            ControllerMessage::GetStats { response } => {
                let stats_guard = stats.lock().await;
                let _ = response.send(stats_guard.clone());
            }

            ControllerMessage::Shutdown => {
                info!("Controller shutdown message received");
                // 清理所有会话
                let mut sessions_guard = sessions.write().await;
                for session in sessions_guard.values() {
                    let _ = session.resampler.stop().await;
                }
                sessions_guard.clear();
                drop(sessions_guard);
            }
        }

        Ok(())
    }

    /// 处理创建会话
    async fn handle_create_session(
        session_id: &SessionId,
        session_config: StreamConfig,
        sessions: &Arc<RwLock<HashMap<SessionId, Arc<StreamSession>>>>,
        stats: &Arc<Mutex<ControllerStats>>,
        config: &ControllerConfig,
    ) -> Result<SessionId> {
        // 检查会话数量限制
        {
            let sessions_guard = sessions.read().await;
            if sessions_guard.len() >= config.max_sessions {
                return Err(FunASRError::ServiceError("Maximum sessions limit reached".to_string()));
            }
        }

        // 创建流式重采样器
        let resampler = Arc::new(StreamingResampler::new(session_config.clone())?);

        // 创建会话
        let session = Arc::new(StreamSession {
            session_id: session_id.clone(),
            resampler: resampler.clone(),
            created_at: Instant::now(),
            last_activity: Arc::new(Mutex::new(Instant::now())),
            state: Arc::new(RwLock::new(SessionState::Initializing)),
            config: session_config,
        });

        // 启动流式处理
        resampler.start().await?;

        // 更新会话状态
        *session.state.write().await = SessionState::Running;

        // 添加到会话列表
        {
            let mut sessions_guard = sessions.write().await;
            sessions_guard.insert(session_id.clone(), session);
        }

        // 更新统计信息
        {
            let mut stats_guard = stats.lock().await;
            stats_guard.total_sessions += 1;
            stats_guard.active_sessions = sessions.read().await.len();
        }

        info!("Created new session: {}", session_id);
        Ok(session_id.clone())
    }

    /// 处理删除会话
    async fn handle_delete_session(
        session_id: &SessionId,
        sessions: &Arc<RwLock<HashMap<SessionId, Arc<StreamSession>>>>,
        stats: &Arc<Mutex<ControllerStats>>,
    ) -> Result<()> {
        let session = {
            let mut sessions_guard = sessions.write().await;
            sessions_guard.remove(session_id)
        };

        if let Some(session) = session {
            // 停止流式处理
            let _ = session.resampler.stop().await;

            // 更新会话状态
            *session.state.write().await = SessionState::Stopped;

            // 更新统计信息
            {
                let mut stats_guard = stats.lock().await;
                stats_guard.active_sessions = sessions.read().await.len();
                stats_guard.completed_sessions += 1;

                // 计算会话时长
                let duration = session.created_at.elapsed().as_secs_f64();
                stats_guard.avg_session_duration_seconds =
                    (stats_guard.avg_session_duration_seconds + duration) / 2.0;
            }

            info!("Deleted session: {}", session_id);
            Ok(())
        } else {
            Err(FunASRError::ServiceError("Session not found".to_string()))
        }
    }

    /// 处理健康检查
    async fn handle_health_check(
        session_id: &Option<SessionId>,
        sessions: &Arc<RwLock<HashMap<SessionId, Arc<StreamSession>>>>,
    ) -> HashMap<SessionId, StreamHealth> {
        let sessions_guard = sessions.read().await;
        let mut health_map = HashMap::new();

        let sessions_to_check = if let Some(id) = session_id {
            vec![(id.clone(), sessions_guard.get(id).cloned())]
        } else {
            sessions_guard.iter().map(|(id, session)| (id.clone(), Some(session.clone()))).collect()
        };

        for (id, session_option) in sessions_to_check {
            if let Some(session) = session_option {
                match session.resampler.health_check().await {
                    Ok(health) => {
                        health_map.insert(id, health);
                    }
                    Err(e) => {
                        warn!("Health check failed for session {}: {}", id, e);
                        // 健康检查失败时更新会话状态
                        *session.state.write().await = SessionState::Error(e.to_string());
                    }
                }
            }
        }

        health_map
    }

    /// 清理过期会话
    async fn cleanup_expired_sessions(
        sessions: &Arc<RwLock<HashMap<SessionId, Arc<StreamSession>>>>,
        config: &ControllerConfig,
    ) {
        let now = Instant::now();
        let timeout_duration = Duration::from_secs(config.session_timeout_seconds);

        let expired_sessions: Vec<SessionId> = {
            let sessions_guard = sessions.read().await;
            let mut expired = Vec::new();
            for (id, session) in sessions_guard.iter() {
                let last_activity = *session.last_activity.lock().await;
                if now.duration_since(last_activity) > timeout_duration {
                    expired.push(id.clone());
                }
            }
            expired
        };

        if !expired_sessions.is_empty() {
            info!("Cleaning up {} expired sessions", expired_sessions.len());

            for session_id in expired_sessions {
                let mut sessions_guard = sessions.write().await;
                if let Some(session) = sessions_guard.remove(&session_id) {
                    let _ = session.resampler.stop().await;
                    debug!("Cleaned up expired session: {}", session_id);
                }
            }
        }
    }
}

impl StreamSession {
    /// 更新活动时间
    pub async fn update_activity(&self) {
        let mut last_activity = self.last_activity.lock().await;
        *last_activity = Instant::now();
    }

    /// 写入音频数据
    pub async fn write_audio(&self, data: &[f32]) -> Result<usize> {
        self.update_activity().await;
        self.resampler.write_input(data).await
    }

    /// 读取处理后的音频数据
    pub async fn read_audio(&self, max_samples: usize) -> Result<Vec<f32>> {
        self.update_activity().await;
        self.resampler.read_output(max_samples).await
    }

    /// 获取会话状态
    pub async fn get_state(&self) -> SessionState {
        self.state.read().await.clone()
    }

    /// 获取流式状态
    pub async fn get_stream_status(&self) -> Result<StreamStatus> {
        self.resampler.get_status().await
    }

    /// 暂停会话
    pub async fn pause(&self) -> Result<()> {
        self.resampler.stop().await?;
        *self.state.write().await = SessionState::Paused;
        Ok(())
    }

    /// 恢复会话
    pub async fn resume(&self) -> Result<()> {
        self.resampler.start().await?;
        *self.state.write().await = SessionState::Running;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_controller_creation() {
        let config = ControllerConfig::default();
        let controller = StreamController::new(config).unwrap();

        let stats = controller.get_stats().await.unwrap();
        assert_eq!(stats.active_sessions, 0);
        assert_eq!(stats.total_sessions, 0);
    }

    #[tokio::test]
    async fn test_session_management() {
        let config = ControllerConfig::default();
        let controller = StreamController::new(config).unwrap();

        // 创建会话
        let session_id = controller.create_session(None).await.unwrap();

        // 获取会话
        let session = controller.get_session(&session_id).await.unwrap();
        assert_eq!(session.session_id, session_id);

        // 列出会话
        let sessions = controller.list_sessions().await.unwrap();
        assert_eq!(sessions.len(), 1);
        assert_eq!(sessions[0].session_id, session_id);

        // 删除会话
        controller.delete_session(&session_id).await.unwrap();

        let sessions = controller.list_sessions().await.unwrap();
        assert_eq!(sessions.len(), 0);
    }

    #[tokio::test]
    async fn test_session_audio_processing() {
        let config = ControllerConfig::default();
        let controller = StreamController::new(config).unwrap();

        let session_id = controller.create_session(None).await.unwrap();
        let session = controller.get_session(&session_id).await.unwrap();

        // 写入测试音频
        let test_audio = vec![0.5f32; 1000];
        let written = session.write_audio(&test_audio).await.unwrap();
        assert_eq!(written, 1000);

        // 等待处理
        tokio::time::sleep(Duration::from_millis(100)).await;

        // 读取处理后的音频
        let output = session.read_audio(2000).await.unwrap();
        assert!(!output.is_empty());
    }
}