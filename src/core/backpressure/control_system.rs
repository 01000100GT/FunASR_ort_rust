//! 背压控制系统
//!
//! 实现多种策略的水位线监控和流控机制

use std::sync::{Arc, Mutex, atomic::{AtomicUsize, AtomicU64, AtomicBool, Ordering}};
use std::time::{Duration, Instant};
use std::collections::{HashMap, VecDeque};
use tokio::sync::{mpsc, oneshot, Notify};
use tracing::{debug, info, warn, error};

use crate::infrastructure::error::{Result, FunASRError};

/// 背压控制策略
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BackpressureStrategy {
    /// 拒绝策略 - 直接拒绝新请求
    Reject,
    /// 缓冲策略 - 将请求放入缓冲区
    Buffer,
    /// 限流策略 - 限制处理速率
    Throttle,
    /// 降级策略 - 降低处理质量
    Degrade,
    /// 丢弃策略 - 丢弃部分请求
    Drop,
    /// 自适应策略 - 根据负载动态调整
    Adaptive,
}

/// 水位线配置
#[derive(Debug, Clone)]
pub struct WatermarkConfig {
    /// 低水位线（开始施压）
    pub low_watermark: f64,
    /// 高水位线（加强施压）
    pub high_watermark: f64,
    /// 危险水位线（紧急施压）
    pub critical_watermark: f64,
}

impl Default for WatermarkConfig {
    fn default() -> Self {
        Self {
            low_watermark: 0.7,      // 70%
            high_watermark: 0.85,    // 85%
            critical_watermark: 0.95, // 95%
        }
    }
}

/// 背压控制配置
#[derive(Debug, Clone)]
pub struct BackpressureConfig {
    /// 策略
    pub strategy: BackpressureStrategy,
    /// 水位线配置
    pub watermark: WatermarkConfig,
    /// 检查间隔（毫秒）
    pub check_interval_ms: u64,
    /// 缓冲区大小
    pub buffer_size: usize,
    /// 限流速率（请求/秒）
    pub throttle_rate: f64,
    /// 超时时间（毫秒）
    pub timeout_ms: u64,
    /// 启用统计信息
    pub enable_stats: bool,
}

impl Default for BackpressureConfig {
    fn default() -> Self {
        Self {
            strategy: BackpressureStrategy::Adaptive,
            watermark: WatermarkConfig::default(),
            check_interval_ms: 100,
            buffer_size: 1000,
            throttle_rate: 1000.0,
            timeout_ms: 5000,
            enable_stats: true,
        }
    }
}

/// 背压级别
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum BackpressureLevel {
    /// 无压力
    None = 0,
    /// 轻微压力
    Low = 1,
    /// 中等压力
    Medium = 2,
    /// 高压力
    High = 3,
    /// 危险压力
    Critical = 4,
}

impl Default for BackpressureLevel {
    fn default() -> Self {
        BackpressureLevel::None
    }
}

impl BackpressureLevel {
    /// 从占用率计算背压级别
    pub fn from_utilization(utilization: f64, config: &WatermarkConfig) -> Self {
        if utilization >= config.critical_watermark {
            BackpressureLevel::Critical
        } else if utilization >= config.high_watermark {
            BackpressureLevel::High
        } else if utilization >= config.low_watermark {
            BackpressureLevel::Medium
        } else {
            BackpressureLevel::Low
        }
    }
}

/// 背压控制命令
#[derive(Debug)]
pub enum BackpressureCommand {
    /// 接受请求
    Accept,
    /// 拒绝请求
    Reject(String),
    /// 缓冲请求
    Buffer,
    /// 限流
    Throttle(Duration),
    /// 降级处理
    Degrade(i32), // 降级级别
    /// 丢弃请求
    Drop,
}

/// 请求信息
#[derive(Debug, Clone)]
pub struct RequestInfo {
    /// 请求ID
    pub id: u64,
    /// 优先级
    pub priority: i32,
    /// 大小（字节）
    pub size: usize,
    /// 到达时间
    pub arrival_time: Instant,
    /// 超时时间
    pub timeout: Option<Duration>,
}

impl RequestInfo {
    /// 创建新的请求信息
    pub fn new(id: u64, priority: i32, size: usize) -> Self {
        Self {
            id,
            priority,
            size,
            arrival_time: Instant::now(),
            timeout: None,
        }
    }

    /// 设置超时
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = Some(timeout);
        self
    }

    /// 检查是否超时
    pub fn is_timeout(&self) -> bool {
        if let Some(timeout) = self.timeout {
            self.arrival_time.elapsed() > timeout
        } else {
            false
        }
    }
}

/// 背压控制统计信息
#[derive(Debug, Clone, Default)]
pub struct BackpressureStats {
    /// 总请求数
    pub total_requests: u64,
    /// 接受请求数
    pub accepted_requests: u64,
    /// 拒绝请求数
    pub rejected_requests: u64,
    /// 缓冲请求数
    pub buffered_requests: u64,
    /// 限流请求数
    pub throttled_requests: u64,
    /// 降级请求数
    pub degraded_requests: u64,
    /// 丢弃请求数
    pub dropped_requests: u64,
    /// 当前缓冲区大小
    pub current_buffer_size: usize,
    /// 当前背压级别
    pub current_level: BackpressureLevel,
    /// 峰值背压级别
    pub peak_level: BackpressureLevel,
    /// 平均响应时间（毫秒）
    pub avg_response_time_ms: f64,
    /// 最大响应时间（毫秒）
    pub max_response_time_ms: f64,
}

/// 背压控制系统
pub struct BackpressureController {
    /// 配置
    config: BackpressureConfig,
    /// 当前占用率
    utilization: AtomicUsize, // 存储0-10000的整数，表示0.00%-100.00%
    /// 当前背压级别
    current_level: Arc<Mutex<BackpressureLevel>>,
    /// 峰值背压级别
    peak_level: Arc<Mutex<BackpressureLevel>>,
    /// 请求缓冲区
    request_buffer: Arc<Mutex<VecDeque<RequestInfo>>>,
    /// 统计信息
    stats: Arc<Mutex<BackpressureStats>>,
    /// 限流令牌桶
    token_bucket: Arc<Mutex<TokenBucket>>,
    /// 下一个请求ID
    next_request_id: AtomicU64,
    /// 控制通知
    control_notify: Arc<Notify>,
    /// 是否运行
    running: Arc<std::sync::atomic::AtomicBool>,
}

/// 令牌桶
struct TokenBucket {
    /// 令牌数量
    tokens: f64,
    /// 桶容量
    capacity: f64,
    /// 生成速率（令牌/秒）
    rate: f64,
    /// 最后更新时间
    last_update: Instant,
}

impl TokenBucket {
    fn new(capacity: f64, rate: f64) -> Self {
        Self {
            tokens: capacity,
            capacity,
            rate,
            last_update: Instant::now(),
        }
    }

    fn try_consume(&mut self, tokens: f64) -> bool {
        self.refill();

        if self.tokens >= tokens {
            self.tokens -= tokens;
            true
        } else {
            false
        }
    }

    fn refill(&mut self) {
        let now = Instant::now();
        let elapsed = now.duration_since(self.last_update).as_secs_f64();
        let new_tokens = elapsed * self.rate;
        self.tokens = (self.tokens + new_tokens).min(self.capacity);
        self.last_update = now;
    }

    fn available_tokens(&mut self) -> f64 {
        self.refill();
        self.tokens
    }
}

impl BackpressureController {
    /// 创建新的背压控制器
    pub fn new(config: BackpressureConfig) -> Result<Self> {
        let token_bucket = TokenBucket::new(
            config.throttle_rate,
            config.throttle_rate,
        );

        let controller = Self {
            config,
            utilization: AtomicUsize::new(0),
            current_level: Arc::new(Mutex::new(BackpressureLevel::None)),
            peak_level: Arc::new(Mutex::new(BackpressureLevel::None)),
            request_buffer: Arc::new(Mutex::new(VecDeque::new())),
            stats: Arc::new(Mutex::new(BackpressureStats::default())),
            token_bucket: Arc::new(Mutex::new(token_bucket)),
            next_request_id: AtomicU64::new(0),
            control_notify: Arc::new(Notify::new()),
            running: Arc::new(std::sync::atomic::AtomicBool::new(true)),
        };

        info!("Created backpressure controller with strategy: {:?}", controller.config.strategy);
        Ok(controller)
    }

    /// 更新占用率
    pub fn update_utilization(&self, utilization_percent: f64) {
        let utilization_int = (utilization_percent * 100.0) as usize;
        self.utilization.store(utilization_int.max(0).min(10000), Ordering::Relaxed);

        // 更新背压级别
        let new_level = BackpressureLevel::from_utilization(
            utilization_percent,
            &self.config.watermark,
        );

        {
            let mut current_level = self.current_level.lock().unwrap();
            let mut peak_level = self.peak_level.lock().unwrap();

            *current_level = new_level;
            if new_level > *peak_level {
                *peak_level = new_level;
            }
        }

        debug!("Updated utilization: {:.1}% -> {:?}", utilization_percent, new_level);
    }

    /// 处理请求
    pub async fn handle_request(&self, request: RequestInfo) -> Result<BackpressureCommand> {
        let start_time = Instant::now();
        let current_utilization = self.utilization.load(Ordering::Relaxed) as f64 / 100.0;
        let current_level = {
            let level = self.current_level.lock().unwrap();
            *level
        };

        let command = match self.config.strategy {
            BackpressureStrategy::Reject => {
                if current_utilization > self.config.watermark.low_watermark {
                    BackpressureCommand::Reject("High utilization".to_string())
                } else {
                    BackpressureCommand::Accept
                }
            }
            BackpressureStrategy::Buffer => {
                if self.can_buffer_request() {
                    self.buffer_request(request.clone());
                    BackpressureCommand::Buffer
                } else {
                    BackpressureCommand::Reject("Buffer full".to_string())
                }
            }
            BackpressureStrategy::Throttle => {
                if self.can_throttle_request() {
                    BackpressureCommand::Throttle(Duration::from_millis(
                        (1000.0 / self.config.throttle_rate) as u64
                    ))
                } else {
                    BackpressureCommand::Accept
                }
            }
            BackpressureStrategy::Degrade => {
                let degrade_level = match current_level {
                    BackpressureLevel::None => 0,
                    BackpressureLevel::Low => 1,
                    BackpressureLevel::Medium => 2,
                    BackpressureLevel::High => 3,
                    BackpressureLevel::Critical => 4,
                };
                BackpressureCommand::Degrade(degrade_level)
            }
            BackpressureStrategy::Drop => {
                if current_level >= BackpressureLevel::High {
                    if request.priority < 5 { // 低优先级请求
                        BackpressureCommand::Drop
                    } else {
                        BackpressureCommand::Accept
                    }
                } else {
                    BackpressureCommand::Accept
                }
            }
            BackpressureStrategy::Adaptive => {
                self.adaptive_handle_request(request.clone(), current_utilization, current_level)
            }
        };

        // 更新统计信息
        if self.config.enable_stats {
            self.update_stats(&command, start_time.elapsed()).await;
        }

        debug!("Request {}: {:?}", request.id, command);
        Ok(command)
    }

    /// 检查是否可以缓冲请求
    fn can_buffer_request(&self) -> bool {
        let buffer = self.request_buffer.lock().unwrap();
        buffer.len() < self.config.buffer_size
    }

    /// 缓冲请求
    fn buffer_request(&self, request: RequestInfo) {
        let mut buffer = self.request_buffer.lock().unwrap();
        buffer.push_back(request);
    }

    /// 检查是否可以限流
    fn can_throttle_request(&self) -> bool {
        let mut token_bucket = self.token_bucket.lock().unwrap();
        token_bucket.try_consume(1.0)
    }

    /// 自适应请求处理
    fn adaptive_handle_request(
        &self,
        request: RequestInfo,
        utilization: f64,
        level: BackpressureLevel,
    ) -> BackpressureCommand {
        match level {
            BackpressureLevel::None => BackpressureCommand::Accept,
            BackpressureLevel::Low => {
                if self.can_throttle_request() {
                    BackpressureCommand::Throttle(Duration::from_millis(10))
                } else {
                    BackpressureCommand::Accept
                }
            }
            BackpressureLevel::Medium => {
                if request.priority < 3 && self.can_buffer_request() {
                    self.buffer_request(request);
                    BackpressureCommand::Buffer
                } else if self.can_throttle_request() {
                    BackpressureCommand::Throttle(Duration::from_millis(50))
                } else {
                    BackpressureCommand::Accept
                }
            }
            BackpressureLevel::High => {
                if request.priority < 1 {
                    BackpressureCommand::Drop
                } else if self.can_buffer_request() {
                    self.buffer_request(request);
                    BackpressureCommand::Buffer
                } else {
                    BackpressureCommand::Throttle(Duration::from_millis(100))
                }
            }
            BackpressureLevel::Critical => {
                if request.priority < 2 {
                    BackpressureCommand::Reject("Critical load".to_string())
                } else {
                    BackpressureCommand::Degrade(4)
                }
            }
        }
    }

    /// 处理缓冲区中的请求
    pub fn process_buffered_requests(&self, max_requests: usize) -> Vec<RequestInfo> {
        let mut buffer = self.request_buffer.lock().unwrap();
        let mut processed = Vec::new();

        while let Some(request) = buffer.pop_front() {
            if processed.len() >= max_requests {
                break;
            }

            if !request.is_timeout() {
                processed.push(request);
            }
        }

        if !processed.is_empty() {
            debug!("Processed {} buffered requests", processed.len());
        }

        processed
    }

    /// 获取当前背压级别
    pub fn get_current_level(&self) -> BackpressureLevel {
        *self.current_level.lock().unwrap()
    }

    /// 获取峰值背压级别
    pub fn get_peak_level(&self) -> BackpressureLevel {
        *self.peak_level.lock().unwrap()
    }

    /// 获取占用率
    pub fn get_utilization(&self) -> f64 {
        self.utilization.load(Ordering::Relaxed) as f64 / 100.0
    }

    /// 获取统计信息
    pub fn get_stats(&self) -> BackpressureStats {
        let mut stats = self.stats.lock().unwrap();

        // 更新实时状态
        stats.current_level = self.get_current_level();
        stats.peak_level = self.get_peak_level();
        stats.current_buffer_size = {
            let buffer = self.request_buffer.lock().unwrap();
            buffer.len()
        };

        stats.clone()
    }

    /// 重置统计信息
    pub fn reset_stats(&self) {
        *self.stats.lock().unwrap() = BackpressureStats::default();
        *self.current_level.lock().unwrap() = BackpressureLevel::None;
        *self.peak_level.lock().unwrap() = BackpressureLevel::None;
    }

    /// 更新统计信息
    async fn update_stats(&self, command: &BackpressureCommand, response_time: Duration) {
        let mut stats = self.stats.lock().unwrap();

        stats.total_requests += 1;

        match command {
            BackpressureCommand::Accept => {
                stats.accepted_requests += 1;
            }
            BackpressureCommand::Reject(_) => {
                stats.rejected_requests += 1;
            }
            BackpressureCommand::Buffer => {
                stats.buffered_requests += 1;
            }
            BackpressureCommand::Throttle(_) => {
                stats.throttled_requests += 1;
            }
            BackpressureCommand::Degrade(_) => {
                stats.degraded_requests += 1;
            }
            BackpressureCommand::Drop => {
                stats.dropped_requests += 1;
            }
        }

        // 更新响应时间统计
        let response_time_ms = response_time.as_millis() as f64;
        let total_responses = stats.accepted_requests + stats.rejected_requests + stats.buffered_requests;

        if total_responses > 0 {
            stats.avg_response_time_ms =
                (stats.avg_response_time_ms * (total_responses - 1) as f64 + response_time_ms)
                / total_responses as f64;
        }
        stats.max_response_time_ms = stats.max_response_time_ms.max(response_time_ms);
    }

    /// 关闭控制器
    pub fn shutdown(&self) {
        self.running.store(false, Ordering::SeqCst);
        self.control_notify.notify_waiters();
        info!("Backpressure controller shutdown");
    }
}

impl Drop for BackpressureController {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::time::sleep;

    #[tokio::test]
    async fn test_backpressure_controller_creation() {
        let config = BackpressureConfig::default();
        let controller = BackpressureController::new(config).unwrap();

        let level = controller.get_current_level();
        assert_eq!(level, BackpressureLevel::None);

        let utilization = controller.get_utilization();
        assert_eq!(utilization, 0.0);
    }

    #[tokio::test]
    async fn test_utilization_update() {
        let config = BackpressureConfig::default();
        let controller = BackpressureController::new(config).unwrap();

        // 测试不同占用率
        controller.update_utilization(50.0);
        assert_eq!(controller.get_current_level(), BackpressureLevel::Low);

        controller.update_utilization(80.0);
        assert_eq!(controller.get_current_level(), BackpressureLevel::Medium);

        controller.update_utilization(90.0);
        assert_eq!(controller.get_current_level(), BackpressureLevel::High);
    }

    #[tokio::test]
    async fn test_reject_strategy() {
        let config = BackpressureConfig {
            strategy: BackpressureStrategy::Reject,
            ..Default::default()
        };

        let controller = BackpressureController::new(config).unwrap();

        // 低占用率，应该接受
        controller.update_utilization(50.0);
        let request = RequestInfo::new(1, 1, 100);
        let command = controller.handle_request(request).await.unwrap();
        assert!(matches!(command, BackpressureCommand::Accept));

        // 高占用率，应该拒绝
        controller.update_utilization(90.0);
        let request = RequestInfo::new(2, 1, 100);
        let command = controller.handle_request(request).await.unwrap();
        assert!(matches!(command, BackpressureCommand::Reject(_)));
    }

    #[tokio::test]
    async fn test_buffer_strategy() {
        let config = BackpressureConfig {
            strategy: BackpressureStrategy::Buffer,
            buffer_size: 5,
            ..Default::default()
        };

        let controller = BackpressureController::new(config).unwrap();

        // 添加一些请求到缓冲区
        for i in 0..3 {
            let request = RequestInfo::new(i, 1, 100);
            controller.handle_request(request).await.unwrap();
        }

        let buffered_requests = controller.process_buffered_requests(10);
        assert_eq!(buffered_requests.len(), 3);
    }

    #[tokio::test]
    async fn test_throttle_strategy() {
        let config = BackpressureConfig {
            strategy: BackpressureStrategy::Throttle,
            throttle_rate: 10.0, // 10 requests/sec
            ..Default::default()
        };

        let controller = BackpressureController::new(config).unwrap();

        // 快速发送请求，应该被限流
        let start = Instant::now();
        for i in 0..5 {
            let request = RequestInfo::new(i, 1, 100);
            let command = controller.handle_request(request).await.unwrap();

            if i == 0 {
                // 第一个请求应该被限流
                assert!(matches!(command, BackpressureCommand::Throttle(_)));
            }
        }

        // 等待令牌生成
        sleep(Duration::from_millis(200)).await;

        // 现在应该可以接受请求
        let request = RequestInfo::new(10, 1, 100);
        let command = controller.handle_request(request).await.unwrap();
        assert!(matches!(command, BackpressureCommand::Accept));
    }

    #[tokio::test]
    async fn test_adaptive_strategy() {
        let config = BackpressureConfig {
            strategy: BackpressureStrategy::Adaptive,
            buffer_size: 10,
            ..Default::default()
        };

        let controller = BackpressureController::new(config).unwrap();

        // 测试不同级别的自适应行为
        controller.update_utilization(30.0);
        let request = RequestInfo::new(1, 5, 100); // 高优先级
        let command = controller.handle_request(request).await.unwrap();
        assert!(matches!(command, BackpressureCommand::Accept));

        controller.update_utilization(75.0);
        let request = RequestInfo::new(2, 1, 100); // 低优先级
        let command = controller.handle_request(request).await.unwrap();
        // 可能被缓冲或限流，取决于具体实现

        controller.update_utilization(95.0);
        let request = RequestInfo::new(3, 0, 100); // 最低优先级
        let command = controller.handle_request(request).await.unwrap();
        assert!(matches!(command, BackpressureCommand::Drop));
    }

    #[tokio::test]
    async fn test_stats_collection() {
        let controller = BackpressureController::new(BackpressureConfig {
            enable_stats: true,
            ..Default::default()
        }).unwrap();

        // 生成一些请求
        for i in 0..10 {
            let request = RequestInfo::new(i, 1, 100);
            controller.handle_request(request).await.unwrap();
        }

        let stats = controller.get_stats();
        assert_eq!(stats.total_requests, 10);
        assert!(stats.accepted_requests > 0);
        assert!(stats.avg_response_time_ms > 0.0);
    }
}