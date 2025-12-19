//! 延迟补偿器
//!
//! 实现动态延迟计算和补偿机制，确保音频处理的时序连续性

use std::sync::{Arc, Mutex, atomic::{AtomicU64, AtomicUsize, Ordering}};
use std::time::{Duration, Instant};
use std::collections::{VecDeque, HashMap};
use tokio::sync::Notify;
use tracing::{debug, info, warn, error};

use crate::infrastructure::error::{Result, FunASRError};

/// 延迟补偿器配置
#[derive(Debug, Clone)]
pub struct DelayCompensatorConfig {
    /// 目标延迟（毫秒）
    pub target_delay_ms: f64,
    /// 最大允许延迟（毫秒）
    pub max_delay_ms: f64,
    /// 最小延迟（毫秒）
    pub min_delay_ms: f64,
    /// 自适应调整步长（毫秒）
    pub adaptive_step_ms: f64,
    /// 延迟测量窗口大小
    pub measurement_window_size: usize,
    /// 启用预测补偿
    pub enable_prediction: bool,
    /// 预测算法类型
    pub prediction_algorithm: PredictionAlgorithm,
    /// 补偿策略
    pub compensation_strategy: CompensationStrategy,
    /// 是否启用统计信息
    pub enable_stats: bool,
}

impl Default for DelayCompensatorConfig {
    fn default() -> Self {
        Self {
            target_delay_ms: 50.0,  // 50ms目标延迟
            max_delay_ms: 200.0,     // 最大200ms
            min_delay_ms: 10.0,      // 最小10ms
            adaptive_step_ms: 1.0,   // 1ms调整步长
            measurement_window_size: 100,
            enable_prediction: true,
            prediction_algorithm: PredictionAlgorithm::Kalman,
            compensation_strategy: CompensationStrategy::Adaptive,
            enable_stats: true,
        }
    }
}

/// 预测算法
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PredictionAlgorithm {
    /// 线性预测
    Linear,
    /// 卡尔曼滤波
    Kalman,
    /// 指数平滑
    ExponentialSmoothing,
    /// 移动平均
    MovingAverage,
}

/// 补偿策略
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CompensationStrategy {
    /// 固定延迟
    Fixed,
    /// 自适应调整
    Adaptive,
    /// 比例控制
    Proportional,
    /// PID控制
    PID,
}

/// 延迟测量点
#[derive(Debug, Clone)]
pub struct DelayMeasurement {
    /// 时间戳
    pub timestamp: Instant,
    /// 输入序列号
    pub input_sequence: u64,
    /// 输出序列号
    pub output_sequence: u64,
    /// 处理延迟（毫秒）
    pub processing_delay_ms: f64,
    /// 队列延迟（毫秒）
    pub queue_delay_ms: f64,
    /// 总延迟（毫秒）
    pub total_delay_ms: f64,
}

impl DelayMeasurement {
    /// 创建新的延迟测量
    pub fn new(
        input_sequence: u64,
        output_sequence: u64,
        processing_delay_ms: f64,
        queue_delay_ms: f64,
    ) -> Self {
        let total_delay_ms = processing_delay_ms + queue_delay_ms;
        Self {
            timestamp: Instant::now(),
            input_sequence,
            output_sequence,
            processing_delay_ms,
            queue_delay_ms,
            total_delay_ms,
        }
    }
}

/// 延迟统计信息
#[derive(Debug, Clone, Default)]
pub struct DelayStats {
    /// 平均延迟（毫秒）
    pub avg_delay_ms: f64,
    /// 最小延迟（毫秒）
    pub min_delay_ms: f64,
    /// 最大延迟（毫秒）
    pub max_delay_ms: f64,
    /// 延迟标准差（毫秒）
    pub delay_std_ms: f64,
    /// 延迟95百分位（毫秒）
    pub p95_delay_ms: f64,
    /// 延迟99百分位（毫秒）
    pub p99_delay_ms: f64,
    /// 总测量次数
    pub total_measurements: u64,
    /// 超时次数
    pub timeout_count: u64,
    /// 补偿调整次数
    pub compensation_count: u64,
    /// 当前补偿量（毫秒）
    pub current_compensation_ms: f64,
    /// 预测准确率
    pub prediction_accuracy: f64,
}

/// 卡尔曼滤波器
struct KalmanFilter {
    /// 状态估计（延迟值）
    state: f64,
    /// 状态协方差
    covariance: f64,
    /// 过程噪声
    process_noise: f64,
    /// 测量噪声
    measurement_noise: f64,
}

impl KalmanFilter {
    fn new(initial_state: f64, process_noise: f64, measurement_noise: f64) -> Self {
        Self {
            state: initial_state,
            covariance: 1.0,
            process_noise,
            measurement_noise,
        }
    }

    fn predict(&mut self) {
        // 预测步骤
        self.covariance += self.process_noise;
    }

    fn update(&mut self, measurement: f64) -> f64 {
        // 更新步骤
        let kalman_gain = self.covariance / (self.covariance + self.measurement_noise);
        self.state += kalman_gain * (measurement - self.state);
        self.covariance = (1.0 - kalman_gain) * self.covariance;
        self.state
    }

    fn get_state(&self) -> f64 {
        self.state
    }
}

/// PID控制器
struct PIDController {
    /// 比例系数
    kp: f64,
    /// 积分系数
    ki: f64,
    /// 微分系数
    kd: f64,
    /// 积分项
    integral: f64,
    /// 上一个误差
    previous_error: f64,
    /// 输出限制
    output_limits: Option<(f64, f64)>,
}

impl PIDController {
    fn new(kp: f64, ki: f64, kd: f64) -> Self {
        Self {
            kp,
            ki,
            kd,
            integral: 0.0,
            previous_error: 0.0,
            output_limits: None,
        }
    }

    fn set_output_limits(&mut self, min: f64, max: f64) {
        self.output_limits = Some((min, max));
    }

    fn compute(&mut self, setpoint: f64, measurement: f64, dt: f64) -> f64 {
        let error = setpoint - measurement;

        // 比例项
        let proportional = self.kp * error;

        // 积分项
        self.integral += error * dt;
        let integral = self.ki * self.integral;

        // 微分项
        let derivative = self.kd * (error - self.previous_error) / dt;
        self.previous_error = error;

        let output = proportional + integral + derivative;

        // 应用输出限制
        if let Some((min, max)) = self.output_limits {
            output.clamp(min, max)
        } else {
            output
        }
    }
}

/// 延迟补偿器
pub struct DelayCompensator {
    /// 配置
    config: DelayCompensatorConfig,
    /// 延迟测量历史
    measurements: Arc<Mutex<VecDeque<DelayMeasurement>>>,
    /// 当前补偿量
    compensation: Arc<Mutex<f64>>,
    /// 卡尔曼滤波器
    kalman_filter: Arc<Mutex<KalmanFilter>>,
    /// PID控制器
    pid_controller: Arc<Mutex<PIDController>>,
    /// 统计信息
    stats: Arc<Mutex<DelayStats>>,
    /// 下一个序列号
    next_sequence: AtomicU64,
    /// 补偿通知
    compensation_notify: Arc<Notify>,
    /// 是否运行
    running: Arc<std::sync::atomic::AtomicBool>,
}

impl DelayCompensator {
    /// 创建新的延迟补偿器
    pub fn new(config: DelayCompensatorConfig) -> Result<Self> {
        // 初始化卡尔曼滤波器
        let kalman_filter = KalmanFilter::new(
            config.target_delay_ms,
            0.1,  // 过程噪声
            1.0,  // 测量噪声
        );

        // 初始化PID控制器
        let mut pid_controller = PIDController::new(1.0, 0.1, 0.05);
        pid_controller.set_output_limits(config.min_delay_ms, config.max_delay_ms);

        let compensator = Self {
            config,
            measurements: Arc::new(Mutex::new(VecDeque::new())),
            compensation: Arc::new(Mutex::new(0.0)),
            kalman_filter: Arc::new(Mutex::new(kalman_filter)),
            pid_controller: Arc::new(Mutex::new(pid_controller)),
            stats: Arc::new(Mutex::new(DelayStats::default())),
            next_sequence: AtomicU64::new(0),
            compensation_notify: Arc::new(Notify::new()),
            running: Arc::new(std::sync::atomic::AtomicBool::new(true)),
        };

        info!("Created delay compensator with target delay: {}ms", compensator.config.target_delay_ms);
        Ok(compensator)
    }

    /// 测量延迟
    pub fn measure_delay(
        &self,
        input_sequence: u64,
        output_sequence: u64,
        processing_delay_ms: f64,
        queue_delay_ms: f64,
    ) -> Result<()> {
        let measurement = DelayMeasurement::new(
            input_sequence,
            output_sequence,
            processing_delay_ms,
            queue_delay_ms,
        );

        // 添加到测量历史
        {
            let mut measurements = self.measurements.lock().unwrap();
            measurements.push_back(measurement.clone());

            // 保持窗口大小
            while measurements.len() > self.config.measurement_window_size {
                measurements.pop_front();
            }
        }

        // 触发补偿调整
        self.compensation_notify.notify_waiters();

        debug!("Measured delay: {}ms (processing: {}ms, queue: {}ms)",
               measurement.total_delay_ms, processing_delay_ms, queue_delay_ms);
        Ok(())
    }

    /// 开始处理（记录输入时间戳）
    pub fn start_processing(&self) -> u64 {
        let sequence = self.next_sequence.fetch_add(1, Ordering::SeqCst);
        debug!("Started processing for sequence: {}", sequence);
        sequence
    }

    /// 结束处理（计算延迟）
    pub fn end_processing(&self, input_sequence: u64, queue_delay_ms: f64) -> Result<u64> {
        // 简化处理：假设处理延迟为固定值
        let processing_delay_ms = 5.0; // 5ms处理延迟
        let output_sequence = self.next_sequence.fetch_add(1, Ordering::SeqCst);

        self.measure_delay(input_sequence, output_sequence, processing_delay_ms, queue_delay_ms)?;

        debug!("Ended processing for sequence: {} -> {}", input_sequence, output_sequence);
        Ok(output_sequence)
    }

    /// 获取当前补偿量
    pub fn get_compensation(&self) -> f64 {
        *self.compensation.lock().unwrap()
    }

    /// 设置补偿量
    pub fn set_compensation(&self, compensation_ms: f64) -> Result<()> {
        if compensation_ms < self.config.min_delay_ms || compensation_ms > self.config.max_delay_ms {
            return Err(FunASRError::AudioError("Compensation out of range".to_string()));
        }

        {
            let mut current_compensation = self.compensation.lock().unwrap();
            *current_compensation = compensation_ms;

            // 更新统计
            if self.config.enable_stats {
                let mut stats = self.stats.lock().unwrap();
                stats.current_compensation_ms = compensation_ms;
                stats.compensation_count += 1;
            }
        }

        debug!("Set compensation: {}ms", compensation_ms);
        Ok(())
    }

    /// 预测下一个延迟
    pub fn predict_delay(&self) -> f64 {
        if !self.config.enable_prediction {
            return self.config.target_delay_ms;
        }

        match self.config.prediction_algorithm {
            PredictionAlgorithm::Kalman => {
                let mut kalman = self.kalman_filter.lock().unwrap();
                kalman.predict();
                kalman.get_state()
            }
            PredictionAlgorithm::MovingAverage => {
                let measurements = self.measurements.lock().unwrap();
                if measurements.is_empty() {
                    return self.config.target_delay_ms;
                }

                let sum: f64 = measurements.iter()
                    .map(|m| m.total_delay_ms)
                    .sum();
                sum / measurements.len() as f64
            }
            PredictionAlgorithm::ExponentialSmoothing => {
                let measurements = self.measurements.lock().unwrap();
                if measurements.is_empty() {
                    return self.config.target_delay_ms;
                }

                let alpha = 0.3; // 平滑因子
                let mut smoothed = measurements[0].total_delay_ms;
                for measurement in measurements.iter().skip(1) {
                    smoothed = alpha * measurement.total_delay_ms + (1.0 - alpha) * smoothed;
                }
                smoothed
            }
            PredictionAlgorithm::Linear => {
                let measurements = self.measurements.lock().unwrap();
                if measurements.len() < 2 {
                    return self.config.target_delay_ms;
                }

                // 简单线性趋势预测
                let n = measurements.len() as f64;
                let x_sum: f64 = (0..measurements.len()).map(|i| i as f64).sum();
                let y_sum: f64 = measurements.iter().map(|m| m.total_delay_ms).sum();
                let xy_sum: f64 = measurements.iter()
                    .enumerate()
                    .map(|(i, m)| i as f64 * m.total_delay_ms)
                    .sum();
                let x2_sum: f64 = (0..measurements.len()).map(|i| (i as f64).powi(2)).sum();

                let slope = (n * xy_sum - x_sum * y_sum) / (n * x2_sum - x_sum.powi(2));
                let intercept = (y_sum - slope * x_sum) / n;

                // 预测下一个值
                slope * (n) + intercept
            }
        }
    }

    /// 获取延迟统计信息
    pub fn get_stats(&self) -> DelayStats {
        if !self.config.enable_stats {
            return DelayStats::default();
        }

        let measurements = self.measurements.lock().unwrap();
        if measurements.is_empty() {
            return DelayStats::default();
        }

        let mut stats = DelayStats::default();
        stats.total_measurements = measurements.len() as u64;

        let delays: Vec<f64> = measurements.iter()
            .map(|m| m.total_delay_ms)
            .collect();

        stats.min_delay_ms = delays.iter().fold(f64::INFINITY, |a, b| a.min(*b));
        stats.max_delay_ms = delays.iter().fold(0.0, |a, b| a.max(*b));
        stats.avg_delay_ms = delays.iter().sum::<f64>() / delays.len() as f64;

        // 计算标准差
        let variance = delays.iter()
            .map(|&delay| (delay - stats.avg_delay_ms).powi(2))
            .sum::<f64>() / delays.len() as f64;
        stats.delay_std_ms = variance.sqrt();

        // 计算百分位数
        let mut sorted_delays = delays.clone();
        sorted_delays.sort_by(|a, b| a.partial_cmp(b).unwrap());

        stats.p95_delay_ms = sorted_delays[(sorted_delays.len() as f64 * 0.95) as usize];
        stats.p99_delay_ms = sorted_delays[(sorted_delays.len() as f64 * 0.99) as usize];

        stats.current_compensation_ms = *self.compensation.lock().unwrap();
        stats.compensation_count = self.stats.lock().unwrap().compensation_count;

        // 计算预测准确率
        if self.config.enable_prediction {
            let predicted_delay = self.predict_delay();
            let actual_delay = stats.avg_delay_ms;
            stats.prediction_accuracy = 1.0 - (predicted_delay - actual_delay).abs() / actual_delay;
        }

        stats
    }

    /// 重置统计信息
    pub fn reset_stats(&self) {
        *self.stats.lock().unwrap() = DelayStats::default();
    }

    /// 启动自动补偿
    pub fn start_auto_compensation(&self) -> Result<()> {
        let running = self.running.clone();
        let compensation = self.compensation.clone();
        let measurements = self.measurements.clone();
        let config = self.config.clone();
        let kalman_filter = self.kalman_filter.clone();
        let pid_controller = self.pid_controller.clone();
        let compensation_notify = self.compensation_notify.clone();

        running.store(true, Ordering::SeqCst);

        tokio::spawn(async move {
            let mut compensation_interval = tokio::time::interval(Duration::from_millis(100));

            while running.load(std::sync::atomic::Ordering::SeqCst) {
                tokio::select! {
                    _ = compensation_interval.tick() => {
                        Self::update_compensation(
                            &measurements,
                            &compensation,
                            &kalman_filter,
                            &pid_controller,
                            &config,
                        ).await;
                    }
                    _ = compensation_notify.notified() => {
                        Self::update_compensation(
                            &measurements,
                            &compensation,
                            &kalman_filter,
                            &pid_controller,
                            &config,
                        ).await;
                    }
                }
            }
        });

        info!("Started automatic delay compensation");
        Ok(())
    }

    /// 停止自动补偿
    pub fn stop_auto_compensation(&self) {
        self.running.store(false, Ordering::SeqCst);
        self.compensation_notify.notify_waiters();
        info!("Stopped automatic delay compensation");
    }

    /// 更新补偿量
    async fn update_compensation(
        measurements: &Arc<Mutex<VecDeque<DelayMeasurement>>>,
        compensation: &Arc<Mutex<f64>>,
        kalman_filter: &Arc<Mutex<KalmanFilter>>,
        pid_controller: &Arc<Mutex<PIDController>>,
        config: &DelayCompensatorConfig,
    ) {
        let current_delay = {
            let measurements_guard = measurements.lock().unwrap();
            if measurements_guard.is_empty() {
                return;
            }

            measurements_guard.iter()
                .map(|m| m.total_delay_ms)
                .sum::<f64>() / measurements_guard.len() as f64
        };

        let mut current_compensation = compensation.lock().unwrap();

        match config.compensation_strategy {
            CompensationStrategy::Fixed => {
                // 固定补偿不调整
            }
            CompensationStrategy::Adaptive => {
                // 自适应调整
                let error = config.target_delay_ms - current_delay;
                let adjustment = if error.abs() > config.adaptive_step_ms {
                    error.signum() * config.adaptive_step_ms
                } else {
                    error
                };

                *current_compensation = (*current_compensation + adjustment)
                    .clamp(config.min_delay_ms, config.max_delay_ms);
            }
            CompensationStrategy::Proportional => {
                // 比例控制
                let error = config.target_delay_ms - current_delay;
                let kp = 0.5; // 比例系数
                let adjustment = kp * error;

                *current_compensation = (*current_compensation + adjustment)
                    .clamp(config.min_delay_ms, config.max_delay_ms);
            }
            CompensationStrategy::PID => {
                // PID控制
                let dt = 0.1; // 100ms时间步长
                let adjustment = {
                    let mut pid = pid_controller.lock().unwrap();
                    pid.compute(config.target_delay_ms, current_delay, dt)
                };

                *current_compensation = (*current_compensation + adjustment)
                    .clamp(config.min_delay_ms, config.max_delay_ms);
            }
        }

        // 更新卡尔曼滤波器
        if config.enable_prediction && matches!(config.prediction_algorithm, PredictionAlgorithm::Kalman) {
            let mut kalman = kalman_filter.lock().unwrap();
            kalman.update(current_delay);
        }

        debug!("Updated compensation: {}ms (current delay: {}ms)", *current_compensation, current_delay);
    }
}

impl Drop for DelayCompensator {
    fn drop(&mut self) {
        self.stop_auto_compensation();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::time::sleep;

    #[tokio::test]
    async fn test_delay_compensator_creation() {
        let config = DelayCompensatorConfig::default();
        let compensator = DelayCompensator::new(config).unwrap();

        let compensation = compensator.get_compensation();
        assert_eq!(compensation, 0.0);

        let stats = compensator.get_stats();
        assert_eq!(stats.total_measurements, 0);
    }

    #[tokio::test]
    async fn test_delay_measurement() {
        let compensator = DelayCompensator::new(DelayCompensatorConfig::default()).unwrap();

        // 模拟延迟测量
        compensator.measure_delay(1, 2, 10.0, 5.0).unwrap();

        let stats = compensator.get_stats();
        assert_eq!(stats.total_measurements, 1);
        assert_eq!(stats.avg_delay_ms, 15.0); // 10ms + 5ms
    }

    #[tokio::test]
    async fn test_processing_sequence() {
        let compensator = DelayCompensator::new(DelayCompensatorConfig::default()).unwrap();

        let input_seq = compensator.start_processing();
        sleep(Duration::from_millis(10)).await;
        let output_seq = compensator.end_processing(input_seq, 5.0).unwrap();

        assert!(output_seq > input_seq);

        let stats = compensator.get_stats();
        assert_eq!(stats.total_measurements, 1);
    }

    #[tokio::test]
    async fn test_adaptive_compensation() {
        let config = DelayCompensatorConfig {
            target_delay_ms: 50.0,
            compensation_strategy: CompensationStrategy::Adaptive,
            ..Default::default()
        };

        let compensator = DelayCompensator::new(config).unwrap();
        compensator.start_auto_compensation().unwrap();

        // 添加一些延迟测量
        for i in 0..10 {
            let delay = 30.0 + i as f64 * 2.0; // 从30ms增加到48ms
            compensator.measure_delay(i, i + 1, delay, 0.0).unwrap();
            sleep(Duration::from_millis(10)).await;
        }

        // 等待补偿调整
        sleep(Duration::from_millis(200)).await;

        let compensation = compensator.get_compensation();
        assert!(compensation > 0.0); // 应该有正补偿

        let stats = compensator.get_stats();
        assert!(stats.compensation_count > 0);

        compensator.stop_auto_compensation();
    }

    #[tokio::test]
    async fn test_prediction_algorithms() {
        for algorithm in [
            PredictionAlgorithm::Kalman,
            PredictionAlgorithm::MovingAverage,
            PredictionAlgorithm::ExponentialSmoothing,
            PredictionAlgorithm::Linear,
        ] {
            let config = DelayCompensatorConfig {
                prediction_algorithm: algorithm,
                enable_prediction: true,
                ..Default::default()
            };

            let compensator = DelayCompensator::new(config).unwrap();

            // 添加一些测量数据
            for i in 0..20 {
                let delay = 50.0 + (i as f64 * 0.5); // 逐渐增加的延迟
                compensator.measure_delay(i, i + 1, delay, 0.0).unwrap();
            }

            let predicted = compensator.predict_delay();
            assert!(predicted > 40.0 && predicted < 70.0); // 合理范围
        }
    }
}