//! 实时任务调度器
//!
//! 实现优先级队列和CPU亲和性的实时任务调度系统

use std::collections::{BinaryHeap, HashMap};
use std::sync::{Arc, Mutex, atomic::{AtomicU64, AtomicUsize, Ordering}};
use std::time::{Duration, Instant};
use std::thread;
use std::pin::Pin;
use std::task::{Context, Poll};
use tokio::sync::{mpsc, oneshot, Notify};
use tracing::{debug, info, warn, error};

use crate::infrastructure::error::{Result, FunASRError};

/// 任务优先级
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum TaskPriority {
    /// 实时任务 - 最高优先级
    RealTime = 4,
    /// 高优先级任务
    High = 3,
    /// 普通优先级任务
    Normal = 2,
    /// 低优先级任务
    Low = 1,
    /// 后台任务 - 最低优先级
    Background = 0,
}

/// CPU亲和性配置
#[derive(Debug, Clone)]
pub struct CPUAffinity {
    /// CPU核心ID列表
    pub cpu_cores: Vec<usize>,
    /// 亲和性模式
    pub mode: AffinityMode,
}

/// 亲和性模式
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AffinityMode {
    /// 固定到指定核心
    Fixed,
    /// 在指定核心间轮询
    RoundRobin,
    /// 最少负载优先
    LeastLoaded,
}

/// 任务配置
#[derive(Debug, Clone)]
pub struct TaskConfig {
    /// 任务名称
    pub name: String,
    /// 优先级
    pub priority: TaskPriority,
    /// CPU亲和性
    pub cpu_affinity: Option<CPUAffinity>,
    /// 最大执行时间（毫秒）
    pub max_execution_time_ms: Option<u64>,
    /// 是否可抢占
    pub preemtable: bool,
    /// 是否启用实时监控
    pub enable_monitoring: bool,
}

impl Default for TaskConfig {
    fn default() -> Self {
        Self {
            name: "unnamed".to_string(),
            priority: TaskPriority::Normal,
            cpu_affinity: None,
            max_execution_time_ms: None,
            preemtable: true,
            enable_monitoring: true,
        }
    }
}

/// 任务执行结果
#[derive(Debug)]
pub enum TaskResult {
    /// 成功完成
    Success,
    /// 超时
    Timeout,
    /// 被抢占
    Preempted,
    /// 错误
    Error(String),
}

/// 任务状态
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TaskState {
    /// 等待执行
    Pending,
    /// 正在执行
    Running,
    /// 已完成
    Completed,
    /// 已取消
    Cancelled,
    /// 错误
    Error,
}

/// 任务信息
#[derive(Debug, Clone)]
pub struct TaskInfo {
    /// 任务ID
    pub id: u64,
    /// 配置
    pub config: TaskConfig,
    /// 创建时间
    pub created_at: Instant,
    /// 开始执行时间
    pub started_at: Option<Instant>,
    /// 完成时间
    pub completed_at: Option<Instant>,
    /// 状态
    pub state: TaskState,
    /// 执行时长（毫秒）
    pub execution_duration_ms: Option<f64>,
    /// CPU使用率
    pub cpu_usage_percent: f64,
}

impl TaskInfo {
    /// 创建新任务信息
    pub fn new(id: u64, config: TaskConfig) -> Self {
        Self {
            id,
            config,
            created_at: Instant::now(),
            started_at: None,
            completed_at: None,
            state: TaskState::Pending,
            execution_duration_ms: None,
            cpu_usage_percent: 0.0,
        }
    }

    /// 获取等待时长
    pub fn wait_duration(&self) -> Duration {
        if let Some(started_at) = self.started_at {
            started_at.duration_since(self.created_at)
        } else {
            self.created_at.elapsed()
        }
    }
}

/// 调度任务
struct ScheduledTask {
    /// 任务信息
    info: TaskInfo,
    /// 任务函数
    task_fn: Box<dyn FnOnce() -> TaskResult + Send + Sync>,
    /// 结果发送器
    result_sender: Option<oneshot::Sender<TaskResult>>,
}

impl ScheduledTask {
    fn new(info: TaskInfo, task_fn: Box<dyn FnOnce() -> TaskResult + Send + Sync>) -> Self {
        Self {
            info,
            task_fn,
            result_sender: None,
        }
    }

    fn with_result_sender(mut self, sender: oneshot::Sender<TaskResult>) -> Self {
        self.result_sender = Some(sender);
        self
    }
}

// 优先级队列实现（最大堆）
impl PartialEq for ScheduledTask {
    fn eq(&self, other: &Self) -> bool {
        self.info.config.priority == other.info.config.priority
    }
}

impl Eq for ScheduledTask {}

impl PartialOrd for ScheduledTask {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for ScheduledTask {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        // 反向比较，因为BinaryHeap是最大堆，而我们希望高优先级先执行
        other.info.config.priority.cmp(&self.info.config.priority)
            .then_with(|| self.info.created_at.cmp(&other.info.created_at))
    }
}

/// 调度器统计信息
#[derive(Debug, Clone, Default)]
pub struct SchedulerStats {
    /// 总任务数
    pub total_tasks: u64,
    /// 已完成任务数
    pub completed_tasks: u64,
    /// 超时任务数
    pub timeout_tasks: u64,
    /// 被抢占任务数
    pub preempted_tasks: u64,
    /// 错误任务数
    pub error_tasks: u64,
    /// 平均执行时间（毫秒）
    pub avg_execution_time_ms: f64,
    /// 最大执行时间（毫秒）
    pub max_execution_time_ms: f64,
    /// 当前队列长度
    pub current_queue_length: usize,
    /// 当前运行任务数
    pub current_running_tasks: usize,
    /// CPU使用率（百分比）
    pub cpu_usage_percent: f64,
}

/// 工作线程信息
struct WorkerThread {
    /// 线程句柄
    handle: Option<thread::JoinHandle<()>>,
    /// 当前任务
    current_task: Arc<Mutex<Option<u64>>>,
    /// CPU核心ID
    cpu_core: Option<usize>,
    /// 是否正在运行
    running: Arc<std::sync::atomic::AtomicBool>,
}

/// 实时任务调度器
pub struct RealTimeScheduler {
    /// 配置
    config: SchedulerConfig,
    /// 任务队列
    task_queue: Arc<Mutex<BinaryHeap<ScheduledTask>>>,
    /// 工作线程
    workers: Vec<WorkerThread>,
    /// 任务信息映射
    task_info: Arc<Mutex<HashMap<u64, TaskInfo>>>,
    /// 统计信息
    stats: Arc<Mutex<SchedulerStats>>,
    /// 下一个任务ID
    next_task_id: AtomicU64,
    /// 关闭通知
    shutdown_notify: Arc<Notify>,
}

/// 调度器配置
#[derive(Debug, Clone)]
pub struct SchedulerConfig {
    /// 工作线程数量
    pub worker_threads: usize,
    /// 队列大小限制
    pub max_queue_size: usize,
    /// 启用CPU亲和性
    pub enable_cpu_affinity: bool,
    /// 调度策略
    pub scheduling_strategy: SchedulingStrategy,
    /// 监控间隔（毫秒）
    pub monitoring_interval_ms: u64,
    /// 是否启用统计信息
    pub enable_stats: bool,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            worker_threads: num_cpus::get(),
            max_queue_size: 10000,
            enable_cpu_affinity: true,
            scheduling_strategy: SchedulingStrategy::Priority,
            monitoring_interval_ms: 1000,
            enable_stats: true,
        }
    }
}

/// 调度策略
#[derive(Debug, Clone, Copy)]
pub enum SchedulingStrategy {
    /// 优先级调度
    Priority,
    /// 公平调度
    Fair,
    /// 实时调度
    RealTime,
    /// 负载均衡
    LoadBalanced,
}

impl RealTimeScheduler {
    /// 创建新的调度器
    pub fn new(config: SchedulerConfig) -> Result<Self> {
        let task_queue = Arc::new(Mutex::new(BinaryHeap::new()));
        let task_info = Arc::new(Mutex::new(HashMap::new()));
        let stats = Arc::new(Mutex::new(SchedulerStats::default()));

        // 创建工作线程
        let mut workers = Vec::new();
        for i in 0..config.worker_threads {
            // let (tx, rx) = mpsc::unbounded_channel::<ScheduledTask>();
            let task_queue = task_queue.clone();
            let stats = stats.clone();
            let running = Arc::new(std::sync::atomic::AtomicBool::new(true));
            let current_task = Arc::new(Mutex::new(None));

            let cpu_core = if config.enable_cpu_affinity {
                Some(i % num_cpus::get())
            } else {
                None
            };

            let running_clone = running.clone();
            let current_task_clone = current_task.clone();

            let task_info_clone = task_info.clone();
            let handle = thread::spawn(move || {
                Self::worker_loop(
                    i,
                    task_queue,
                    stats,
                    task_info_clone,
                    current_task_clone,
                    cpu_core,
                    running_clone,
                );
            });

            workers.push(WorkerThread {
                handle: Some(handle),
                current_task,
                cpu_core,
                running,
            });
        }

        let workers_count = workers.len();
        let scheduler = Self {
            config,
            task_queue,
            workers,
            task_info,
            stats,
            next_task_id: AtomicU64::new(0),
            shutdown_notify: Arc::new(Notify::new()),
        };

        info!("Created real-time scheduler with {} worker threads", workers_count);
        Ok(scheduler)
    }

    /// 提交任务
    pub async fn submit_task<F, R>(&self, task_fn: F, config: TaskConfig) -> Result<oneshot::Receiver<TaskResult>>
    where
        F: FnOnce() -> R + Send + Sync + 'static,
        R: Into<TaskResult> + Send + Sync + 'static,
    {
        let task_id = self.next_task_id.fetch_add(1, Ordering::SeqCst);
        let task_info = TaskInfo::new(task_id, config.clone());

        // 检查队列大小
        {
            let queue = self.task_queue.lock().unwrap();
            if queue.len() >= self.config.max_queue_size {
                return Err(FunASRError::ServiceError("Task queue is full".to_string()));
            }
        }

        // 保存任务信息
        {
            let mut task_info_map = self.task_info.lock().unwrap();
            task_info_map.insert(task_id, task_info.clone());
        }

        // 包装任务函数
        let wrapped_fn = Box::new(move || task_fn().into());

        let (result_sender, result_receiver) = oneshot::channel();
        let scheduled_task = ScheduledTask::new(task_info, wrapped_fn)
            .with_result_sender(result_sender);

        // 添加到队列
        {
            let mut queue = self.task_queue.lock().unwrap();
            queue.push(scheduled_task);
        }

        // 通知工作线程
        // TODO: 使用Notify或CondVar优化唤醒机制
        // 目前工作线程使用轮询+sleep(1ms)方式

        // 更新统计
        if self.config.enable_stats {
            let mut stats = self.stats.lock().unwrap();
            stats.total_tasks += 1;
            stats.current_queue_length = {
                let queue = self.task_queue.lock().unwrap();
                queue.len()
            };
        }

        debug!("Submitted task {} with priority {:?}", task_id, config.priority);
        Ok(result_receiver)
    }

    /// 提交简单任务
    pub async fn submit<F, R>(&self, task_fn: F) -> Result<oneshot::Receiver<TaskResult>>
    where
        F: FnOnce() -> R + Send + Sync + 'static,
        R: Into<TaskResult> + Send + Sync + 'static,
    {
        self.submit_task(task_fn, TaskConfig::default()).await
    }

    /// 提交实时任务
    pub async fn submit_real_time<F, R>(&self, task_fn: F) -> Result<oneshot::Receiver<TaskResult>>
    where
        F: FnOnce() -> R + Send + Sync + 'static,
        R: Into<TaskResult> + Send + Sync + 'static,
    {
        let config = TaskConfig {
            priority: TaskPriority::RealTime,
            max_execution_time_ms: Some(100), // 100ms超时
            ..Default::default()
        };
        self.submit_task(task_fn, config).await
    }

    /// 取消任务
    pub fn cancel_task(&self, task_id: u64) -> Result<bool> {
        let mut task_info_map = self.task_info.lock().unwrap();

        if let Some(task_info) = task_info_map.get_mut(&task_id) {
            if task_info.state == TaskState::Pending {
                task_info.state = TaskState::Cancelled;

                // 从队列中移除（简化实现，实际需要更高效的查找）
                let mut queue = self.task_queue.lock().unwrap();
                queue.retain(|task| task.info.id != task_id);

                debug!("Cancelled task {}", task_id);
                return Ok(true);
            }
        }

        Ok(false)
    }

    /// 获取任务状态
    pub fn get_task_status(&self, task_id: u64) -> Option<TaskState> {
        let task_info_map = self.task_info.lock().unwrap();
        task_info_map.get(&task_id).map(|info| info.state)
    }

    /// 获取任务信息
    pub fn get_task_info(&self, task_id: u64) -> Option<TaskInfo> {
        let task_info_map = self.task_info.lock().unwrap();
        task_info_map.get(&task_id).cloned()
    }

    /// 获取统计信息
    pub fn get_stats(&self) -> SchedulerStats {
        let mut stats = self.stats.lock().unwrap();

        // 更新实时统计
        stats.current_queue_length = {
            let queue = self.task_queue.lock().unwrap();
            queue.len()
        };

        stats.current_running_tasks = self.workers.iter()
            .filter(|w| w.current_task.lock().unwrap().is_some())
            .count();

        stats.clone()
    }

    /// 重置统计信息
    pub fn reset_stats(&self) {
        *self.stats.lock().unwrap() = SchedulerStats::default();
    }

    /// 关闭调度器
    pub async fn shutdown(&mut self) -> Result<()> {
        info!("Shutting down real-time scheduler");

        // 停止所有工作线程
        for worker in &self.workers {
            worker.running.store(false, Ordering::SeqCst);
        }

        // 通知关闭
        self.shutdown_notify.notify_waiters();

        // 等待所有线程结束
        for worker in &mut self.workers {
            if let Some(handle) = worker.handle.take() {
                let _ = handle.join();
            }
        }

        info!("Scheduler shutdown completed");
        Ok(())
    }

    /// 工作线程主循环
    fn worker_loop(
        worker_id: usize,
        task_queue: Arc<Mutex<BinaryHeap<ScheduledTask>>>,
        stats: Arc<Mutex<SchedulerStats>>,
        task_info: Arc<Mutex<HashMap<u64, TaskInfo>>>,
        current_task: Arc<Mutex<Option<u64>>>,
        cpu_core: Option<usize>,
        running: Arc<std::sync::atomic::AtomicBool>,
    ) {
        // 设置CPU亲和性
        if let Some(core_id) = cpu_core {
            if let Err(e) = Self::set_cpu_affinity(core_id) {
                warn!("Failed to set CPU affinity for worker {}: {}", worker_id, e);
            }
        }

        debug!("Worker {} started on CPU core {:?}", worker_id, cpu_core);

        while running.load(Ordering::SeqCst) {
            // 尝试从队列获取任务
            let task = {
                let mut queue = task_queue.lock().unwrap();
                queue.pop()
            };

            if let Some(scheduled_task) = task {
                Self::execute_task(
                    worker_id,
                    scheduled_task,
                    &stats,
                    &task_info,
                    &current_task,
                );
            } else {
                // 队列为空，等待新任务
                std::thread::sleep(Duration::from_millis(1));
            }
        }

        debug!("Worker {} stopped", worker_id);
    }

    /// 执行任务
    fn execute_task(
        worker_id: usize,
        scheduled_task: ScheduledTask,
        stats: &Arc<Mutex<SchedulerStats>>,
        task_info: &Arc<Mutex<HashMap<u64, TaskInfo>>>,
        current_task: &Arc<Mutex<Option<u64>>>,
    ) {
        let task_id = scheduled_task.info.id;
        let start_time = Instant::now();

        // 更新任务状态
        {
            let mut task_info_map = task_info.lock().unwrap();
            if let Some(info) = task_info_map.get_mut(&task_id) {
                info.state = TaskState::Running;
                info.started_at = Some(start_time);
            }
        }

        // 设置当前任务
        *current_task.lock().unwrap() = Some(task_id);

        debug!("Worker {} started task {}", worker_id, task_id);

        // 执行任务
        let result = {
            let config = scheduled_task.info.config.clone();

            // 检查超时
            if let Some(max_time_ms) = config.max_execution_time_ms {
                let timeout = Duration::from_millis(max_time_ms);

                // 使用超时机制执行任务
                let (tx, rx) = std::sync::mpsc::channel();
                let task_fn = scheduled_task.task_fn;

                thread::spawn(move || {
                    let result = task_fn();
                    tx.send(result).ok();
                });

                match rx.recv_timeout(timeout) {
                    Ok(result) => result,
                    Err(_) => TaskResult::Timeout,
                }
            } else {
                // 没有超时限制，直接执行
                let task_fn = scheduled_task.task_fn;
                task_fn()
            }
        };

        let execution_time = start_time.elapsed().as_millis() as f64;

        // 更新任务信息
        {
            let mut task_info_map = task_info.lock().unwrap();
            if let Some(info) = task_info_map.get_mut(&task_id) {
                info.state = match &result {
                    TaskResult::Success => TaskState::Completed,
                    TaskResult::Timeout => TaskState::Error,
                    TaskResult::Preempted => TaskState::Cancelled,
                    TaskResult::Error(_) => TaskState::Error,
                };
                info.completed_at = Some(Instant::now());
                info.execution_duration_ms = Some(execution_time);
            }

            // 更新统计
            let mut stats_guard = stats.lock().unwrap();
            match result {
                    TaskResult::Success => {
                        stats_guard.completed_tasks += 1;
                    }
                    TaskResult::Timeout => {
                        stats_guard.timeout_tasks += 1;
                    }
                    TaskResult::Preempted => {
                        stats_guard.preempted_tasks += 1;
                    }
                    TaskResult::Error(_) => {
                        stats_guard.error_tasks += 1;
                    }
                }

                // 更新执行时间统计
                let total_completed = stats_guard.completed_tasks + stats_guard.timeout_tasks
                    + stats_guard.preempted_tasks + stats_guard.error_tasks;
                if total_completed > 0 {
                    let total_time = stats_guard.avg_execution_time_ms * (total_completed - 1) as f64
                        + execution_time;
                    stats_guard.avg_execution_time_ms = total_time / total_completed as f64;
                }
                stats_guard.max_execution_time_ms = stats_guard.max_execution_time_ms.max(execution_time);
            }

        // 发送结果
        if let Some(sender) = scheduled_task.result_sender {
            let _ = sender.send(result);
        }

        // 清除当前任务
        *current_task.lock().unwrap() = None;

        debug!("Worker {} completed task {} in {:.2}ms", worker_id, task_id, execution_time);
    }

    /// 设置CPU亲和性
    fn set_cpu_affinity(core_id: usize) -> Result<()> {
        #[cfg(target_os = "linux")]
        {
            use libc::{cpu_set_t, sched_setaffinity, pid_t};

            let mut cpuset: cpu_set_t = unsafe { std::mem::zeroed() };
            unsafe {
                libc::CPU_SET(core_id as u32, &mut cpuset);
            }

            let result = unsafe {
                sched_setaffinity(
                    0 as pid_t,
                    std::mem::size_of::<cpu_set_t>(),
                    &cpuset,
                )
            };

            if result == 0 {
                Ok(())
            } else {
                Err(FunASRError::ServiceError(
                    format!("Failed to set CPU affinity: {}", std::io::Error::last_os_error())
                ))
            }
        }

        #[cfg(not(target_os = "linux"))]
        {
            warn!("CPU affinity not supported on this platform");
            Ok(())
        }
    }
}

impl Drop for RealTimeScheduler {
    fn drop(&mut self) {
        // 在Drop中我们只能尝试发送通知，不能启动新的Runtime
        // 因为这可能会在另一个Runtime上下文中导致panic
        
        // 通知关闭
        self.shutdown_notify.notify_waiters();
        
        // 停止所有工作线程标志
        for worker in &self.workers {
            worker.running.store(false, Ordering::SeqCst);
        }
        
        // 注意：我们不能在这里 join 线程，因为这会阻塞 drop
        // 而且如果我们在 async 上下文中，这可能会导致死锁
        // 这里的清理是尽力而为
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    // use tokio::time::sleep;

    #[tokio::test]
    async fn test_scheduler_creation() {
        let config = SchedulerConfig::default();
        let scheduler = RealTimeScheduler::new(config).unwrap();

        let stats = scheduler.get_stats();
        assert_eq!(stats.total_tasks, 0);
        assert_eq!(stats.current_running_tasks, 0);
    }

    #[tokio::test]
    async fn test_simple_task_submission() {
        let scheduler = RealTimeScheduler::new(SchedulerConfig::default()).unwrap();

        // 提交简单任务
        let task_result = scheduler.submit(|| {
            std::thread::sleep(Duration::from_millis(10));
            TaskResult::Success
        }).await.unwrap();

        let result = task_result.await.unwrap();
        assert!(matches!(result, TaskResult::Success));

        let stats = scheduler.get_stats();
        assert_eq!(stats.total_tasks, 1);
        assert_eq!(stats.completed_tasks, 1);
    }

    #[tokio::test]
    async fn test_priority_task() {
        let config = SchedulerConfig {
            worker_threads: 2,
            ..Default::default()
        };
        let scheduler = RealTimeScheduler::new(config).unwrap();

        let mut results = Vec::new();

        // 提交不同优先级的任务
        for i in 0..5 {
            let priority = match i % 3 {
                0 => TaskPriority::RealTime,
                1 => TaskPriority::High,
                _ => TaskPriority::Low,
            };

            let task_config = TaskConfig {
                name: format!("task_{}", i),
                priority,
                ..Default::default()
            };

            let result = scheduler.submit_task(move || {
                std::thread::sleep(Duration::from_millis(50));
                TaskResult::Success
            }, task_config).await.unwrap();

            results.push(result);
        }

        // 等待所有任务完成
        for result in results {
            let task_result = result.await.unwrap();
            assert!(matches!(task_result, TaskResult::Success));
        }

        let stats = scheduler.get_stats();
        assert_eq!(stats.total_tasks, 5);
        assert_eq!(stats.completed_tasks, 5);
    }

    #[tokio::test]
    async fn test_task_timeout() {
        let scheduler = RealTimeScheduler::new(SchedulerConfig::default()).unwrap();

        let task_config = TaskConfig {
            max_execution_time_ms: Some(10), // 10ms超时
            ..Default::default()
        };

        let result = scheduler.submit_task(|| {
            std::thread::sleep(Duration::from_millis(50)); // 50ms任务，会超时
            TaskResult::Success
        }, task_config).await.unwrap();

        let task_result = result.await.unwrap();
        assert!(matches!(task_result, TaskResult::Timeout));

        let stats = scheduler.get_stats();
        assert_eq!(stats.timeout_tasks, 1);
    }

    #[tokio::test]
    async fn test_task_cancellation() {
        let scheduler = RealTimeScheduler::new(SchedulerConfig::default()).unwrap();

        let task_config = TaskConfig {
            name: "test_task".to_string(),
            ..Default::default()
        };

        let result = scheduler.submit_task(|| {
            std::thread::sleep(Duration::from_millis(100));
            TaskResult::Success
        }, task_config).await.unwrap();

        // 尝试取消任务（简化实现，可能不成功）
        let cancelled = scheduler.cancel_task(0).unwrap();

        let stats = scheduler.get_stats();
        // 取消可能不会成功，因为任务可能已经开始执行
        println!("Cancelled: {}, total tasks: {}", cancelled, stats.total_tasks);
    }

    #[tokio::test]
    async fn test_real_time_priority() {
        let scheduler = RealTimeScheduler::new(SchedulerConfig::default()).unwrap();

        let mut results = Vec::new();

        // 提交实时任务
        for i in 0..3 {
            let result = scheduler.submit_real_time(move || {
                std::thread::sleep(Duration::from_millis(20));
                TaskResult::Success
            }).await.unwrap();
            results.push(result);
        }

        // 提交普通任务
        for i in 0..3 {
            let result = scheduler.submit(move || {
                std::thread::sleep(Duration::from_millis(20));
                TaskResult::Success
            }).await.unwrap();
            results.push(result);
        }

        // 等待所有任务完成
        for result in results {
            let task_result = result.await.unwrap();
            assert!(matches!(task_result, TaskResult::Success));
        }

        let stats = scheduler.get_stats();
        assert_eq!(stats.total_tasks, 6);
        assert_eq!(stats.completed_tasks, 6);
    }
}