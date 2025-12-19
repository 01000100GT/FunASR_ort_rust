//! 分区调度器
//!
//! 实现智能的分区任务调度算法

use std::collections::{BinaryHeap, HashMap, HashSet};
use std::cmp::Ordering;
use std::sync::Arc;
use tokio::sync::{mpsc, Mutex, oneshot};
use tracing::{debug, info, warn, error};

use crate::core::partitioning::strategies::AudioPartition;
use crate::core::actors::{BatchActorManager, LoadBalancingStrategy};
use crate::services::{ResamplingConfig, ResamplingStrategy};
use crate::infrastructure::error::{Result, FunASRError};

/// 调度策略
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SchedulingStrategy {
    /// 先进先出
    FIFO,
    /// 最短任务优先
    ShortestFirst,
    /// 最高权重优先
    WeightedPriority,
    /// 最早截止时间优先
    EarliestDeadlineFirst,
    /// 负载均衡
    LoadBalanced,
}

/// 任务优先级
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TaskPriority {
    Low = 1,
    Normal = 2,
    High = 3,
    Critical = 4,
}

impl TaskPriority {
    /// 从权重计算优先级
    pub fn from_weight(weight: f64) -> Self {
        if weight < 0.5 {
            TaskPriority::Low
        } else if weight < 1.0 {
            TaskPriority::Normal
        } else if weight < 1.5 {
            TaskPriority::High
        } else {
            TaskPriority::Critical
        }
    }

    /// 获取优先级描述
    pub fn description(&self) -> &'static str {
        match self {
            TaskPriority::Low => "低优先级",
            TaskPriority::Normal => "普通优先级",
            TaskPriority::High => "高优先级",
            TaskPriority::Critical => "关键优先级",
        }
    }
}

/// 调度任务
#[derive(Debug, Clone)]
pub struct ScheduledTask {
    /// 任务ID
    pub id: usize,
    /// 音频分区
    pub partition: AudioPartition,
    /// 优先级
    pub priority: TaskPriority,
    /// 截止时间（毫秒）
    pub deadline_ms: Option<u64>,
    /// 估计执行时间（毫秒）
    pub estimated_duration_ms: f64,
    /// 创建时间
    pub created_at: std::time::Instant,
    /// 开始时间
    pub started_at: Option<std::time::Instant>,
    /// 响应通道
    pub response_sender: Arc<Mutex<Option<oneshot::Sender<TaskResult>>>>,
}

/// 任务结果
#[derive(Debug, Clone)]
pub struct TaskResult {
    /// 任务ID
    pub task_id: usize,
    /// 处理状态
    pub status: TaskStatus,
    /// 输出数据（成功时）
    pub output_data: Option<Arc<Vec<f32>>>,
    /// 错误信息（失败时）
    pub error: Option<String>,
    /// 实际执行时间（毫秒）
    pub actual_duration_ms: f64,
    /// 开始时间
    pub started_at: Option<std::time::Instant>,
    /// 完成时间
    pub completed_at: Option<std::time::Instant>,
}

/// 任务状态
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaskStatus {
    Pending,
    Running,
    Completed,
    Failed,
    Cancelled,
}

/// 任务比较器（用于优先级队列）
#[derive(Debug)]
struct TaskComparator {
    strategy: SchedulingStrategy,
}

impl TaskComparator {
    fn new(strategy: SchedulingStrategy) -> Self {
        Self { strategy }
    }

    fn compare(&self, a: &ScheduledTask, b: &ScheduledTask) -> Ordering {
        match self.strategy {
            SchedulingStrategy::FIFO => a.id.cmp(&b.id),

            SchedulingStrategy::ShortestFirst => {
                a.estimated_duration_ms.partial_cmp(&b.estimated_duration_ms)
                    .unwrap_or(Ordering::Equal)
            }

            SchedulingStrategy::WeightedPriority => {
                b.priority.cmp(&a.priority) // 高优先级先执行
                    .then_with(|| b.partition.weight.partial_cmp(&a.partition.weight).unwrap_or(Ordering::Equal))
            }

            SchedulingStrategy::EarliestDeadlineFirst => {
                match (a.deadline_ms, b.deadline_ms) {
                    (Some(a_deadline), Some(b_deadline)) => a_deadline.cmp(&b_deadline),
                    (Some(_), None) => Ordering::Less,
                    (None, Some(_)) => Ordering::Greater,
                    (None, None) => a.priority.cmp(&b.priority),
                }
            }

            SchedulingStrategy::LoadBalanced => {
                // 综合考虑优先级、权重和估计时间
                let a_score = self.calculate_load_balance_score(a);
                let b_score = self.calculate_load_balance_score(b);
                b_score.partial_cmp(&a_score).unwrap_or(Ordering::Equal)
            }
        }
    }

    fn calculate_load_balance_score(&self, task: &ScheduledTask) -> f64 {
        let priority_score = task.priority as u8 as f64;
        let weight_score = task.partition.weight;
        let duration_penalty = task.estimated_duration_ms / 1000.0; // 转换为秒

        priority_score + weight_score - duration_penalty * 0.1
    }
}

/// 分区调度器
pub struct PartitionScheduler {
    /// 调度策略
    strategy: SchedulingStrategy,
    /// 优先级队列
    task_queue: Arc<Mutex<BinaryHeap<ScheduledTaskWrapper>>>,
    /// 运行中的任务
    running_tasks: Arc<Mutex<HashSet<usize>>>,
    /// 任务映射（ID -> 任务）
    task_map: Arc<Mutex<HashMap<usize, ScheduledTask>>>,
    /// 统计信息
    stats: Arc<Mutex<SchedulingStats>>,
    /// 下一个任务ID
    next_task_id: Arc<Mutex<usize>>,
    /// Actor管理器
    actor_manager: Option<BatchActorManager>,
}

/// 任务包装器（用于优先级队列）
#[derive(Debug)]
struct ScheduledTaskWrapper {
    task: ScheduledTask,
    comparator: TaskComparator,
}

impl ScheduledTaskWrapper {
    fn new(task: ScheduledTask, strategy: SchedulingStrategy) -> Self {
        Self {
            task,
            comparator: TaskComparator::new(strategy),
        }
    }
}

impl PartialEq for ScheduledTaskWrapper {
    fn eq(&self, other: &Self) -> bool {
        self.comparator.compare(&self.task, &other.task) == Ordering::Equal
    }
}

impl Eq for ScheduledTaskWrapper {}

impl PartialOrd for ScheduledTaskWrapper {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for ScheduledTaskWrapper {
    fn cmp(&self, other: &Self) -> Ordering {
        self.comparator.compare(&self.task, &other.task)
    }
}

/// 调度统计信息
#[derive(Debug, Clone, Default)]
pub struct SchedulingStats {
    /// 调度的任务总数
    pub total_scheduled: u64,
    /// 完成的任务总数
    pub total_completed: u64,
    /// 失败的任务总数
    pub total_failed: u64,
    /// 平均等待时间（毫秒）
    pub avg_wait_time_ms: f64,
    /// 平均执行时间（毫秒）
    pub avg_execution_time_ms: f64,
    /// 最大等待时间（毫秒）
    pub max_wait_time_ms: f64,
    /// 任务完成率
    pub completion_rate: f64,
    /// 吞吐量（任务/秒）
    pub throughput: f64,
    /// 各优先级任务统计
    pub priority_stats: HashMap<TaskPriority, u64>,
}

impl PartitionScheduler {
    /// 创建新的分区调度器
    pub fn new(strategy: SchedulingStrategy) -> Self {
        Self {
            strategy,
            task_queue: Arc::new(Mutex::new(BinaryHeap::new())),
            running_tasks: Arc::new(Mutex::new(HashSet::new())),
            task_map: Arc::new(Mutex::new(HashMap::new())),
            stats: Arc::new(Mutex::new(SchedulingStats::default())),
            next_task_id: Arc::new(Mutex::new(0)),
            actor_manager: None,
        }
    }

    /// 设置Actor管理器
    pub fn set_actor_manager(&mut self, manager: BatchActorManager) {
        self.actor_manager = Some(manager);
    }

    /// 调度分区任务
    pub async fn schedule_partition(&mut self, partition: AudioPartition) -> Result<oneshot::Receiver<TaskResult>> {
        let task_id = {
            let mut next_id = self.next_task_id.lock().await;
            let id = *next_id;
            *next_id += 1;
            id
        };

        let priority = TaskPriority::from_weight(partition.weight);
        let deadline_ms = self.calculate_deadline(&partition, priority);

        let (sender, receiver) = oneshot::channel();

        let task = ScheduledTask {
            id: task_id,
            partition,
            priority,
            deadline_ms,
            estimated_duration_ms: 100.0, // 默认估计时间
            created_at: std::time::Instant::now(),
            started_at: None,
            response_sender: Arc::new(Mutex::new(Some(sender))),
        };

        // 将任务加入队列
        {
            let mut queue = self.task_queue.lock().await;
            let wrapper = ScheduledTaskWrapper::new(task.clone(), self.strategy);
            queue.push(wrapper);
        }

        // 更新任务映射
        {
            let mut task_map = self.task_map.lock().await;
            task_map.insert(task_id, task);
        }

        // 更新统计
        {
            use std::collections::hash_map::Entry;
            let mut stats = self.stats.lock().await;
            stats.total_scheduled += 1;
            match stats.priority_stats.entry(priority) {
                Entry::Occupied(mut entry) => {
                    *entry.get_mut() += 1;
                }
                Entry::Vacant(entry) => {
                    entry.insert(1);
                }
            }
        }

        debug!("Scheduled task {} with priority {}", task_id, priority.description());

        // 尝试执行任务
        self.try_execute_tasks().await?;

        Ok(receiver)
    }

    /// 批量调度分区
    pub async fn schedule_batch(&mut self, partitions: Vec<AudioPartition>) -> Result<Vec<oneshot::Receiver<TaskResult>>> {
        let mut receivers = Vec::new();

        for partition in partitions {
            let receiver = self.schedule_partition(partition).await?;
            receivers.push(receiver);
        }

        info!("Scheduled {} tasks in batch", receivers.len());
        Ok(receivers)
    }

    /// 尝试执行任务
    async fn try_execute_tasks(&mut self) -> Result<()> {
        let mut tasks_to_execute = Vec::new();

        // 从队列中取出任务
        {
            let mut queue = self.task_queue.lock().await;
            let mut running = self.running_tasks.lock().await;

            while let Some(mut wrapper) = queue.pop() {
                let task_id = wrapper.task.id;

                // 检查是否超过并发限制
                if running.len() >= 8 { // 默认并发限制
                    // 重新放回队列
                    queue.push(wrapper);
                    break;
                }

                running.insert(task_id);
                tasks_to_execute.push(wrapper.task);
            }
        }

        // 执行任务
        for task in tasks_to_execute {
            self.execute_task(task).await?;
        }

        Ok(())
    }

    /// 执行单个任务
    async fn execute_task(&mut self, mut task: ScheduledTask) -> Result<()> {
        let task_id = task.id;
        let started_at = std::time::Instant::now();
        task.started_at = Some(started_at);

        debug!("Executing task {}", task_id);

        // 更新任务状态为运行中
        {
            let mut task_map = self.task_map.lock().await;
            if let Some(stored_task) = task_map.get_mut(&task_id) {
                stored_task.started_at = Some(started_at);
            }
        }

        // 在后台执行任务
        let stats = self.stats.clone();
        let running_tasks = self.running_tasks.clone();

        tokio::spawn(async move {
            let result = match Self::process_partition(&task.partition) {
                Ok(output_data) => TaskResult {
                    task_id,
                    status: TaskStatus::Completed,
                    output_data: Some(Arc::new(output_data)),
                    error: None,
                    actual_duration_ms: started_at.elapsed().as_millis() as f64,
                    started_at: Some(started_at),
                    completed_at: Some(std::time::Instant::now()),
                },
                Err(e) => TaskResult {
                    task_id,
                    status: TaskStatus::Failed,
                    output_data: None,
                    error: Some(e.to_string()),
                    actual_duration_ms: started_at.elapsed().as_millis() as f64,
                    started_at: Some(started_at),
                    completed_at: Some(std::time::Instant::now()),
                },
            };

            // 更新统计信息
            {
                let mut stats_guard = stats.lock().await;
                if result.status == TaskStatus::Completed {
                    stats_guard.total_completed += 1;
                } else {
                    stats_guard.total_failed += 1;
                }

                // 更新平均执行时间
                let wait_time = result.started_at.unwrap_or(started_at).duration_since(started_at).as_millis() as f64;
                let exec_time = result.actual_duration_ms;

                stats_guard.avg_wait_time_ms = (stats_guard.avg_wait_time_ms + wait_time) / 2.0;
                stats_guard.avg_execution_time_ms = (stats_guard.avg_execution_time_ms + exec_time) / 2.0;

                stats_guard.max_wait_time_ms = stats_guard.max_wait_time_ms.max(wait_time);
            }

            // 从运行中任务集合移除
            {
                let mut running = running_tasks.lock().await;
                running.remove(&task_id);
            }

            // 发送结果
            if let Some(sender) = task.response_sender.lock().await.take() {
                let _ = sender.send(result);
            }
        });

        Ok(())
    }

    /// 处理音频分区（模拟处理）
    fn process_partition(partition: &AudioPartition) -> Result<Vec<f32>> {
        // 这里应该调用实际的重采样处理
        // 目前只是模拟处理
        let length = partition.length();
        let mut output = Vec::with_capacity(length);

        for (i, &sample) in partition.audio_data[partition.start_sample..partition.end_sample].iter().enumerate() {
            // 模拟一些处理
            let processed = sample * 0.95; // 简单的音量衰减
            output.push(processed);

            // 模拟处理延迟
            if i % 10000 == 0 {
                std::thread::sleep(std::time::Duration::from_micros(1));
            }
        }

        Ok(output)
    }

    /// 计算任务截止时间
    fn calculate_deadline(&self, partition: &AudioPartition, priority: TaskPriority) -> Option<u64> {
        match priority {
            TaskPriority::Critical => {
                // 关键任务有较短截止时间
                let base_deadline = 1000; // 1秒
                Some(base_deadline + (partition.estimated_processing_time_ms as u64))
            }
            TaskPriority::High => {
                // 高优先级任务
                let base_deadline = 5000; // 5秒
                Some(base_deadline + (partition.estimated_processing_time_ms as u64))
            }
            TaskPriority::Normal => {
                // 普通任务
                let base_deadline = 15000; // 15秒
                Some(base_deadline + (partition.estimated_processing_time_ms as u64))
            }
            TaskPriority::Low => {
                // 低优先级任务没有严格截止时间
                None
            }
        }
    }

    /// 取消任务
    pub async fn cancel_task(&mut self, task_id: usize) -> Result<bool> {
        // 检查任务是否在队列中
        {
            let mut task_map = self.task_map.lock().await;
            if let Some(task) = task_map.remove(&task_id) {
                // 发送取消结果
                let result = TaskResult {
                    task_id,
                    status: TaskStatus::Cancelled,
                    output_data: None,
                    error: Some("Task cancelled".to_string()),
                    actual_duration_ms: 0.0,
                    started_at: None,
                    completed_at: Some(std::time::Instant::now()),
                };

                if let Some(sender) = task.response_sender.lock().await.take() {
                    let _ = sender.send(result);
                }

                return Ok(true);
            }
        }

        // 检查任务是否在运行中
        {
            let running = self.running_tasks.lock().await;
            if running.contains(&task_id) {
                return Err(FunASRError::ServiceError(
                    "Cannot cancel task that is already running".to_string()
                ));
            }
        }

        Ok(false)
    }

    /// 获取队列状态
    pub async fn get_queue_status(&self) -> QueueStatus {
        let queue_length = {
            self.task_queue.lock().await.len()
        };

        let running_count = {
            self.running_tasks.lock().await.len()
        };

        QueueStatus {
            pending_tasks: queue_length,
            running_tasks: running_count,
            strategy: self.strategy,
        }
    }

    /// 获取统计信息
    pub async fn get_stats(&self) -> SchedulingStats {
        let stats = self.stats.lock().await.clone();

        // 计算完成率和吞吐量
        let mut stats = stats;
        if stats.total_scheduled > 0 {
            stats.completion_rate = stats.total_completed as f64 / stats.total_scheduled as f64;
        }

        let total_time = stats.avg_wait_time_ms + stats.avg_execution_time_ms;
        if total_time > 0.0 {
            stats.throughput = 1000.0 / total_time;
        }

        stats
    }

    /// 重置统计信息
    pub async fn reset_stats(&self) {
        let mut stats = self.stats.lock().await;
        *stats = SchedulingStats::default();
    }

    /// 优化调度策略
    pub async fn optimize_strategy(&mut self, historical_stats: &[SchedulingStats]) {
        if historical_stats.len() < 5 {
            return; // 需要足够的历史数据
        }

        let avg_completion_rate: f64 = historical_stats.iter()
            .map(|s| s.completion_rate)
            .sum::<f64>() / historical_stats.len() as f64;

        let avg_wait_time: f64 = historical_stats.iter()
            .map(|s| s.avg_wait_time_ms)
            .sum::<f64>() / historical_stats.len() as f64;

        // 根据统计信息调整策略
        let new_strategy = if avg_completion_rate < 0.8 {
            // 完成率低，使用更公平的策略
            info!("Low completion rate detected, switching to FIFO strategy");
            SchedulingStrategy::FIFO
        } else if avg_wait_time > 5000.0 {
            // 等待时间太长，使用最短任务优先
            info!("High wait time detected, switching to ShortestFirst strategy");
            SchedulingStrategy::ShortestFirst
        } else {
            // 性能良好，使用负载均衡策略
            info!("Performance is good, using LoadBalanced strategy");
            SchedulingStrategy::LoadBalanced
        };

        if new_strategy != self.strategy {
            self.strategy = new_strategy;
            info!("Switched scheduling strategy to {:?}", self.strategy);
        }
    }
}

/// 队列状态
#[derive(Debug, Clone)]
pub struct QueueStatus {
    /// 待处理任务数
    pub pending_tasks: usize,
    /// 运行中任务数
    pub running_tasks: usize,
    /// 当前调度策略
    pub strategy: SchedulingStrategy,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::partitioning::strategies::{PartitionStrategy, PartitionConfig};

    #[test]
    fn test_task_priority() {
        assert_eq!(TaskPriority::from_weight(0.3), TaskPriority::Low);
        assert_eq!(TaskPriority::from_weight(0.7), TaskPriority::Normal);
        assert_eq!(TaskPriority::from_weight(1.2), TaskPriority::High);
        assert_eq!(TaskPriority::from_weight(1.8), TaskPriority::Critical);
    }

    #[test]
    fn test_scheduling_strategy_creation() {
        let scheduler = PartitionScheduler::new(SchedulingStrategy::FIFO);
        assert_eq!(scheduler.strategy, SchedulingStrategy::FIFO);
    }

    #[tokio::test]
    async fn test_queue_status() {
        let scheduler = PartitionScheduler::new(SchedulingStrategy::FIFO);
        let status = scheduler.get_queue_status().await;
        assert_eq!(status.pending_tasks, 0);
        assert_eq!(status.running_tasks, 0);
    }
}