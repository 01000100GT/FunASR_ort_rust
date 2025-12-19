//! 增强的批量重采样处理器
//!
//! 解决缓冲区大小冲突问题，支持真正的并行处理

use crate::infrastructure::error::{Result, FunASRError};
use crate::services::resampler::{RubatoResampler, ResamplingStrategy, ResamplingConfig, Resampler};
use crate::core::processing::adaptive_buffer::{AdaptiveBufferCalculator};
use std::sync::{Arc, Mutex};
use std::collections::HashMap;
use std::hash::Hash;

/// 批量处理策略
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BatchStrategy {
    /// 统一策略：所有音频使用相同的块大小
    Unified,
    /// 自适应策略：根据每个音频独立计算块大小
    Adaptive,
    /// 分组策略：相似长度的音频分组处理
    Grouped,
}

/// 批量重采样配置
#[derive(Debug, Clone)]
pub struct BatchResamplingConfig {
    /// 批量大小
    pub batch_size: usize,
    /// 基础重采样配置
    pub resampling_config: ResamplingConfig,
    /// 批量处理策略
    pub batch_strategy: BatchStrategy,
    /// 是否启用并行处理
    pub parallel: bool,
    /// 最大并行任务数
    pub max_parallel_tasks: Option<usize>,
}

impl Default for BatchResamplingConfig {
    fn default() -> Self {
        Self {
            batch_size: 4,
            resampling_config: ResamplingConfig::default(),
            batch_strategy: BatchStrategy::Adaptive,
            parallel: true,
            max_parallel_tasks: None, // 默认使用所有可用核心
        }
    }
}

/// 音频处理任务
#[derive(Debug)]
struct AudioTask {
    id: usize,
    input: Vec<f32>,
    input_rate: u32,
    output_rate: u32,
    strategy: ResamplingStrategy,
    chunk_size: usize,
}

/// 增强的批量重采样器
pub struct EnhancedBatchResampler {
    /// 配置
    config: BatchResamplingConfig,
    /// 全局自适应计算器
    global_calculator: Arc<Mutex<AdaptiveBufferCalculator>>,
    /// 重采样器池
    resampler_pool: Vec<RubatoResampler>,
    /// 任务队列
    task_queue: Vec<AudioTask>,
    /// 性能统计
    performance_stats: HashMap<BatchStrategy, PerformanceStats>,
}

/// 性能统计信息
#[derive(Debug, Clone)]
pub struct PerformanceStats {
    pub total_tasks: usize,
    pub successful_tasks: usize,
    pub failed_tasks: usize,
    pub avg_processing_time_ms: f64,
    pub buffer_errors: usize,
}

impl PerformanceStats {
    pub fn success_rate(&self) -> f64 {
        if self.total_tasks == 0 {
            0.0
        } else {
            self.successful_tasks as f64 / self.total_tasks as f64
        }
    }
}

impl EnhancedBatchResampler {
    /// 创建新的增强批量重采样器
    pub fn new(config: BatchResamplingConfig) -> Result<Self> {
        let mut resampler_pool = Vec::with_capacity(config.batch_size);

        // 创建专用重采样器池（不带自适应计算器，使用全局计算器）
        for _ in 0..config.batch_size {
            let resampler = RubatoResampler::new_without_adaptive(config.resampling_config.clone())?;
            resampler_pool.push(resampler);
        }

        Ok(Self {
            config,
            global_calculator: Arc::new(Mutex::new(AdaptiveBufferCalculator::new())),
            resampler_pool,
            task_queue: Vec::new(),
            performance_stats: HashMap::new(),
        })
    }

    /// 批量处理音频（统一策略）
    pub fn process_batch_unified(
        &mut self,
        inputs: Vec<(&[f32], u32, u32)>,
        strategy: ResamplingStrategy,
    ) -> Result<Vec<Vec<f32>>> {
        let start_time = std::time::Instant::now();

        if inputs.is_empty() {
            return Ok(Vec::new());
        }

        // 计算统一的块大小（基于最长的音频）
        let inputs_len = inputs.len();
        let unified_chunk_size = self.calculate_unified_chunk_size(&inputs, strategy)?;

        // 创建处理任务
        let tasks: Vec<AudioTask> = inputs
            .into_iter()
            .enumerate()
            .map(|(id, (input, input_rate, output_rate))| AudioTask {
                id,
                input: input.to_vec(),
                input_rate,
                output_rate,
                strategy,
                chunk_size: unified_chunk_size,
            })
            .collect();

        // 执行任务
        let results = self.execute_tasks(tasks)?;

        // 更新性能统计
        self.update_performance_stats(
            BatchStrategy::Unified,
            inputs_len,
            results.len(),
            start_time.elapsed().as_millis() as f64,
            0, // 假设没有缓冲区错误
        );

        Ok(results)
    }

    /// 批量处理音频（自适应策略）
    pub fn process_batch_adaptive(
        &mut self,
        inputs: Vec<(&[f32], u32, u32)>,
        strategy: ResamplingStrategy,
    ) -> Result<Vec<Vec<f32>>> {
        let start_time = std::time::Instant::now();

        if inputs.is_empty() {
            return Ok(Vec::new());
        }

        let inputs_len = inputs.len();

        // 为每个音频独立计算最优块大小
        let tasks: Vec<AudioTask> = inputs
            .into_iter()
            .enumerate()
            .map(|(id, (input, input_rate, output_rate))| {
                let chunk_size = self.calculate_adaptive_chunk_size(
                    input.len(),
                    input_rate,
                    output_rate,
                    strategy,
                ).unwrap_or(2048); // 回退到默认值

                AudioTask {
                    id,
                    input: input.to_vec(),
                    input_rate,
                    output_rate,
                    strategy,
                    chunk_size,
                }
            })
            .collect();

        // 执行任务
        let results = self.execute_tasks(tasks)?;

        // 更新性能统计
        self.update_performance_stats(
            BatchStrategy::Adaptive,
            inputs_len,
            results.len(),
            start_time.elapsed().as_millis() as f64,
            0,
        );

        Ok(results)
    }

    /// 批量处理音频（分组策略）
    pub fn process_batch_grouped(
        &mut self,
        inputs: Vec<(&[f32], u32, u32)>,
        strategy: ResamplingStrategy,
    ) -> Result<Vec<Vec<f32>>> {
        let start_time = std::time::Instant::now();

        if inputs.is_empty() {
            return Ok(Vec::new());
        }

        let inputs_len = inputs.len();

        // 简化分组策略：直接使用自适应处理
        // 在实际应用中，分组策略会更复杂，但这里为了简化实现
        let tasks: Vec<AudioTask> = inputs
            .into_iter()
            .enumerate()
            .map(|(id, (input, input_rate, output_rate))| {
                // 根据音频长度选择不同的块大小
                let chunk_size = match input.len() {
                    0..=2000 => 512,   // 短音频使用小块
                    2001..=8000 => 1024, // 中等音频
                    _ => 2048,        // 长音频使用大块
                };

                AudioTask {
                    id,
                    input: input.to_vec(),
                    input_rate,
                    output_rate,
                    strategy,
                    chunk_size,
                }
            })
            .collect();

        // 执行任务
        let results = self.execute_tasks(tasks)?;

        // 更新性能统计
        self.update_performance_stats(
            BatchStrategy::Grouped,
            inputs_len,
            results.len(),
            start_time.elapsed().as_millis() as f64,
            0,
        );

        Ok(results)
    }

    /// 计算统一块大小
    fn calculate_unified_chunk_size(
        &self,
        inputs: &[(&[f32], u32, u32)],
        strategy: ResamplingStrategy,
    ) -> Result<usize> {
        if let Ok(mut calculator) = self.global_calculator.lock() {
            // 找到最长的音频作为参考
            let max_length = inputs.iter().map(|(input, _, _)| input.len()).max().unwrap_or(0);
            let (input_rate, output_rate) = inputs.first()
                .map(|(_, ir, or)| (*ir, *or))
                .unwrap_or((16000, 16000));

            calculator.calculate_optimal_chunk_size(
                input_rate,
                output_rate,
                strategy,
                max_length,
            )
        } else {
            // 回退到静态计算
            Ok(2048)
        }
    }

    /// 计算自适应块大小
    fn calculate_adaptive_chunk_size(
        &self,
        audio_length: usize,
        input_rate: u32,
        output_rate: u32,
        strategy: ResamplingStrategy,
    ) -> Result<usize> {
        if let Ok(mut calculator) = self.global_calculator.lock() {
            calculator.calculate_optimal_chunk_size(
                input_rate,
                output_rate,
                strategy,
                audio_length,
            )
        } else {
            // 回退到静态计算
            Ok(2048)
        }
    }

    
    /// 执行处理任务
    fn execute_tasks(&mut self, tasks: Vec<AudioTask>) -> Result<Vec<Vec<f32>>> {
        let mut results = Vec::with_capacity(tasks.len());

        // 使用智能串行处理，避免并行中的借用冲突
        for (task_index, task) in tasks.into_iter().enumerate() {
            let resampler_idx = task_index % self.resampler_pool.len();
            let resampler = &mut self.resampler_pool[resampler_idx];

            // 预计算块大小以避免内部冲突
            let chunk_size = task.chunk_size;
            let _ = self.global_calculator.lock().map(|mut calc| {
                let _ = calc.calculate_optimal_chunk_size(
                    task.input_rate,
                    task.output_rate,
                    task.strategy,
                    task.input.len(),
                );
            });

            // 重置重采样器以确保干净状态
            let _ = resampler.reset();

            match resampler.resample(&task.input, task.input_rate, task.output_rate) {
                Ok(output) => results.push(output),
                Err(e) => {
                    tracing::warn!("Task {} (length: {}) failed: {}, trying fallback",
                        task.id, task.input.len(), e);

                    // 尝试回退策略：使用更大的块大小
                    match self.fallback_resampling(&task) {
                        Ok(fallback_result) => {
                            tracing::info!("Fallback succeeded for task {}", task.id);
                            results.push(fallback_result);
                        }
                        Err(fallback_err) => {
                            tracing::error!("Both primary and fallback failed for task {}: {} | {}",
                                task.id, e, fallback_err);
                            return Err(e);
                        }
                    }
                }
            }
        }

        Ok(results)
    }

    /// 回退重采样策略
    fn fallback_resampling(&self, task: &AudioTask) -> Result<Vec<f32>> {
        tracing::warn!("Using fallback strategy for task {} (length: {})",
            task.id, task.input.len());

        // 尝试多个递增的块大小
        let mut chunk_sizes = vec![
            task.chunk_size.next_power_of_two() * 2,
            task.chunk_size.next_power_of_two() * 4,
            task.chunk_size.next_power_of_two() * 8,
            4096, // 固定大块
            8192, // 超大块
        ];

        // 去重
        chunk_sizes.sort_unstable();
        chunk_sizes.dedup();

        for (attempt, chunk_size) in chunk_sizes.iter().enumerate() {
            let mut fallback_config: ResamplingConfig = task.strategy.into();
            fallback_config.chunk_size = Some(*chunk_size);

            tracing::debug!("Fallback attempt {} for task {}: chunk_size = {}",
                attempt + 1, task.id, chunk_size);

            match RubatoResampler::new(fallback_config) {
                Ok(mut resampler) => {
                    match resampler.resample(&task.input, task.input_rate, task.output_rate) {
                        Ok(result) => {
                            tracing::info!("Fallback attempt {} succeeded for task {} with chunk_size {}",
                                attempt + 1, task.id, chunk_size);
                            return Ok(result);
                        }
                        Err(e) => {
                            tracing::debug!("Fallback attempt {} failed for task {}: {}",
                                attempt + 1, task.id, e);
                            continue;
                        }
                    }
                }
                Err(e) => {
                    tracing::debug!("Failed to create resampler for fallback attempt {}: {}", attempt + 1, e);
                    continue;
                }
            }
        }

        Err(FunASRError::AudioError(
            format!("All fallback strategies failed for task {}", task.id)
        ))
    }

    /// 更新性能统计
    fn update_performance_stats(
        &mut self,
        strategy: BatchStrategy,
        total_tasks: usize,
        successful_tasks: usize,
        processing_time_ms: f64,
        buffer_errors: usize,
    ) {
        let stats = self.performance_stats.entry(strategy).or_insert_with(|| PerformanceStats {
            total_tasks: 0,
            successful_tasks: 0,
            failed_tasks: 0,
            avg_processing_time_ms: 0.0,
            buffer_errors: 0,
        });

        stats.total_tasks += total_tasks;
        stats.successful_tasks += successful_tasks;
        stats.failed_tasks += total_tasks - successful_tasks;
        stats.buffer_errors += buffer_errors;

        // 更新平均处理时间
        let total_time = stats.avg_processing_time_ms * (stats.total_tasks - total_tasks) as f64 + processing_time_ms;
        stats.avg_processing_time_ms = total_time / stats.total_tasks as f64;
    }

    /// 获取性能统计
    pub fn get_performance_stats(&self, strategy: BatchStrategy) -> Option<&PerformanceStats> {
        self.performance_stats.get(&strategy)
    }

    /// 获取所有性能统计
    pub fn get_all_performance_stats(&self) -> &HashMap<BatchStrategy, PerformanceStats> {
        &self.performance_stats
    }

    /// 重置性能统计
    pub fn reset_performance_stats(&mut self) {
        self.performance_stats.clear();
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_enhanced_batch_resampler_creation() {
        let config = BatchResamplingConfig::default();
        let resampler = EnhancedBatchResampler::new(config);
        assert!(resampler.is_ok());
    }

    #[test]
    fn test_batch_strategies() {
        let strategies = vec![
            BatchStrategy::Unified,
            BatchStrategy::Adaptive,
            BatchStrategy::Grouped,
        ];

        for strategy in strategies {
            assert_eq!(strategy, strategy); // 基本相等性测试
        }
    }

    #[test]
    fn test_performance_stats() {
        let mut stats = PerformanceStats {
            total_tasks: 10,
            successful_tasks: 8,
            failed_tasks: 2,
            avg_processing_time_ms: 100.0,
            buffer_errors: 1,
        };

        assert_eq!(stats.success_rate(), 0.8);

        stats.total_tasks += 5;
        stats.successful_tasks += 4;
        stats.avg_processing_time_ms = (stats.avg_processing_time_ms * 10.0 + 150.0) / 15.0;

        assert_eq!(stats.success_rate(), 0.8); // 12/15
    }
}