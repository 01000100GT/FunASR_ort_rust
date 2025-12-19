//! 自适应缓冲区计算器
//!
//! 基于历史性能数据和Rubato库需求，智能计算最优的块大小
//! 解决"Insufficient buffer size"错误，提升重采样性能和稳定性

use crate::infrastructure::error::{Result, FunASRError};
use crate::services::resampler::ResamplingStrategy;
use std::collections::VecDeque;
use std::time::{Duration, Instant};

/// 缓冲区大小计算历史记录
#[derive(Debug, Clone)]
pub struct BufferSizeHistory {
    /// 采样率对
    sample_rate_pair: (u32, u32),
    /// 使用的策略
    strategy: crate::services::resampler::ResamplingStrategy,
    /// 实际使用的块大小
    chunk_size: usize,
    /// 处理时间
    processing_time: Duration,
    /// 是否成功
    success: bool,
    /// 错误信息（如果有）
    error: Option<String>,
}

/// 性能指标收集器
#[derive(Debug, Clone)]
pub struct PerformanceMetrics {
    /// 平均处理时间
    avg_processing_time: Duration,
    /// 成功率
    success_rate: f64,
    /// 吞吐量（样本/秒）
    throughput: f64,
    /// 内存使用量（字节）
    memory_usage: usize,
    /// 样本数量
    sample_count: usize,
}

/// Rubato库约束条件
#[derive(Debug, Clone)]
pub struct RubatoConstraints {
    /// 最小块大小
    min_chunk_size: usize,
    /// 最大块大小
    max_chunk_size: usize,
    /// 是否需要2的幂
    requires_power_of_two: bool,
    /// 缓冲区开销系数
    buffer_overhead_factor: f64,
}

impl Default for RubatoConstraints {
    fn default() -> Self {
        Self {
            // 基于rubato文档和测试得出的约束
            min_chunk_size: 64,
            max_chunk_size: 65536,
            requires_power_of_two: true,
            buffer_overhead_factor: 1.5, // 50%的缓冲区开销
        }
    }
}

/// 自适应缓冲区计算器
#[derive(Debug)]
pub struct AdaptiveBufferCalculator {
    /// 历史记录窗口
    history_window: VecDeque<BufferSizeHistory>,
    /// 最大历史记录数
    max_history_size: usize,
    /// 性能指标缓存
    performance_cache: std::collections::HashMap<(u32, u32, crate::services::resampler::ResamplingStrategy), PerformanceMetrics>,
    /// Rubato约束
    rubato_constraints: RubatoConstraints,
    /// 安全系数
    safety_factor: f64,
    /// 最小缓冲区大小
    min_buffer_size: usize,
    /// 最大缓冲区大小
    max_buffer_size: usize,
}

impl AdaptiveBufferCalculator {
    /// 创建新的自适应计算器
    pub fn new() -> Self {
        Self::with_constraints(RubatoConstraints::default())
    }

    /// 使用自定义约束创建计算器
    pub fn with_constraints(constraints: RubatoConstraints) -> Self {
        let min_buffer_size = constraints.min_chunk_size;
        let max_buffer_size = constraints.max_chunk_size;
        Self {
            history_window: VecDeque::with_capacity(100),
            max_history_size: 100,
            performance_cache: std::collections::HashMap::new(),
            rubato_constraints: constraints,
            safety_factor: 1.2, // 20%的安全边界
            min_buffer_size,
            max_buffer_size,
        }
    }

    /// 计算最优块大小
    pub fn calculate_optimal_chunk_size(
        &mut self,
        input_rate: u32,
        output_rate: u32,
        strategy: crate::services::resampler::ResamplingStrategy,
        audio_length: usize,
    ) -> Result<usize> {
        // 1. 计算理论最优值
        let theoretical = self.calculate_theoretical_optimal(input_rate, output_rate, strategy)?;

        // 2. 考虑Rubato的约束
        let rubato_optimal = self.adjust_for_rubato_constraints(theoretical, input_rate, output_rate)?;

        // 3. 基于历史性能调整
        let performance_adjusted = self.adjust_based_on_performance(
            rubato_optimal,
            input_rate,
            output_rate,
            strategy,
        )?;

        // 4. 根据音频长度调整
        let length_adjusted = self.adjust_for_audio_length(performance_adjusted, audio_length);

        // 5. 应用安全系数
        let final_size = (length_adjusted as f64 * self.safety_factor) as usize;

        // 6. 确保在合理范围内
        let final_size = final_size.clamp(self.min_buffer_size, self.max_buffer_size);

        tracing::debug!(
            "Calculated chunk size: {} for {}Hz -> {}Hz (strategy: {:?})",
            final_size, input_rate, output_rate, strategy
        );

        Ok(final_size)
    }

    /// 计算理论最优块大小
    fn calculate_theoretical_optimal(
        &self,
        input_rate: u32,
        output_rate: u32,
        strategy: crate::services::resampler::ResamplingStrategy,
    ) -> Result<usize> {
        let ratio = output_rate as f64 / input_rate as f64;

        // 基础块大小计算
        let base_size = match (input_rate, output_rate) {
            // 常见的采样率对
            (44100, 16000) | (48000, 16000) => 2048,  // 下采样到语音识别常用率
            (16000, 44100) | (16000, 48000) => 1024,  // 上采样到高质量音频
            (22050, _) | (_, 22050) => 1024,          // 广播音频常用率
            (8000, _) | (_, 8000) => 512,            // 电话质量音频
            (96000, _) | (_, 96000) => 4096,          // 高清音频
            _ => 2048,                                         // 默认值
        };

        // 根据策略调整
        let strategy_multiplier = match strategy {
            crate::services::resampler::ResamplingStrategy::Fast => 0.5,
            crate::services::resampler::ResamplingStrategy::Balanced => 1.0,
            crate::services::resampler::ResamplingStrategy::HighQuality => 2.0,
            crate::services::resampler::ResamplingStrategy::Adaptive => {
                // 自适应策略：根据采样率比例动态调整
                if ratio > 2.0 || ratio < 0.5 {
                    2.0  // 大比例变化需要更大的块
                } else {
                    1.0  // 小比例变化使用标准块大小
                }
            }
        };

        let theoretical_size = (base_size as f64 * strategy_multiplier) as usize;

        Ok(theoretical_size)
    }

    /// 根据Rubato约束调整块大小
    fn adjust_for_rubato_constraints(
        &self,
        base_size: usize,
        input_rate: u32,
        output_rate: u32,
    ) -> Result<usize> {
        let ratio = output_rate as f64 / input_rate as f64;

        let mut adjusted = base_size;

        // 1. 对于上采样，可能需要更大的输入块
        if ratio > 1.0 {
            adjusted = (adjusted as f64 * ratio).ceil() as usize;
        }

        // 2. 确保是2的幂（如果Rubato要求）
        if self.rubato_constraints.requires_power_of_two {
            adjusted = adjusted.next_power_of_two();
        }

        // 3. 添加Rubato内部缓冲区需求
        let overhead = self.estimate_rubato_overhead(ratio);
        adjusted += overhead;

        // 4. 确保在Rubato的约束范围内
        adjusted = adjusted.clamp(
            self.rubato_constraints.min_chunk_size,
            self.rubato_constraints.max_chunk_size,
        );

        Ok(adjusted)
    }

    /// 估算Rubato内部缓冲区开销
    fn estimate_rubato_overhead(&self, ratio: f64) -> usize {
        // 基于测试和文档，Rubato通常需要额外的缓冲区空间
        let base_overhead = 128; // 基础开销

        // 根据采样率比例调整
        let ratio_overhead = if ratio > 1.0 {
            ((ratio - 1.0) * 64.0).ceil() as usize
        } else if ratio < 1.0 {
            ((1.0 - ratio) * 32.0).ceil() as usize
        } else {
            0
        };

        base_overhead + ratio_overhead
    }

    /// 基于历史性能数据调整
    fn adjust_based_on_performance(
        &self,
        current_size: usize,
        input_rate: u32,
        output_rate: u32,
        strategy: crate::services::resampler::ResamplingStrategy,
    ) -> Result<usize> {
        let cache_key = (input_rate, output_rate, strategy);

        if let Some(metrics) = self.performance_cache.get(&cache_key) {
            // 基于成功率调整
            let success_adjustment = if metrics.success_rate > 0.95 {
                1.1 // 增加块大小以提高效率
            } else if metrics.success_rate < 0.8 {
                0.8 // 减小块大小以提高成功率
            } else {
                1.0 // 保持不变
            };

            // 基于处理时间调整
            let time_adjustment = if metrics.avg_processing_time > Duration::from_millis(20) {
                0.7 // 减小块大小以降低延迟
            } else if metrics.avg_processing_time < Duration::from_millis(5) {
                1.3 // 增加块大小以提高吞吐量
            } else {
                1.0 // 保持不变
            };

            let adjusted_size = (current_size as f64 * success_adjustment * time_adjustment) as usize;
            Ok(adjusted_size)
        } else {
            // 没有历史数据，返回原值
            Ok(current_size)
        }
    }

    /// 根据音频长度调整块大小
    fn adjust_for_audio_length(&self, current_size: usize, audio_length: usize) -> usize {
        if audio_length < current_size {
            // 音频长度小于块大小，使用音频长度
            audio_length
        } else {
            // 确保块大小不会产生过多的碎片
            let optimal_chunks = audio_length / current_size;
            if optimal_chunks < 2 {
                // 如果只能产生很少的块，减小块大小以获得更好的粒度
                audio_length / 2
            } else {
                current_size
            }
        }
    }

    /// 记录性能数据
    pub fn record_performance(
        &mut self,
        input_rate: u32,
        output_rate: u32,
        strategy: crate::services::resampler::ResamplingStrategy,
        chunk_size: usize,
        processing_time: Duration,
        success: bool,
        error: Option<String>,
    ) {
        let history = BufferSizeHistory {
            sample_rate_pair: (input_rate, output_rate),
            strategy,
            chunk_size,
            processing_time,
            success,
            error,
        };

        // 添加到历史记录
        self.history_window.push_back(history);

        // 限制历史记录大小
        if self.history_window.len() > self.max_history_size {
            self.history_window.pop_front();
        }

        // 更新性能缓存
        self.update_performance_cache();
    }

    /// 更新性能缓存
    fn update_performance_cache(&mut self) {
        // 按采样率对和策略分组
        let mut grouped: std::collections::HashMap<
            (u32, u32, crate::services::resampler::ResamplingStrategy),
            Vec<&BufferSizeHistory>,
        > = std::collections::HashMap::new();

        for history in &self.history_window {
            let key = (history.sample_rate_pair.0, history.sample_rate_pair.1, history.strategy);
            grouped.entry(key).or_insert_with(Vec::new).push(history);
        }

        // 计算每组的性能指标
        for ((input_rate, output_rate, strategy), histories) in grouped {
            if histories.len() < 3 {
                continue; // 样本数量太少，跳过
            }

            let successful_count = histories.iter().filter(|h| h.success).count();
            let success_rate = successful_count as f64 / histories.len() as f64;

            let avg_processing_time = histories.iter()
                .map(|h| h.processing_time)
                .sum::<Duration>() / histories.len() as u32;

            let avg_sample_count = histories.iter()
                .map(|h| h.chunk_size)
                .sum::<usize>() / histories.len();

            let throughput = avg_sample_count as f64 /
                (avg_processing_time.as_secs_f64() + 0.001); // 避免除零

            let avg_memory_usage = histories.iter()
                .map(|h| h.chunk_size * 4) // f32 = 4 bytes
                .sum::<usize>() / histories.len();

            let metrics = PerformanceMetrics {
                avg_processing_time,
                success_rate,
                throughput,
                memory_usage: avg_memory_usage,
                sample_count: avg_sample_count,
            };

            self.performance_cache.insert((input_rate, output_rate, strategy), metrics);
        }
    }

    /// 获取性能指标
    pub fn get_performance_metrics(
        &self,
        input_rate: u32,
        output_rate: u32,
        strategy: crate::services::resampler::ResamplingStrategy,
    ) -> Option<&PerformanceMetrics> {
        self.performance_cache.get(&(input_rate, output_rate, strategy))
    }

    /// 获取Rubato约束
    pub fn rubato_constraints(&self) -> &RubatoConstraints {
        &self.rubato_constraints
    }

    /// 设置安全系数
    pub fn set_safety_factor(&mut self, factor: f64) {
        self.safety_factor = factor.clamp(1.0, 3.0);
    }

    /// 获取当前安全系数
    pub fn safety_factor(&self) -> f64 {
        self.safety_factor
    }
}

/// 块大小优化结果
#[derive(Debug, Clone)]
pub struct ChunkSizeOptimizationResult {
    /// 最优块大小
    pub chunk_size: usize,
    /// 置信度（0.0-1.0）
    pub confidence: f64,
    /// 优化原因
    pub reason: String,
}

/// 块大小优化器
pub struct ChunkSizeOptimizer {
    /// 计算器实例
    calculator: AdaptiveBufferCalculator,
    /// 内存约束
    memory_constraint: usize,
    /// 性能历史记录
    performance_history: VecDeque<ChunkSizeMetrics>,
    /// 最大历史记录数
    max_history_size: usize,
}

/// 块大小性能指标
#[derive(Debug, Clone)]
pub struct ChunkSizeMetrics {
    /// 块大小
    pub chunk_size: usize,
    /// 处理时间
    pub processing_time: Duration,
    /// 成功标志
    pub success: bool,
    /// 吞吐量（样本/秒）
    pub throughput: f64,
}

impl ChunkSizeOptimizer {
    /// 创建优化器
    pub fn new() -> Self {
        Self::with_memory_constraint(1024 * 1024 * 100) // 100MB默认约束
    }

    /// 使用内存约束创建优化器
    pub fn with_memory_constraint(memory_constraint: usize) -> Self {
        Self {
            calculator: AdaptiveBufferCalculator::new(),
            memory_constraint,
            performance_history: VecDeque::with_capacity(50),
            max_history_size: 50,
        }
    }

    /// 优化块大小
    pub fn optimize_chunk_size(
        &mut self,
        input_rate: u32,
        output_rate: u32,
        estimated_frames: usize,
        parallel_workers: usize,
        strategy: crate::services::resampler::ResamplingStrategy,
    ) -> Result<ChunkSizeOptimizationResult> {
        // 1. 计算理论最优值
        let theoretical = self.calculator.calculate_theoretical_optimal(
            input_rate, output_rate, strategy
        )?;

        // 2. 考虑Rubato的约束
        let rubato_optimal = self.calculator.adjust_for_rubato_constraints(
            theoretical, input_rate, output_rate
        )?;

        // 3. 基于内存限制调整
        let memory_optimal = self.adjust_for_memory_constraint(
            rubato_optimal, parallel_workers
        )?;

        // 4. 基于历史性能微调
        let adaptive_optimal = self.adjust_based_on_history(
            memory_optimal,
            &self.performance_history
        );

        // 5. 最终安全边界调整
        let final_size = self.apply_safety_margin(adaptive_optimal);

        // 6. 计算置信度
        let confidence = self.calculate_confidence();

        let reason = self.get_optimization_reason(
            theoretical,
            rubato_optimal,
            memory_optimal,
            adaptive_optimal,
            final_size,
        );

        Ok(ChunkSizeOptimizationResult {
            chunk_size: final_size,
            confidence,
            reason,
        })
    }

    /// 基于内存限制调整
    fn adjust_for_memory_constraint(
        &self,
        base_size: usize,
        parallel_workers: usize,
    ) -> Result<usize> {
        // 计算每个工作线程的内存预算
        let memory_per_worker = self.memory_constraint / parallel_workers;

        // 考虑音频数据本身的内存使用
        // f32 = 4 bytes
        let audio_memory_per_chunk = base_size * 4;

        // 考虑Rubato内部缓冲区的开销
        let total_memory_per_chunk = audio_memory_per_chunk as f64 *
            self.calculator.rubato_constraints().buffer_overhead_factor;

        // 确保在内存预算内
        let max_chunks_per_worker = memory_per_worker as f64 / total_memory_per_chunk;

        if max_chunks_per_worker >= 1.0 {
            Ok(base_size)
        } else {
            // 需要减小块大小以适应内存约束
            let adjusted_size = (max_chunks_per_worker * 0.8) as usize; // 80%安全边界
            Ok(adjusted_size)
        }
    }

    /// 基于历史性能调整
    fn adjust_based_on_history(&self, current_size: usize, history: &VecDeque<ChunkSizeMetrics>) -> usize {
        if history.len() < 5 {
            return current_size; // 历史数据不足
        }

        // 找到成功率高的块大小
        let successful_sizes: Vec<_> = history.iter()
            .filter(|m| m.success)
            .map(|m| m.chunk_size)
            .collect();

        if successful_sizes.is_empty() {
            return current_size;
        }

        // 计算中位数和平均值的权重
        let median = Self::calculate_median(&successful_sizes);
        let mean = successful_sizes.iter().sum::<usize>() / successful_sizes.len();

        // 加权平均：更倾向于成功率高且性能好的块大小
        let weighted_average = (median * 2 + mean) / 3;

        // 渐进式调整，避免剧烈变化
        let adjustment_factor = 0.1; // 10%的调整幅度
        let adjusted_size = (current_size as f64 * (1.0 + adjustment_factor * (weighted_average as f64 / current_size as f64 - 1.0))) as usize;

        adjusted_size
    }

    /// 应用安全边界
    fn apply_safety_margin(&self, size: usize) -> usize {
        let safety_margin = 1.1; // 10%的安全边界
        (size as f64 * safety_margin) as usize
    }

    /// 计算置信度
    fn calculate_confidence(&self) -> f64 {
        if self.performance_history.len() < 10 {
            0.5 // 历史数据不足，置信度低
        } else if self.performance_history.len() < 50 {
            0.7 // 中等历史数据，置信度中等
        } else {
            0.9 // 充足历史数据，置信度高
        }
    }

    /// 获取优化原因说明
    fn get_optimization_reason(
        &self,
        theoretical: usize,
        rubato_optimal: usize,
        memory_optimal: usize,
        adaptive_optimal: usize,
        final_size: usize,
    ) -> String {
        use std::fmt::Write;

        let mut reason = String::new();
        writeln!(&mut reason, "优化路径:").unwrap();

        if theoretical != rubato_optimal {
            writeln!(&mut reason, "理论值{} -> Rubato约束调整到{}", theoretical, rubato_optimal).unwrap();
        }

        if rubato_optimal != memory_optimal {
            writeln!(&mut reason, "内存约束调整到{}", memory_optimal).unwrap();
        }

        if memory_optimal != adaptive_optimal {
            writeln!(&mut reason, "历史性能调整到{}", adaptive_optimal).unwrap();
        }

        if adaptive_optimal != final_size {
            writeln!(&mut reason, "安全边界调整到{}", final_size).unwrap();
        }

        reason
    }

    /// 计算中位数
    fn calculate_median(numbers: &[usize]) -> usize {
        let mut sorted = Vec::from(numbers);
        sorted.sort();
        let len = sorted.len();
        if len % 2 == 0 {
            (sorted[len / 2 - 1] + sorted[len / 2]) / 2
        } else {
            sorted[len / 2]
        }
    }

    /// 记录优化结果
    pub fn record_optimization_result(
        &mut self,
        chunk_size: usize,
        processing_time: Duration,
        success: bool,
        throughput: f64,
    ) {
        let metrics = ChunkSizeMetrics {
            chunk_size,
            processing_time,
            success,
            throughput,
        };

        self.performance_history.push_back(metrics);

        // 限制历史记录大小
        if self.performance_history.len() > self.max_history_size {
            self.performance_history.pop_front();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::services::resampler::ResamplingStrategy;

    #[test]
    fn test_adaptive_calculator_basic() {
        let mut calculator = AdaptiveBufferCalculator::new();

        let result = calculator.calculate_optimal_chunk_size(
            16000,
            44100,
            ResamplingStrategy::Balanced,
            16000,
        ).unwrap();

        // 应该在合理范围内
        assert!(result >= 64);
        assert!(result <= 65536);
    }

    #[test]
    fn test_chunk_size_optimizer() {
        let mut optimizer = ChunkSizeOptimizer::new();

        let result = optimizer.optimize_chunk_size(
            16000,
            44100,
            16000,
            1,
            ResamplingStrategy::Balanced,
        ).unwrap();

        assert!(result.chunk_size > 0);
        assert!(result.confidence > 0.0);
        assert!(!result.reason.is_empty());
    }

    #[test]
    fn test_rubato_constraints() {
        let constraints = RubatoConstraints::default();
        assert!(constraints.min_chunk_size > 0);
        assert!(constraints.max_chunk_size > constraints.min_chunk_size);
        assert!(constraints.buffer_overhead_factor > 1.0);
    }

    #[test]
    fn test_performance_tracking() {
        let mut calculator = AdaptiveBufferCalculator::new();

        // 记录一些成功的处理
        calculator.record_performance(
            16000,
            44100,
            ResamplingStrategy::Balanced,
            1024,
            Duration::from_millis(5),
            true,
            None,
        );

        calculator.record_performance(
            16000,
            44100,
            ResamplingStrategy::Balanced,
            1024,
            Duration::from_millis(4),
            true,
            None,
        );

        // 检查是否可以获取性能指标
        let metrics = calculator.get_performance_metrics(16000, 44100, ResamplingStrategy::Balanced);
        assert!(metrics.is_some());

        let metrics = metrics.unwrap();
        assert!(metrics.success_rate > 0.0);
        assert!(metrics.avg_processing_time > Duration::ZERO);
    }
}