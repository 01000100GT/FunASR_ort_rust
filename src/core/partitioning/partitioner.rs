//! 音频分区器
//!
//! 实现不同策略的音频分区算法

use std::sync::Arc;
use std::collections::HashMap;
use tracing::{debug, info, warn, error};

use crate::core::partitioning::strategies::*;
use crate::infrastructure::error::{Result, FunASRError};

/// 音频分区器
pub struct AudioPartitioner {
    config: PartitionConfig,
    stats: PartitioningStats,
}

/// 分区统计信息
#[derive(Debug, Clone, Default)]
pub struct PartitioningStats {
    /// 分区总数
    pub total_partitions: usize,
    /// 总处理时间（毫秒）
    pub total_processing_time_ms: f64,
    /// 平均分区大小
    pub avg_partition_size: f64,
    /// 分区大小方差
    pub partition_size_variance: f64,
    /// 重叠样本总数
    pub total_overlap_samples: usize,
    /// VAD检测到的语音段数
    pub speech_segments_detected: usize,
    /// 每种策略的使用次数
    pub strategy_usage: HashMap<PartitionStrategy, u32>,
}

impl AudioPartitioner {
    /// 创建新的音频分区器
    pub fn new(config: PartitionConfig) -> Self {
        Self {
            config,
            stats: PartitioningStats::default(),
        }
    }

    /// 分区音频数据
    pub fn partition(&mut self, audio_data: &[f32], sample_rate: u32) -> Result<Vec<AudioPartition>> {
        let start_time = std::time::Instant::now();
        debug!("Starting audio partitioning with strategy: {:?}", self.config.strategy);

        let audio_arc = Arc::new(audio_data.to_vec());
        let partitions = match self.config.strategy {
            PartitionStrategy::FixedSize => self.partition_fixed_size(&audio_arc, sample_rate)?,
            PartitionStrategy::TimeWindow => self.partition_time_window(&audio_arc, sample_rate)?,
            PartitionStrategy::Adaptive => self.partition_adaptive(&audio_arc, sample_rate)?,
            PartitionStrategy::VADBased => self.partition_vad_based(&audio_arc, sample_rate)?,
            PartitionStrategy::Hybrid => self.partition_hybrid(&audio_arc, sample_rate)?,
        };

        // 更新统计信息
        let processing_time = start_time.elapsed().as_millis() as f64;
        self.update_stats(&partitions, processing_time);

        info!("Partitioned {} samples into {} partitions in {:.2}ms",
              audio_data.len(), partitions.len(), processing_time);

        Ok(partitions)
    }

    /// 固定大小分区
    fn partition_fixed_size(&mut self, audio_data: &Arc<Vec<f32>>, sample_rate: u32) -> Result<Vec<AudioPartition>> {
        let mut partitions = Vec::new();
        let target_size = self.config.target_partition_size;
        let overlap = self.config.overlap_size;
        let step_size = target_size - overlap;

        let mut start = 0;
        let mut partition_id = 0;

        while start < audio_data.len() {
            let end = (start + target_size).min(audio_data.len());

            if end > start {
                let mut partition = AudioPartition::new(partition_id, audio_data.clone(), start, end, sample_rate);
                partition.update_metadata();
                partitions.push(partition);
                partition_id += 1;
            }

            if start + step_size >= audio_data.len() {
                break;
            }
            start += step_size;
        }

        // 更新策略使用统计
        *self.stats.strategy_usage.entry(PartitionStrategy::FixedSize).or_insert(0) += 1;

        Ok(partitions)
    }

    /// 时间窗口分区
    fn partition_time_window(&mut self, audio_data: &Arc<Vec<f32>>, sample_rate: u32) -> Result<Vec<AudioPartition>> {
        let target_duration_samples = self.config.target_partition_size;
        let overlap_samples = self.config.overlap_size;
        let step_samples = target_duration_samples - overlap_samples;

        let mut partitions = Vec::new();
        let mut start = 0;
        let mut partition_id = 0;

        while start < audio_data.len() {
            let end = (start + target_duration_samples).min(audio_data.len());

            if end > start {
                let mut partition = AudioPartition::new(partition_id, audio_data.clone(), start, end, sample_rate);

                // 计算时间窗口权重
                partition.weight = calculate_time_window_weight(partition.duration_seconds());
                partition.update_metadata();

                partitions.push(partition);
                partition_id += 1;
            }

            if start + step_samples >= audio_data.len() {
                break;
            }
            start += step_samples;
        }

        *self.stats.strategy_usage.entry(PartitionStrategy::TimeWindow).or_insert(0) += 1;

        Ok(partitions)
    }

    /// 自适应分区
    fn partition_adaptive(&mut self, audio_data: &Arc<Vec<f32>>, sample_rate: u32) -> Result<Vec<AudioPartition>> {
        let mut partitions = Vec::new();
        let target_size = self.config.target_partition_size;
        let min_size = self.config.min_partition_size;
        let max_size = self.config.max_partition_size;
        let overlap = self.config.overlap_size;

        let mut start = 0;
        let mut partition_id = 0;

        while start < audio_data.len() {
            // 分析音频段特征
            let analysis_end = (start + target_size * 2).min(audio_data.len());
            let segment_features = analyze_audio_features(&audio_data[start..analysis_end]);

            // 根据特征确定最佳分区大小
            let optimal_size = calculate_adaptive_size(
                &segment_features,
                target_size,
                min_size,
                max_size,
            );

            let end = (start + optimal_size).min(audio_data.len());

            if end > start {
                let mut partition = AudioPartition::new(partition_id, audio_data.clone(), start, end, sample_rate);

                // 设置自适应权重
                partition.weight = calculate_adaptive_weight(&segment_features);
                partition.update_metadata();

                partitions.push(partition);
                partition_id += 1;
            }

            // 计算下一个起始点（考虑重叠和自适应步长）
            let step_size = (optimal_size - overlap).max(min_size / 2);
            if start + step_size >= audio_data.len() {
                break;
            }
            start += step_size;
        }

        *self.stats.strategy_usage.entry(PartitionStrategy::Adaptive).or_insert(0) += 1;

        Ok(partitions)
    }

    /// 基于VAD的智能分区
    fn partition_vad_based(&mut self, audio_data: &Arc<Vec<f32>>, sample_rate: u32) -> Result<Vec<AudioPartition>> {
        let mut partitions = Vec::new();
        let vad_segments = detect_speech_segments(audio_data, self.config.vad_threshold);

        info!("Detected {} speech segments", vad_segments.len());
        self.stats.speech_segments_detected = vad_segments.len();

        // 为每个语音段创建分区
        for (i, (start, end)) in vad_segments.into_iter().enumerate() {
            // 添加静音缓冲区
            let buffer_size = self.config.min_silence_length;
            let actual_start = start.saturating_sub(buffer_size);
            let actual_end = (end + buffer_size).min(audio_data.len());

            let mut partition = AudioPartition::new(i, audio_data.clone(), actual_start, actual_end, sample_rate);
            partition.metadata.contains_speech = true;
            partition.metadata.energy_level = calculate_energy(&audio_data[start..end]);
            partition.update_metadata();

            // VAD分区具有更高优先级
            partition.weight *= 1.5;

            partitions.push(partition);
        }

        *self.stats.strategy_usage.entry(PartitionStrategy::VADBased).or_insert(0) += 1;

        Ok(partitions)
    }

    /// 混合策略分区
    fn partition_hybrid(&mut self, audio_data: &Arc<Vec<f32>>, sample_rate: u32) -> Result<Vec<AudioPartition>> {
        // 首先进行VAD检测
        let vad_segments = detect_speech_segments(audio_data, self.config.vad_threshold);
        let mut partitions = Vec::new();

        if vad_segments.is_empty() {
            // 如果没有检测到语音，使用自适应分区
            warn!("No speech detected, falling back to adaptive partitioning");
            return self.partition_adaptive(audio_data, sample_rate);
        }

        // 创建语音分区
        for (i, (start, end)) in vad_segments.iter().enumerate() {
            let buffer_size = self.config.min_silence_length;
            let actual_start = start.saturating_sub(buffer_size);
            let actual_end = (end + buffer_size).min(audio_data.len());

            let mut partition = AudioPartition::new(i, audio_data.clone(), actual_start, actual_end, sample_rate);
            partition.metadata.contains_speech = true;
            partition.update_metadata();
            partitions.push(partition);
        }

        // 处理静音段，如果过长则分割
        for segment in vad_segments.windows(2) {
            let silence_start = segment[0].1;
            let silence_end = segment[1].0;
            let silence_length = silence_end - silence_start;

            if silence_length > self.config.target_partition_size * 2 {
                // 静音段太长，使用自适应分区
                // 简化处理：直接将静音段作为一个分区
                let silence_partition = AudioPartition::new(
                    partitions.len(),
                    audio_data.clone(),
                    silence_start,
                    silence_end,
                    sample_rate,
                );
                partitions.push(silence_partition);
            }
        }

        *self.stats.strategy_usage.entry(PartitionStrategy::Hybrid).or_insert(0) += 1;

        Ok(partitions)
    }

    /// 更新统计信息
    fn update_stats(&mut self, partitions: &[AudioPartition], processing_time_ms: f64) {
        self.stats.total_partitions += partitions.len();
        self.stats.total_processing_time_ms += processing_time_ms;

        if !partitions.is_empty() {
            let sizes: Vec<f64> = partitions.iter().map(|p| p.length() as f64).collect();
            let sum_sizes: f64 = sizes.iter().sum();
            self.stats.avg_partition_size = sum_sizes / sizes.len() as f64;

            // 计算方差
            let mean = self.stats.avg_partition_size;
            let variance: f64 = sizes.iter()
                .map(|&size| (size - mean).powi(2))
                .sum::<f64>() / sizes.len() as f64;
            self.stats.partition_size_variance = variance;

            // 计算重叠样本总数
            self.stats.total_overlap_samples = partitions.iter()
                .map(|p| p.metadata.overlap_info.front_overlap + p.metadata.overlap_info.back_overlap)
                .sum();
        }
    }

    /// 获取分区统计信息
    pub fn get_stats(&self) -> &PartitioningStats {
        &self.stats
    }

    /// 重置统计信息
    pub fn reset_stats(&mut self) {
        self.stats = PartitioningStats::default();
    }

    /// 优化分区配置
    pub fn optimize_config(&mut self, historical_stats: &[PartitioningStats]) {
        if historical_stats.len() < 3 {
            return; // 需要足够的历史数据
        }

        // 计算平均性能指标
        let avg_partition_size: f64 = historical_stats.iter()
            .map(|s| s.avg_partition_size)
            .sum::<f64>() / historical_stats.len() as f64;

        let avg_variance: f64 = historical_stats.iter()
            .map(|s| s.partition_size_variance)
            .sum::<f64>() / historical_stats.len() as f64;

        // 根据统计信息优化配置
        if avg_variance > (avg_partition_size * 0.5).powi(2) {
            // 方差太大，增加最小分区大小
            self.config.min_partition_size = (self.config.min_partition_size as f64 * 1.2) as usize;
            info!("Increased min partition size to {} due to high variance", self.config.min_partition_size);
        }

        // 调整目标分区大小
        let optimal_target_size = (avg_partition_size * 0.8) as usize;
        if (self.config.target_partition_size as f64 - optimal_target_size as f64).abs() > optimal_target_size as f64 * 0.2 {
            self.config.target_partition_size = optimal_target_size;
            info!("Adjusted target partition size to {}", optimal_target_size);
        }
    }
}

/// 检测语音活动（简化版VAD）
fn detect_speech_segments(audio_data: &[f32], threshold: f32) -> Vec<(usize, usize)> {
    let mut segments = Vec::new();
    let frame_size = 1024; // 帧大小
    let min_speech_frames = 5; // 最小语音帧数

    let mut in_speech = false;
    let mut speech_start = 0;
    let mut silence_frames = 0;

    for (frame_idx, frame) in audio_data.chunks(frame_size).enumerate() {
        let energy = calculate_energy(frame);
        let is_speech = energy > threshold;

        if is_speech && !in_speech {
            // 开始语音段
            in_speech = true;
            speech_start = frame_idx * frame_size;
            silence_frames = 0;
        } else if !is_speech && in_speech {
            // 语音段中的静音
            silence_frames += 1;
            if silence_frames >= min_speech_frames {
                // 语音段结束
                let speech_end = frame_idx * frame_size;
                if speech_end > speech_start {
                    segments.push((speech_start, speech_end));
                }
                in_speech = false;
            }
        } else if is_speech && in_speech {
            // 继续语音段
            silence_frames = 0;
        }
    }

    // 处理最后的语音段
    if in_speech {
        let speech_end = audio_data.len();
        segments.push((speech_start, speech_end));
    }

    segments
}

/// 分析音频特征
fn analyze_audio_features(audio_data: &[f32]) -> AudioFeatures {
    let energy = calculate_energy(audio_data);
    let zero_crossing_rate = calculate_zero_crossing_rate(audio_data);
    let spectral_centroid = estimate_spectral_centroid(audio_data);

    AudioFeatures {
        energy,
        zero_crossing_rate,
        spectral_centroid,
        duration: audio_data.len() as f64 / 16000.0, // 假设16kHz
    }
}

/// 音频特征
pub struct AudioFeatures {
    pub energy: f32,
    pub zero_crossing_rate: f32,
    pub spectral_centroid: f32,
    pub duration: f64,
}

/// 计算自适应分区大小
fn calculate_adaptive_size(
    features: &AudioFeatures,
    target_size: usize,
    min_size: usize,
    max_size: usize,
) -> usize {
    // 基于特征的动态调整
    let energy_factor = (features.energy / 0.1).clamp(0.5, 2.0);
    let zcr_factor = if features.zero_crossing_rate > 0.1 { 0.8 } else { 1.2 };
    let duration_factor = (features.duration / 5.0).clamp(0.7, 1.3);

    let adjustment = energy_factor * zcr_factor * duration_factor as f32;
    let adaptive_size = (target_size as f64 * adjustment as f64) as usize;

    adaptive_size.clamp(min_size, max_size)
}

/// 计算时间窗口权重
fn calculate_time_window_weight(duration_seconds: f64) -> f64 {
    // 较长的时间窗口有更高的权重
    (duration_seconds / 5.0).clamp(0.5, 2.0)
}

/// 计算自适应权重
fn calculate_adaptive_weight(features: &AudioFeatures) -> f64 {
    // 基于特征计算权重
    let energy_weight = (features.energy * 10.0).clamp(0.1, 2.0) as f64;
    let complexity_weight = (features.spectral_centroid / 2000.0).clamp(0.5, 1.5) as f64;

    energy_weight * complexity_weight
}

/// 计算过零率
fn calculate_zero_crossing_rate(audio_data: &[f32]) -> f32 {
    if audio_data.len() < 2 {
        return 0.0;
    }

    let zero_crossings = audio_data.windows(2)
        .filter(|&w| (w[0] >= 0.0 && w[1] < 0.0) || (w[0] < 0.0 && w[1] >= 0.0))
        .count() as f32;

    zero_crossings / (audio_data.len() - 1) as f32
}

/// 估计频谱质心（简化版）
fn estimate_spectral_centroid(audio_data: &[f32]) -> f32 {
    // 这里使用非常简化的估计，实际应该使用FFT
    let mut sum_weighted = 0.0;
    let mut sum_weights = 0.0;

    for (i, &sample) in audio_data.iter().enumerate() {
        let freq = i as f32;
        let magnitude = sample.abs();
        sum_weighted += freq * magnitude;
        sum_weights += magnitude;
    }

    if sum_weights > 0.0 {
        sum_weighted / sum_weights
    } else {
        1000.0 // 默认值
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vad_detection() {
        // 创建包含语音和静音的测试数据
        let mut audio = vec![0.0f32; 16000]; // 1秒静音
        audio.extend(vec![0.5f32; 16000]); // 1秒语音
        audio.extend(vec![0.0f32; 16000]); // 1秒静音
        audio.extend(vec![0.8f32; 16000]); // 1秒语音

        let segments = detect_speech_segments(&audio, 0.1);
        assert_eq!(segments.len(), 2);

        assert_eq!(segments[0].0, 16000); // 第一个语音段开始
        assert_eq!(segments[0].1, 32000); // 第一个语音段结束
        assert_eq!(segments[1].0, 48000); // 第二个语音段开始
        assert_eq!(segments[1].1, 64000); // 第二个语音段结束
    }

    #[test]
    fn test_audio_features() {
        let audio = vec![0.5f32; 1024];
        let features = analyze_audio_features(&audio);

        assert!(features.energy > 0.0);
        assert!(features.duration > 0.0);
        assert!(features.zero_crossing_rate >= 0.0);
    }

    #[test]
    fn test_partitioner_creation() {
        let config = PartitionConfig::default();
        let partitioner = AudioPartitioner::new(config);

        assert_eq!(partitioner.stats.total_partitions, 0);
    }
}