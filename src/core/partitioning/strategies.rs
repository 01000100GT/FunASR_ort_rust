//! 音频分区策略
//!
//! 定义不同的音频分区算法和策略

use std::sync::Arc;
use crate::services::{ResamplingStrategy, ResamplingConfig};
use crate::infrastructure::error::{Result, FunASRError};

/// 音频分区策略
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PartitionStrategy {
    /// 固定大小分区
    FixedSize,
    /// 基于时间窗口的分区
    TimeWindow,
    /// 基于内容特征的自适应分区
    Adaptive,
    /// 基于VAD（语音活动检测）的智能分区
    VADBased,
    /// 混合策略（结合多种方法）
    Hybrid,
}

/// 分区配置
#[derive(Debug, Clone)]
pub struct PartitionConfig {
    /// 分区策略
    pub strategy: PartitionStrategy,
    /// 目标分区大小（样本数）
    pub target_partition_size: usize,
    /// 最小分区大小
    pub min_partition_size: usize,
    /// 最大分区大小
    pub max_partition_size: usize,
    /// 重叠大小（用于防止边界效应）
    pub overlap_size: usize,
    /// 重采样配置
    pub resampling_config: ResamplingConfig,
    /// VAD配置（仅VADBased策略使用）
    pub vad_threshold: f32,
    /// 最小静音长度（样本数）
    pub min_silence_length: usize,
    /// 并行度限制
    pub max_concurrent_partitions: usize,
}

impl Default for PartitionConfig {
    fn default() -> Self {
        Self {
            strategy: PartitionStrategy::Adaptive,
            target_partition_size: 16000 * 10, // 10秒 @ 16kHz
            min_partition_size: 16000 * 1,    // 1秒
            max_partition_size: 16000 * 60,   // 60秒
            overlap_size: 16000 * 1,          // 1秒重叠
            resampling_config: ResamplingConfig::default(),
            vad_threshold: 0.5,
            min_silence_length: 16000 * 1,   // 1秒静音
            max_concurrent_partitions: 8,
        }
    }
}

/// 音频分区
#[derive(Debug, Clone)]
pub struct AudioPartition {
    /// 分区ID
    pub id: usize,
    /// 音频数据
    pub audio_data: Arc<Vec<f32>>,
    /// 起始位置（样本索引）
    pub start_sample: usize,
    /// 结束位置（样本索引）
    pub end_sample: usize,
    /// 采样率
    pub sample_rate: u32,
    /// 分区权重（用于调度优先级）
    pub weight: f64,
    /// 预计处理时间（毫秒）
    pub estimated_processing_time_ms: f64,
    /// 元数据
    pub metadata: PartitionMetadata,
}

/// 分区元数据
#[derive(Debug, Clone, Default)]
pub struct PartitionMetadata {
    /// 是否包含语音
    pub contains_speech: bool,
    /// 音频能量级别
    pub energy_level: f32,
    /// 信噪比估计
    pub snr_estimate: Option<f32>,
    /// 音频复杂度指标
    pub complexity_score: f32,
    /// 重叠信息
    pub overlap_info: OverlapInfo,
}

/// 重叠信息
#[derive(Debug, Clone, Default)]
pub struct OverlapInfo {
    /// 前置重叠大小
    pub front_overlap: usize,
    /// 后置重叠大小
    pub back_overlap: usize,
    /// 是否是边界分区
    pub is_boundary: bool,
}

impl AudioPartition {
    /// 创建新的音频分区
    pub fn new(
        id: usize,
        audio_data: Arc<Vec<f32>>,
        start_sample: usize,
        end_sample: usize,
        sample_rate: u32,
    ) -> Self {
        let partition_length = end_sample - start_sample;
        let estimated_time = estimate_processing_time(partition_length, sample_rate);

        Self {
            id,
            audio_data,
            start_sample,
            end_sample,
            sample_rate,
            weight: calculate_partition_weight(partition_length),
            estimated_processing_time_ms: estimated_time,
            metadata: PartitionMetadata::default(),
        }
    }

    /// 获取分区长度（样本数）
    pub fn length(&self) -> usize {
        self.end_sample - self.start_sample
    }

    /// 获取分区长度（秒）
    pub fn duration_seconds(&self) -> f64 {
        self.length() as f64 / self.sample_rate as f64
    }

    /// 是否为空分区
    pub fn is_empty(&self) -> bool {
        self.length() == 0
    }

    /// 是否为小分区
    pub fn is_small(&self, threshold: usize) -> bool {
        self.length() < threshold
    }

    /// 是否为大分区
    pub fn is_large(&self, threshold: usize) -> bool {
        self.length() > threshold
    }

    /// 计算复杂度分数
    pub fn calculate_complexity(&self) -> f32 {
        let length_factor = (self.length() as f64 / 16000.0).ln_1p() as f32; // 相对于1秒的复杂度
        let energy_factor = self.metadata.energy_level;
        let speech_factor = if self.metadata.contains_speech { 1.5 } else { 1.0 };

        length_factor * energy_factor * speech_factor
    }

    /// 更新元数据
    pub fn update_metadata(&mut self) {
        if self.is_empty() {
            return;
        }

        // 计算能量级别
        let audio_slice = &self.audio_data[self.start_sample..self.end_sample];
        self.metadata.energy_level = calculate_energy(audio_slice);

        // 检测语音活动
        self.metadata.contains_speech = self.metadata.energy_level > 0.01;

        // 计算复杂度分数
        self.metadata.complexity_score = self.calculate_complexity();

        // 更新重叠信息
        self.update_overlap_info();
    }

    /// 更新重叠信息
    fn update_overlap_info(&mut self) {
        // 这里简化处理，实际应该根据配置计算
        self.metadata.overlap_info.front_overlap = self.start_sample.min(1600); // 0.1秒
        self.metadata.overlap_info.back_overlap = (self.audio_data.len() - self.end_sample).min(1600);
        self.metadata.overlap_info.is_boundary =
            self.start_sample == 0 || self.end_sample == self.audio_data.len();
    }

    /// 切分为更小的分区
    pub fn split(&self, split_points: &[usize]) -> Vec<AudioPartition> {
        if split_points.is_empty() {
            return vec![self.clone()];
        }

        let mut partitions = Vec::new();
        let mut last_point = self.start_sample;

        for &point in split_points {
            if point > last_point && point < self.end_sample {
                let partition = AudioPartition::new(
                    partitions.len(),
                    self.audio_data.clone(),
                    last_point,
                    point,
                    self.sample_rate,
                );
                partitions.push(partition);
                last_point = point;
            }
        }

        // 添加最后一段
        if last_point < self.end_sample {
            let partition = AudioPartition::new(
                partitions.len(),
                self.audio_data.clone(),
                last_point,
                self.end_sample,
                self.sample_rate,
            );
            partitions.push(partition);
        }

        partitions
    }

    /// 合并两个分区
    pub fn merge(&self, other: &AudioPartition) -> Result<AudioPartition> {
        // 检查是否可以合并
        if self.audio_data.as_ptr() != other.audio_data.as_ptr() ||
           self.sample_rate != other.sample_rate ||
           self.end_sample != other.start_sample {
            return Err(FunASRError::AudioError(
                "Cannot merge non-contiguous or incompatible partitions".to_string()
            ));
        }

        let merged = AudioPartition::new(
            self.id, // 保持第一个分区的ID
            self.audio_data.clone(),
            self.start_sample,
            other.end_sample,
            self.sample_rate,
        );

        Ok(merged)
    }
}

/// 估算处理时间（毫秒）
fn estimate_processing_time(length: usize, sample_rate: u32) -> f64 {
    let duration_seconds = length as f64 / sample_rate as f64;

    // 基于经验的处理时间估算
    // 假设1:1的处理时间比例，加上固定开销
    let base_time_ms = duration_seconds * 1000.0;
    let overhead_ms = 10.0; // 10ms固定开销

    base_time_ms + overhead_ms
}

/// 计算分区权重
fn calculate_partition_weight(length: usize) -> f64 {
    // 基于长度的权重计算
    // 长分区有更高的权重（更重要）
    (length as f64 / 16000.0).powf(0.8)
}

/// 计算音频能量
pub fn calculate_energy(audio_data: &[f32]) -> f32 {
    audio_data.iter().map(|&x| x * x).sum::<f32>() / audio_data.len() as f32
}

impl PartitionStrategy {
    /// 获取策略描述
    pub fn description(&self) -> &'static str {
        match self {
            PartitionStrategy::FixedSize => "固定大小分区：按固定样本数划分音频",
            PartitionStrategy::TimeWindow => "时间窗口分区：按固定时间长度划分音频",
            PartitionStrategy::Adaptive => "自适应分区：根据音频特征动态调整分区大小",
            PartitionStrategy::VADBased => "VAD智能分区：基于语音活动检测的智能分区",
            PartitionStrategy::Hybrid => "混合策略：结合多种方法的复合分区策略",
        }
    }

    /// 获取推荐的配置参数
    pub fn recommended_config(&self) -> PartitionConfig {
        let base_config = PartitionConfig::default();

        match self {
            PartitionStrategy::FixedSize => PartitionConfig {
                strategy: *self,
                target_partition_size: 16000 * 5, // 5秒
                min_partition_size: 16000 * 1,
                max_partition_size: 16000 * 15,
                overlap_size: 16000 * 1,
                ..base_config
            },

            PartitionStrategy::TimeWindow => PartitionConfig {
                strategy: *self,
                target_partition_size: 16000 * 10, // 10秒
                min_partition_size: 16000 * 2,
                max_partition_size: 16000 * 30,
                overlap_size: 16000 * 1,
                ..base_config
            },

            PartitionStrategy::Adaptive => PartitionConfig {
                strategy: *self,
                target_partition_size: 16000 * 8,  // 8秒
                min_partition_size: 16000 * 2,
                max_partition_size: 16000 * 20,
                overlap_size: 16000 * 2,
                ..base_config
            },

            PartitionStrategy::VADBased => PartitionConfig {
                strategy: *self,
                target_partition_size: 16000 * 6,  // 6秒
                min_partition_size: 16000 * 1,
                max_partition_size: 16000 * 25,
                overlap_size: 16000 * 1,
                vad_threshold: 0.3,
                min_silence_length: 16000 * 2,
                ..base_config
            },

            PartitionStrategy::Hybrid => PartitionConfig {
                strategy: *self,
                target_partition_size: 16000 * 7,  // 7秒
                min_partition_size: 16000 * 1,
                max_partition_size: 16000 * 18,
                overlap_size: 16000 * 1,
                vad_threshold: 0.4,
                ..base_config
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_partition_creation() {
        let audio_data = Arc::new(vec![1.0f32; 16000]); // 1秒 @ 16kHz
        let partition = AudioPartition::new(0, audio_data.clone(), 0, 16000, 16000);

        assert_eq!(partition.id, 0);
        assert_eq!(partition.length(), 16000);
        assert_eq!(partition.duration_seconds(), 1.0);
        assert!(!partition.is_empty());
    }

    #[test]
    fn test_partition_splitting() {
        let audio_data = Arc::new(vec![1.0f32; 32000]); // 2秒 @ 16kHz
        let partition = AudioPartition::new(0, audio_data, 0, 32000, 16000);

        let split_points = vec![8000, 16000, 24000];
        let sub_partitions = partition.split(&split_points);

        assert_eq!(sub_partitions.len(), 4);
        assert_eq!(sub_partitions[0].length(), 8000);
        assert_eq!(sub_partitions[1].length(), 8000);
        assert_eq!(sub_partitions[2].length(), 8000);
        assert_eq!(sub_partitions[3].length(), 8000);
    }

    #[test]
    fn test_partition_merge() {
        let audio_data = Arc::new(vec![1.0f32; 32000]);
        let partition1 = AudioPartition::new(0, audio_data.clone(), 0, 16000, 16000);
        let partition2 = AudioPartition::new(1, audio_data.clone(), 16000, 32000, 16000);

        let merged = partition1.merge(&partition2).unwrap();
        assert_eq!(merged.length(), 32000);
        assert_eq!(merged.start_sample, 0);
        assert_eq!(merged.end_sample, 32000);
    }
}