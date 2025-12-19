//! 特征提取模块测试
//!
//! 集中测试所有特征提取功能，确保实现正确性和性能指标。

use crate::core::features::{FeatureExtractorBuilder, WindowType, FeatureExtractor};
use crate::services::audio_processor::AudioData;
use ndarray::Array2;
use std::time::Instant;

/// 创建测试用的音频数据
pub fn create_test_audio(duration_ms: f64, sample_rate: u32) -> AudioData {
    let num_samples = (duration_ms * sample_rate as f64 / 1000.0) as usize;
    let samples: Vec<f32> = (0..num_samples)
        .map(|i| (i as f32 * 2.0 * std::f32::consts::PI / sample_rate as f32).sin() as f32)
        .collect();
    AudioData::new(samples, sample_rate, 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fbank_extractor_creation() {
        let config = FeatureExtractorBuilder::fbank()
            .sample_rate(16000)
            .fft_size(512)
            .num_mel_filters(80)
            .window_type(WindowType::Hamming)
            .build();

        assert!(config.is_ok());
    }

    #[test]
    fn test_fbank_feature_extraction() {
        let extractor = FeatureExtractorBuilder::fbank()
            .sample_rate(16000)
            .window_size(25.0)
            .hop_size(10.0)
            .num_mel_filters(80)
            .build()
            .expect("Failed to create FBank extractor");

        // 创建1秒的测试音频
        let audio = create_test_audio(1000.0, 16000);

        // 提取特征
        let features = extractor.extract(&audio)
            .expect("Failed to extract FBank features");

        // 验证特征维度
        let (num_frames, feature_dim) = features.dim();
        assert!(num_frames > 0, "Should have at least one frame");
        assert_eq!(feature_dim, 80, "Feature dimension should match num_mel_filters");

        // 估算期望的帧数
        let expected_frames = ((1000.0 - 25.0) / 10.0 + 1.0) as usize;
        assert!((num_frames as isize - expected_frames as isize).abs() <= 1,
               "Number of frames should be close to expected");
    }

    #[test]
    fn test_fbank_with_energy() {
        let extractor = FeatureExtractorBuilder::fbank()
            .sample_rate(16000)
            .num_mel_filters(80)
            .with_energy(true)
            .build()
            .expect("Failed to create FBank extractor");

        let audio = create_test_audio(1000.0, 16000);
        let features = extractor.extract(&audio)
            .expect("Failed to extract FBank features");

        let (num_frames, feature_dim) = features.dim();
        assert_eq!(feature_dim, 81, "Should have 80 mel filters + 1 energy feature");
    }

    #[test]
    fn test_fbank_different_window_types() {
        let audio = create_test_audio(500.0, 16000);

        for window_type in [
            WindowType::Hamming,
            WindowType::Hanning,
            WindowType::Rectangular,
            WindowType::Blackman,
        ] {
            let extractor = FeatureExtractorBuilder::fbank()
                .sample_rate(16000)
                .num_mel_filters(40)
                .window_type(window_type)
                .build()
                .expect("Failed to create extractor");

            let features = extractor.extract(&audio)
                .expect("Failed to extract features");

            let (num_frames, feature_dim) = features.dim();
            assert!(num_frames > 0);
            assert_eq!(feature_dim, 40);
        }
    }

    #[test]
    fn test_fbank_preemphasis() {
        let extractor_no_preemp = FeatureExtractorBuilder::fbank()
            .sample_rate(16000)
            .num_mel_filters(40)
            .preemphasis(0.0)
            .build()
            .expect("Failed to create extractor without preemphasis");

        let extractor_with_preemp = FeatureExtractorBuilder::fbank()
            .sample_rate(16000)
            .num_mel_filters(40)
            .preemphasis(0.97)
            .build()
            .expect("Failed to create extractor with preemphasis");

        let audio = create_test_audio(500.0, 16000);

        let features_no_preemp = extractor_no_preemp.extract(&audio).unwrap();
        let features_with_preemp = extractor_with_preemp.extract(&audio).unwrap();

        // 特征应该不同（预加重改变了信号）
        assert!(features_no_preemp != features_with_preemp);
    }

    #[test]
    fn test_fbank_batch_extraction() {
        let extractor = FeatureExtractorBuilder::fbank()
            .sample_rate(16000)
            .num_mel_filters(40)
            .build()
            .expect("Failed to create extractor");

        // 创建多个音频
        let audio1 = create_test_audio(500.0, 16000);
        let audio2 = create_test_audio(750.0, 16000);
        let audio3 = create_test_audio(1000.0, 16000);
        let batch = vec![audio1, audio2, audio3];

        // 批量提取
        let start_time = Instant::now();
        let batch_features = extractor.extract_batch(&batch)
            .expect("Failed to extract batch features");
        let batch_duration = start_time.elapsed();

        // 逐个提取
        let start_time = Instant::now();
        let individual_features: Vec<Array2<f32>> = batch.iter()
            .map(|audio| extractor.extract(audio).unwrap())
            .collect();
        let individual_duration = start_time.elapsed();

        // 验证结果相同
        assert_eq!(batch_features.len(), individual_features.len());
        for (batch_feat, indiv_feat) in batch_features.iter().zip(individual_features.iter()) {
            assert_eq!(batch_feat.dim(), indiv_feat.dim());
            // 比较数值（允许小的浮点误差）
            for i in 0..batch_feat.len() {
                assert!((batch_feat.as_slice().unwrap()[i] - indiv_feat.as_slice().unwrap()[i]).abs() < 1e-6);
            }
        }

        println!("Batch extraction: {:?}", batch_duration);
        println!("Individual extraction: {:?}", individual_duration);
    }

    #[test]
    fn test_fbank_performance() {
        let extractor = FeatureExtractorBuilder::fbank()
            .sample_rate(16000)
            .num_mel_filters(80)
            .build()
            .expect("Failed to create extractor");

        // 测试不同长度的音频
        for duration_ms in [100.0, 500.0, 1000.0, 5000.0] {
            let audio = create_test_audio(duration_ms, 16000);

            let start_time = Instant::now();
            let features = extractor.extract(&audio).unwrap();
            let duration = start_time.elapsed();

            let (num_frames, _) = features.dim();
            let real_time_factor = duration.as_secs_f64() / (duration_ms / 1000.0);

            println!("Audio: {:.0}ms, Frames: {}, Time: {:?}, RTF: {:.3}",
                    duration_ms, num_frames, duration, real_time_factor);

            // 验证实时性能（RTF < 0.1，即10倍实时速度）
            assert!(real_time_factor < 0.1,
                   "Real-time factor should be < 0.1, got {:.3}", real_time_factor);
        }
    }

    #[test]
    fn test_fbank_edge_cases() {
        let extractor = FeatureExtractorBuilder::fbank()
            .sample_rate(16000)
            .num_mel_filters(80)
            .build()
            .expect("Failed to create extractor");

        // 测试非常短的音频
        let short_audio = create_test_audio(10.0, 16000); // 10ms
        let result = extractor.extract(&short_audio);
        // 可能失败，因为音频太短无法形成一帧
        assert!(result.is_err() || result.unwrap().dim().0 <= 1);

        // 测试空音频
        let empty_audio = AudioData::new(vec![], 16000, 1);
        let result = extractor.extract(&empty_audio);
        assert!(result.is_err());

        // 测试单样本音频
        let single_sample = AudioData::new(vec![0.1], 16000, 1);
        let result = extractor.extract(&single_sample);
        assert!(result.is_err());
    }

    #[test]
    fn test_fbank_config_validation() {
        // 测试无效的采样率
        let result = FeatureExtractorBuilder::fbank()
            .sample_rate(0)
            .build();
        assert!(result.is_err());

        // 测试无效的FFT大小
        let result = FeatureExtractorBuilder::fbank()
            .sample_rate(16000)
            .fft_size(511) // 不是2的幂
            .build();
        assert!(result.is_err());

        // 测试无效的滤波器数量
        let result = FeatureExtractorBuilder::fbank()
            .sample_rate(16000)
            .num_mel_filters(0)
            .build();
        assert!(result.is_err());
    }
}

/// 性能基准测试
#[cfg(test)]
mod benchmarks {
    use super::*;
    use std::time::Instant;

    #[test]
    fn benchmark_fbank_extraction() {
        let extractor = FeatureExtractorBuilder::fbank()
            .sample_rate(16000)
            .num_mel_filters(80)
            .build()
            .expect("Failed to create extractor");

        // 测试不同长度的音频
        for duration_s in [0.1, 0.5, 1.0, 2.0, 5.0] {
            let audio = create_test_audio(duration_s * 1000.0, 16000);

            // 多次运行取平均
            let num_runs = if duration_s < 1.0 { 10 } else { 5 };
            let mut total_time = std::time::Duration::ZERO;

            for _ in 0..num_runs {
                let start_time = Instant::now();
                let features = extractor.extract(&audio).unwrap();
                let duration = start_time.elapsed();
                total_time += duration;

                // 验证特征维度
                let (num_frames, feature_dim) = features.dim();
                assert_eq!(feature_dim, 80);
                assert!(num_frames > 0);
            }

            let avg_time = total_time / num_runs as u32;
            let rtf = avg_time.as_secs_f64() / duration_s;

            println!("Duration: {:.1}s, Avg time: {:?}, RTF: {:.4}",
                    duration_s, avg_time, rtf);
        }
    }
}