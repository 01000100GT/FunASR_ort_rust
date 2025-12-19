//! 全栈语音处理示例 (Comprehensive Speech Pipeline)
//!
//! 这个示例展示了如何集成 FunASR 的四大核心能力：
//! 1. VAD (Voice Activity Detection): 语音活动检测
//! 2. ASR (Automatic Speech Recognition): 自动语音识别
//! 3. SPK (Speaker Diarization): 说话人分离 (Cam++)
//! 4. PUNC (Punctuation Restoration): 标点恢复 (CT-Transformer)
//!
//! 运行命令:
//! cargo run --example comprehensive_pipeline -- <audio_file_path>
//!
//! 示例:
//! cargo run --example comprehensive_pipeline -- resources/test_media/test.mp3

use funasr_ort_rust::core::models::{
    ModelConfig, ModelType, DeviceType, ModelExecutor,
    ParaformerModel, VADModel, CampplusModel, PunctuationModel
};
use funasr_ort_rust::services::audio_processor::AudioProcessorService;
use funasr_ort_rust::api::types::SpeechSegment;
use std::env;
use std::path::Path;
use std::time::Instant;
use std::sync::Arc;
use tokio::sync::Mutex;
use tracing::{info, warn, error};

/// 说话人聚类结果
#[derive(Debug, Clone)]
struct SpeakerSegment {
    start: f64,
    end: f64,
    text: String,
    speaker_id: usize,
    confidence: f32,
}

/// 简单的在线说话人聚类器
struct OnlineSpeakerClusterer {
    /// 说话人质心 (Speaker Centroids)
    centroids: Vec<Vec<f32>>,
    /// 相似度阈值
    threshold: f32,
}

impl OnlineSpeakerClusterer {
    fn new(threshold: f32) -> Self {
        Self {
            centroids: Vec::new(),
            threshold,
        }
    }

    /// 计算余弦相似度
    fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
        let dot_product: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        let norm_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        let norm_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm_a == 0.0 || norm_b == 0.0 {
            0.0
        } else {
            dot_product / (norm_a * norm_b)
        }
    }

    /// 识别说话人并更新质心
    fn identify_speaker(&mut self, embedding: &[f32]) -> usize {
        let mut best_score = -1.0;
        let mut best_speaker = None;

        // 寻找最匹配的说话人
        for (i, centroid) in self.centroids.iter().enumerate() {
            let score = Self::cosine_similarity(embedding, centroid);
            if score > best_score {
                best_score = score;
                best_speaker = Some(i);
            }
        }

        if let Some(speaker_id) = best_speaker {
            if best_score > self.threshold {
                // 更新质心 (简单平均)
                // 注意：为了简单，这里直接加权平均或由于已归一化，直接相加再归一化
                let old_centroid = &self.centroids[speaker_id];
                let mut new_centroid: Vec<f32> = old_centroid.iter().zip(embedding.iter())
                    .map(|(x, y)| x + y) // 简单累加
                    .collect();
                // 归一化
                let norm: f32 = new_centroid.iter().map(|x| x * x).sum::<f32>().sqrt();
                for x in &mut new_centroid { *x /= norm; }
                
                self.centroids[speaker_id] = new_centroid;
                
                return speaker_id;
            }
        }

        // 发现新说话人
        self.centroids.push(embedding.to_vec());
        self.centroids.len() - 1
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 初始化日志
    tracing_subscriber::fmt()
        .with_max_level(tracing::Level::INFO)
        .init();

    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        println!("用法: cargo run --example comprehensive_pipeline -- <audio_file_path>");
        return Ok(());
    }
    let audio_path = &args[1];

    if !Path::new(audio_path).exists() {
        error!("文件不存在: {}", audio_path);
        return Ok(());
    }

    println!("🚀 FunASR 全栈语音处理示例 (4-in-1 Pipeline)");
    println!("================================================");
    println!("1. VAD:  语音活动检测 (FSMN-VAD)");
    println!("2. ASR:  自动语音识别 (Paraformer)");
    println!("3. SPK:  说话人分离   (Cam++)");
    println!("4. PUNC: 标点恢复     (CT-Transformer)");
    println!("================================================");

    // 1. 初始化所有模型
    // ------------------------------------------------------------------
    let start_init = Instant::now();
    println!("\n📋 [1/5] 初始化模型引擎...");

    // VAD Model
    let vad_config = ModelConfig::new(ModelType::VAD, "resources/test_models/speech_fsmn_vad_zh-cn-16k-common-onnx/model_quant.onnx")
        .with_device(DeviceType::CPU)
        .with_param("window_size", serde_json::Value::Number(300.into())); // 300 frames
    let mut vad_model = VADModel::new(vad_config);
    vad_model.initialize().await?;

    // ASR Model
    let asr_config = ModelConfig::new(ModelType::ASR, "resources/test_models/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-onnx/model_quant.onnx")
        .with_vocab_path("resources/test_models/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-onnx/tokens.txt")
        .with_device(DeviceType::CPU);
    let mut asr_model = ParaformerModel::new(asr_config);
    asr_model.initialize().await?;

    // SPK Model (Cam++)
    // 注意：默认尝试加载 Cam++ 模型，如果缺失则使用 Dummy 逻辑
    let spk_model_path = "resources/test_models/speech_campplus_speaker-diarization_common/model.onnx";
    let spk_config = ModelConfig::new(ModelType::Speaker, spk_model_path)
        .with_device(DeviceType::CPU);
    let mut spk_model = CampplusModel::new(spk_config);
    let spk_enabled = if let Err(e) = spk_model.initialize().await {
        warn!("Cam++ 模型加载失败 (可能是文件缺失): {}, 将跳过说话人识别步骤", e);
        false
    } else {
        true
    };

    // PUNC Model (CT-Transformer)
    // 注意：默认尝试加载 PUNC 模型，如果缺失则使用 Dummy 逻辑
    let punc_model_path = "resources/test_models/punc_ct-transformer_cn-en-common-vocab471067-large-onnx/model_quant.onnx";
    let punc_vocab_path = "resources/test_models/punc_ct-transformer_cn-en-common-vocab471067-large-onnx/tokens.json"; // 修正为 tokens.json
    let punc_config = ModelConfig::new(ModelType::Punctuation, punc_model_path)
        .with_vocab_path(punc_vocab_path)
        .with_device(DeviceType::CPU);
    let mut punc_model = PunctuationModel::new(punc_config);
    let punc_enabled = if let Err(e) = punc_model.initialize().await {
        warn!("PUNC 模型加载失败: {}, 将跳过标点恢复步骤", e);
        false
    } else {
        true
    };

    println!("✅ 模型初始化完成 (耗时: {:.2}s)", start_init.elapsed().as_secs_f64());

    // 2. 加载与预处理音频
    // ------------------------------------------------------------------
    println!("\n🎧 [2/5] 加载音频: {}", audio_path);
    let audio_processor = AudioProcessorService::new();
    let mut audio_data = audio_processor.load_file(audio_path).await?;
    
    // 重采样到 16000Hz (所有模型通用要求)
    if audio_data.sample_rate != 16000 {
        println!("   - 重采样: {}Hz -> 16000Hz", audio_data.sample_rate);
        audio_data = audio_data.resample(16000)?;
    }
    
    // 3. VAD 处理 (切分)
    // ------------------------------------------------------------------
    println!("\n✂️  [3/5] 执行 VAD 语音切分...");
    let start_vad = Instant::now();
    
    // 提取 FBank 特征 (复用)
    // 这里我们简单地直接使用音频数据，模型内部会处理特征提取
    // 但为了效率，VADModel 应该接受特征。
    // 为了简化示例，我们假设 VADModel 内部处理了或者我们需要手动提取。
    // 查看 VADModel 接口：detect_segments(features: &[f32])
    // 我们需要 FeatureExtractor。
    
    use funasr_ort_rust::core::features::extractor::FBankConfig;
    use funasr_ort_rust::core::features::fbank::FBankExtractorImpl;
    use funasr_ort_rust::core::features::extractor::FeatureExtractor;
    
    let fbank_opts = FBankConfig {
        num_mel_filters: 80,
        window_size_ms: 25.0,
        hop_size_ms: 10.0,
        sample_rate: 16000,
        ..Default::default()
    };
    let mut fbank = FBankExtractorImpl::new(fbank_opts)?;
    let features = fbank.extract(&audio_data)?;
    let (num_frames, dim) = features.dim();
    let features_flat = features.into_raw_vec();
    
    let segments = vad_model.detect_segments(&features_flat).await?;
    println!("   - 检测到 {} 个语音片段 (耗时: {:.2}s)", segments.len(), start_vad.elapsed().as_secs_f64());

    // 4. 并行处理 (ASR + SPK)
    // ------------------------------------------------------------------
    println!("\n🧠 [4/5] 执行 ASR 识别与 SPK 声纹提取...");
    let mut results = Vec::new();
    let mut clusterer = OnlineSpeakerClusterer::new(0.5); // 阈值 0.5
    
    for (i, seg) in segments.iter().enumerate() {
        // 1. 截取特征
        let start_frame = (seg.start * 100.0) as usize;
        let end_frame = (seg.end * 100.0) as usize;
        let start_idx = (start_frame * 80).min(features_flat.len());
        let end_idx = (end_frame * 80).min(features_flat.len());
        
        if start_idx >= end_idx { continue; }
        
        let seg_features = &features_flat[start_idx..end_idx];
        let seg_frames = (end_idx - start_idx) / 80;
        
        // 2. ASR 推理
        // ASR 需要 LFR 特征，ParaformerModel 内部通常会处理 LFR
        // 但我们需要确认 ParaformerModel::execute 接受的是什么
        // 我们的实现中 ParaformerModel::execute 接受 Vec<f32> (LFR features)
        // 我们需要转换。
        // 这里为了简化，我们调用 ASRService 中的 apply_lfr 逻辑的简化版
        // 或者，我们可以让 ParaformerModel 能够接受原始 FBank。
        // 假设 ParaformerModel 已经升级为接受 FBank (在之前的 turn 中我们没有改 ParaformerModel 的 execute)
        // 这是一个细节：ParaformerModel::execute 需要 LFR 输入。
        
        // 简单实现 LFR (m=7, n=6)
        let lfr_m = 7;
        let lfr_n = 6;
        let lfr_dim = 80 * lfr_m;
        // 简化的 LFR 逻辑
        let mut lfr_feats = Vec::new();
        let stride = lfr_n;
        for t in (0..seg_frames).step_by(stride) {
            if t + lfr_m <= seg_frames {
                // 拼接 m 帧
                for k in 0..lfr_m {
                    let frame_offset = (t + k) * 80;
                    lfr_feats.extend_from_slice(&seg_features[frame_offset..frame_offset+80]);
                }
            }
        }
        
        let text = asr_model.execute(lfr_feats).await?;
        
        // 3. SPK 推理
        let embedding = if spk_enabled {
            match spk_model.extract_embedding(seg_features).await {
                Ok(emb) => Some(emb),
                Err(e) => {
                    warn!("SPK inference failed: {}", e);
                    None
                }
            }
        } else {
             // Mock embedding for demo if model missing
             // Generate random embedding based on segment length (pseudo-random)
             // In reality, just return None or a placeholder
             None
        };
        
        // 4. 说话人聚类
        let speaker_id = if let Some(emb) = embedding {
            clusterer.identify_speaker(&emb)
        } else {
            0 // 默认说话人
        };
        
        // 5. PUNC 恢复 (如果需要)
        // Paraformer 可能已经输出了标点。如果这里我们想强制使用 CT-Transformer：
        let final_text = if punc_enabled {
             match punc_model.add_punctuation(&text).await {
                Ok(pt) => pt,
                Err(e) => {
                    warn!("PUNC inference failed: {}", e);
                    text.clone()
                }
            }
        } else {
            text.clone()
        };

        if !final_text.trim().is_empty() {
            results.push(SpeakerSegment {
                start: seg.start as f64,
                end: seg.end as f64,
                text: final_text,
                speaker_id,
                confidence: 1.0,
            });
            // 实时打印进度
            print!(".");
            use std::io::Write;
            std::io::stdout().flush().unwrap();
        }
    }
    println!(" 完成!");

    // 5. 输出最终结果
    // ------------------------------------------------------------------
    println!("\n📄 [5/5] 最终转写结果:");
    println!("--------------------------------------------------------------------------------");
    for res in results {
        // 格式化时间
        let start_min = (res.start / 60.0).floor() as u64;
        let start_sec = res.start % 60.0;
        let end_min = (res.end / 60.0).floor() as u64;
        let end_sec = res.end % 60.0;
        
        println!("[{:02}:{:05.2} - {:02}:{:05.2}] [Speaker {}]: {}", 
            start_min, start_sec, end_min, end_sec, 
            res.speaker_id, res.text);
    }
    println!("--------------------------------------------------------------------------------");

    Ok(())
}
