//! Paraformer ASR模型实现
//!
//! Paraformer是阿里巴巴提出的非自回归端到端语音识别模型，
//! 具有高精度、低延迟的特点。

use crate::core::inference::onnx_runtime::ONNXRuntime;
use crate::core::models::base::{DeviceType, ModelConfig, ModelExecutor, ModelInfo, ModelState, ModelType};
use crate::infrastructure::error::{FunASRError, Result};
use async_trait::async_trait;
use ndarray::ArrayD;
use ort::value::Value;
use std::collections::HashMap;
use std::path::PathBuf;
use tokio::sync::RwLock;
use tracing::{debug, error, info, warn};

use crate::core::models::sensevoice::{get_language_id, get_textnorm_id};

/// Paraformer模型实现
pub struct ParaformerModel {
    /// 模型配置
    config: ModelConfig,
    /// ONNX运行时
    runtime: Option<ONNXRuntime>,
    /// 模型状态
    state: RwLock<ModelState>,
    /// 词汇表
    vocab: RwLock<Option<Vec<String>>>,
    /// 模型信息
    model_info: ModelInfo,
}

impl ParaformerModel {
    /// 创建新的Paraformer模型实例
    pub fn new(config: ModelConfig) -> Self {
        let model_info = ModelInfo {
            name: "Paraformer".to_string(),
            version: "1.0".to_string(),
            description: "Paraformer non-autoregressive end-to-end ASR model".to_string(),
            input_shape: vec![1, 560], // 典型的FBank特征维度
            output_shape: vec![1, 1000], // 假设最大输出长度
            sample_rate: Some(16000),
            audio_formats: vec!["WAV".to_string(), "FLAC".to_string()],
            supports_streaming: true,
            supports_batching: true,
        };

        Self {
            config,
            runtime: None,
            state: RwLock::new(ModelState::Uninitialized),
            vocab: RwLock::new(None),
            model_info,
        }
    }

    /// 加载词汇表
    async fn load_vocab(&self) -> Result<()> {
        if let Some(vocab_path) = &self.config.vocab_path {
            info!("Loading vocabulary from: {:?}", vocab_path);

            let vocab_content = tokio::fs::read_to_string(vocab_path).await
                .map_err(|e| FunASRError::ModelLoadError(format!("Failed to read vocab file: {}", e)))?;

            let mut vocab_map = HashMap::new();
            let mut vocab_list = vec!["<blank>".to_string(); 1000]; // 预分配足够空间

            for line in vocab_content.lines() {
                if let Some((token, id_str)) = line.split_once(' ') {
                    if let Ok(id) = id_str.parse::<usize>() {
                        vocab_map.insert(token.to_string(), id);
                        // 确保词汇表足够大
                        if vocab_list.len() <= id {
                            vocab_list.resize(id + 1, "<unk>".to_string());
                        }
                        vocab_list[id] = token.to_string();
                    }
                }
            }

            *self.vocab.write().await = Some(vocab_list);
            info!("Vocabulary loaded successfully: {} tokens", vocab_map.len());
        }

        Ok(())
    }

    /// 解码模型输出为文本
    async fn decode_output(&self, output: ArrayD<f32>) -> Result<String> {
        let vocab_guard = self.vocab.read().await;
        let vocab = vocab_guard.as_ref()
            .ok_or_else(|| FunASRError::InferenceError("Vocabulary not loaded".to_string()))?;

        // 假设输出是logits，需要取argmax
        let output_shape = output.shape();
        if output_shape.len() != 3 {
            return Err(FunASRError::InferenceError(
                format!("Unexpected output shape: {:?}", output_shape)
            ));
        }

        let (batch_size, seq_len, vocab_size) = (output_shape[0], output_shape[1], output_shape[2]);

        if batch_size != 1 {
            return Err(FunASRError::InferenceError(
                "Only batch size 1 is supported".to_string()
            ));
        }

        let mut result = Vec::new();
        let mut last_token = None;

        for t in 0..seq_len {
            let mut max_prob = f32::NEG_INFINITY;
            let mut best_token = 0;

            for v in 0..vocab_size {
                let prob = output[[0, t, v]];
                if prob > max_prob {
                    max_prob = prob;
                    best_token = v;
                }
            }

            // 跳过重复token和blank token
            if Some(best_token) != last_token && best_token != 0 {
                if let Some(token) = vocab.get(best_token) {
                    // 处理语言标签清洗: <|zh|>, <|en|>, <|yue|>, <|ja|>, <|ko|>, <|nospeech|> -> <|lang|>
                    // SenseVoice输出可能包含这些特殊标记
                    let cleaned_token = if token.starts_with("<|") && token.ends_with("|>") {
                         match token.as_str() {
                             "<|zh|>" | "<|en|>" | "<|yue|>" | "<|ja|>" | "<|ko|>" | "<|nospeech|>" => {
                                 // 可以在这里选择保留为统一的 <|lang|> 或者直接忽略
                                 // 这里我们遵循 Python 版 postprocess_utils.py 的逻辑，替换为 <|lang|>
                                 // 但通常作为文本输出时，用户可能不希望看到这些标签，除非是专门做语种识别
                                 // 为了通用性，我们暂时保留原始标签，由上层业务决定是否清洗
                                 // 或者如果它是纯控制符，我们可以选择跳过
                                 
                                 // 策略调整：如果是SenseVoice模型，这些是控制符，不应作为文本内容输出
                                 // 但如果是 Paraformer，<unk> 等也是 <> 包裹
                                 // 简单策略：如果是已知语言标签，则跳过（或者替换为空）
                                 // 这里我们选择跳过已知语言标签，以免污染转写结果
                                 continue; 
                             },
                             _ => token
                         }
                    } else {
                        token
                    };

                    if !cleaned_token.starts_with('<') && !cleaned_token.is_empty() {
                        result.push(cleaned_token.clone());
                    }
                }
            }

            last_token = Some(best_token);
        }

        Ok(result.join(""))
    }

    /// 设置模型状态
    async fn set_state(&self, new_state: ModelState) {
        let mut state = self.state.write().await;
        let old_state = *state;
        *state = new_state;

        debug!("Model state changed: {:?} -> {:?}", old_state, new_state);
    }

    /// 获取模型信息
    pub fn get_model_info(&self) -> Result<ModelInfo> {
        Ok(self.model_info.clone())
    }
}

#[async_trait]
impl ModelExecutor for ParaformerModel {
    type Input = Vec<f32>;
    type Output = String;

    fn model_type(&self) -> ModelType {
        ModelType::ASR
    }

    fn config(&self) -> &ModelConfig {
        &self.config
    }

    async fn initialize(&mut self) -> Result<()> {
        self.set_state(ModelState::Initializing).await;

        info!("Initializing Paraformer model...");

        // 创建ONNX运行时
        let mut runtime = ONNXRuntime::new()?;

        // 加载模型
        runtime.load_model(&self.config.model_path.to_string_lossy()).await?;

        // 加载词汇表
        self.load_vocab().await?;

        self.runtime = Some(runtime);

        self.set_state(ModelState::Ready).await;

        info!("Paraformer model initialized successfully");

        Ok(())
    }

    async fn execute(&mut self, input: Self::Input) -> Result<Self::Output> {
        self.set_state(ModelState::Inferencing).await;

        let runtime = self.runtime.as_mut()
            .ok_or_else(|| FunASRError::InferenceError("Model not initialized".to_string()))?;

        // 准备输入数据
        // 假设输入是展平的特征向量 [frames * feature_dim]
        // Paraformer通常期望 [Batch=1, Frames, FeatureDim]
        // 这里我们尝试自动推断维度，优先假设 feature_dim=80 (FBank) 或 560 (LFR)
        
        let feature_dim = if input.len() % 560 == 0 && input.len() > 0 {
            560
        } else if input.len() % 80 == 0 && input.len() > 0 {
            80
        } else {
            // 如果都不能整除，回退到原始行为（可能是原始音频）
            input.len()
        };
        
        let frames = input.len() / feature_dim;
        let input_shape = vec![1, frames, feature_dim];
        
        debug!("Input shape: {:?}", input_shape);
        
        let speech_array = ndarray::Array::from_shape_vec(input_shape, input)
            .map_err(|e| FunASRError::InferenceError(format!("Failed to create input array: {}", e)))?;

        // 构造speech_lengths输入 (int32)
        let speech_lengths = ndarray::Array::from_elem(vec![1], frames as i32);

        // 准备输入Map
        let mut input_map = HashMap::new();
        // 注意：这里硬编码了输入名称，实际应该从模型元数据获取
        // 但Paraformer标准输入名通常是 "speech" 和 "speech_lengths"
        input_map.insert("speech".to_string(), Value::from_array(speech_array)?.into());
        input_map.insert("speech_lengths".to_string(), Value::from_array(speech_lengths)?.into());

        // 处理 SenseVoice 模型的额外输入 (language, textnorm)
        if let Some(lang) = &self.config.language {
            let lang_id = get_language_id(lang);
            debug!("Adding language input: {} -> {}", lang, lang_id);
            let language_array = ndarray::Array::from_elem(vec![1], lang_id);
            input_map.insert("language".to_string(), Value::from_array(language_array)?.into());
        }

        if let Some(norm) = &self.config.textnorm {
            let norm_id = get_textnorm_id(norm);
            debug!("Adding textnorm input: {} -> {}", norm, norm_id);
            let textnorm_array = ndarray::Array::from_elem(vec![1], norm_id);
            input_map.insert("textnorm".to_string(), Value::from_array(textnorm_array)?.into());
        }

        // 执行推理
        let outputs = runtime.run_with_inputs(input_map).await?;

        if outputs.is_empty() {
            return Err(FunASRError::InferenceError("No output from model".to_string()));
        }

        // 解码输出
        let result = self.decode_output(outputs[0].clone()).await?;

        self.set_state(ModelState::Ready).await;

        Ok(result)
    }

    async fn reset(&mut self) -> Result<()> {
        debug!("Resetting Paraformer model state");

        // 对于Paraformer，重置主要是清理内部状态
        // 如果模型有缓存的状态，在这里清理

        self.set_state(ModelState::Ready).await;
        Ok(())
    }

    fn model_info(&self) -> ModelInfo {
        self.model_info.clone()
    }

    async fn warmup(&mut self) -> Result<()> {
        info!("Warming up Paraformer model...");

        // 创建虚拟输入进行预热 (100 frames * 560 dim)
        // 增加帧数以避免下采样导致维度为0的问题
        let dummy_input = vec![0.0f32; 100 * 560];

        // 执行几次推理以预热模型
        for i in 0..3 {
            debug!("Warmup iteration {}", i + 1);
            let _ = self.execute(dummy_input.clone()).await;
        }

        info!("Model warmup completed");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::models::base::DeviceType;

    #[test]
    fn test_paraformer_model_creation() {
        let config = ModelConfig::new(
            ModelType::ASR,
            "resources/test_models/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-onnx/model_quant.onnx"
        )
        .with_vocab_path("resources/test_models/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-onnx/tokens.txt")
        .with_device(DeviceType::CPU);

        let model = ParaformerModel::new(config);

        assert_eq!(model.model_type(), ModelType::ASR);
        assert_eq!(model.model_info().name, "Paraformer");
        assert!(model.model_info().supports_streaming);
    }

    #[tokio::test]
    async fn test_model_state_transitions() {
        let config = ModelConfig::new(ModelType::ASR, "dummy_path.onnx");
        let mut model = ParaformerModel::new(config);

        // 初始状态应该是未初始化
        {
            let state = model.state.read().await;
            assert_eq!(*state, ModelState::Uninitialized);
        }

        // 重置状态（即使未初始化也应该工作）
        model.reset().await.unwrap();

        {
            let state = model.state.read().await;
            assert_eq!(*state, ModelState::Ready);
        }
    }
}