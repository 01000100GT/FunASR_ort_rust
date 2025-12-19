//! Cam++ 说话人识别模型实现
//!
//! Cam++ (Context-aware Masking) 是一种高性能的说话人嵌入模型，
//! 用于提取语音的声纹特征（Embedding），是说话人分离（Diarization）的核心组件。

use crate::core::inference::onnx_runtime::ONNXRuntime;
use crate::core::models::base::{ModelConfig, ModelExecutor, ModelInfo, ModelState, ModelType};
use crate::infrastructure::error::{FunASRError, Result};
use async_trait::async_trait;
use ndarray::{Array2, Axis};
use tokio::sync::RwLock;
use tracing::info;

/// Cam++ 模型实现
pub struct CampplusModel {
    /// 模型配置
    config: ModelConfig,
    /// ONNX运行时
    runtime: Option<ONNXRuntime>,
    /// 模型状态
    state: RwLock<ModelState>,
    /// 模型信息
    model_info: ModelInfo,
    /// Embedding 维度
    embedding_dim: usize,
}

impl CampplusModel {
    /// 创建新的 Cam++ 模型实例
    pub fn new(config: ModelConfig) -> Self {
        let model_info = ModelInfo {
            name: "Cam++".to_string(),
            version: "1.0".to_string(),
            description: "Speaker Embedding Extraction Model".to_string(),
            input_shape: vec![1, 80, 200], // batch, frames, features (approx)
            output_shape: vec![1, 192],    // batch, embedding_dim
            sample_rate: Some(16000),
            audio_formats: vec!["WAV".to_string()],
            supports_streaming: false,
            supports_batching: true,
        };

        Self {
            config,
            runtime: None,
            state: RwLock::new(ModelState::Uninitialized),
            model_info,
            embedding_dim: 192, // Cam++ 输出通常是 192 或 512，这里假设 192
        }
    }

    /// 设置模型状态
    async fn set_state(&self, new_state: ModelState) {
        let mut state = self.state.write().await;
        *state = new_state;
    }

    /// 提取声纹特征 (Embedding)
    /// 
    /// 输入: FBank 特征 [frames, 80]
    /// 输出: Embedding 向量 [192]
    pub async fn extract_embedding(&mut self, features: &[f32]) -> Result<Vec<f32>> {
        self.set_state(ModelState::Inferencing).await;

        let runtime = self.runtime.as_mut()
            .ok_or_else(|| FunASRError::InferenceError("Cam++ model not initialized".to_string()))?;

        // 构造输入 Tensor
        // Cam++ 输入通常是 [batch, frames, feature_dim]
        // 注意：FBank 特征通常是 [frames, 80]
        // 这里我们需要将其 reshape 为 [1, frames, 80]
        
        let feature_dim = 80;
        let frames = features.len() / feature_dim;
        
        if features.len() % feature_dim != 0 {
            return Err(FunASRError::InferenceError(format!(
                "Features length {} is not divisible by feature_dim {}", 
                features.len(), feature_dim
            )));
        }

        let input_shape = vec![1, frames, feature_dim];
        let input_array = ndarray::Array::from_shape_vec(input_shape, features.to_vec())
            .map_err(|e| FunASRError::InferenceError(format!("Failed to create input array: {}", e)))?;

        // 运行推理
        // Cam++ 可能只需要一个输入 "speech"
        let outputs = runtime.run(vec![input_array]).await?;

        if outputs.is_empty() {
            return Err(FunASRError::InferenceError("No output from Cam++ model".to_string()));
        }

        // 获取 Embedding
        let embedding = &outputs[0];
        // 假设输出是 [1, 192]
        // 需要归一化吗？通常 Cam++ 输出已经是 Embedding，但为了余弦相似度计算，
        // 最好进行 L2 归一化。
        
        let raw_embedding = embedding.as_slice().ok_or_else(|| 
            FunASRError::InferenceError("Failed to get embedding slice".to_string())
        )?;
        
        // L2 归一化
        let norm: f32 = raw_embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
        let normalized_embedding: Vec<f32> = raw_embedding.iter().map(|x| x / (norm + 1e-6)).collect();

        self.set_state(ModelState::Ready).await;
        Ok(normalized_embedding)
    }
}

#[async_trait]
impl ModelExecutor for CampplusModel {
    type Input = Vec<f32>; // FBank features
    type Output = Vec<f32>; // Embedding

    fn model_type(&self) -> ModelType {
        ModelType::Speaker // 需要在 ModelType 中添加 Speaker
    }

    fn config(&self) -> &ModelConfig {
        &self.config
    }

    async fn initialize(&mut self) -> Result<()> {
        self.set_state(ModelState::Initializing).await;
        info!("Initializing Cam++ model...");

        let mut runtime = ONNXRuntime::new()?;
        runtime.load_model(&self.config.model_path.to_string_lossy()).await?;
        self.runtime = Some(runtime);

        self.set_state(ModelState::Ready).await;
        info!("Cam++ model initialized successfully");
        Ok(())
    }

    async fn execute(&mut self, input: Self::Input) -> Result<Self::Output> {
        self.extract_embedding(&input).await
    }

    async fn reset(&mut self) -> Result<()> {
        self.set_state(ModelState::Ready).await;
        Ok(())
    }
    
    fn model_info(&self) -> ModelInfo {
        self.model_info.clone()
    }
}
