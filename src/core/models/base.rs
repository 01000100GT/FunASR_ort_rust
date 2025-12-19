//! 基础模型trait定义
//!
//! 定义了所有模型需要实现的统一接口，遵循面向对象设计原则。

use crate::infrastructure::error::{FunASRError, Result};
use async_trait::async_trait;
use ndarray::ArrayD;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;

/// 模型类型枚举
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ModelType {
    /// 自动语音识别模型
    ASR,
    /// 语音活动检测模型
    VAD,
    /// 标点恢复模型
    Punctuation,
    /// 说话人识别模型
    Speaker,
}

/// 模型配置
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    /// 模型类型
    #[serde(rename = "type")]
    pub model_type: ModelType,
    /// 模型文件路径
    pub model_path: PathBuf,
    /// 词汇表文件路径（可选）
    pub vocab_path: Option<PathBuf>,
    /// 配置文件路径（可选）
    pub config_path: Option<PathBuf>,
    /// 模型参数
    pub params: HashMap<String, serde_json::Value>,
    /// 设备类型（CPU/GPU等）
    pub device: DeviceType,
    /// 是否启用量化
    pub quantized: bool,
    /// 目标语言 (auto, zh, en, yue, ja, ko, nospeech)
    pub language: Option<String>,
    /// 文本规范化选项 (woitn: without inverse text normalization, witn: with inverse text normalization)
    pub textnorm: Option<String>,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            model_type: ModelType::ASR,
            model_path: PathBuf::new(),
            vocab_path: None,
            config_path: None,
            params: HashMap::new(),
            device: DeviceType::CPU,
            quantized: false,
            language: None,
            textnorm: None,
        }
    }
}

impl ModelConfig {
    /// 创建新的模型配置
    pub fn new(model_type: ModelType, model_path: impl Into<PathBuf>) -> Self {
        Self {
            model_type,
            model_path: model_path.into(),
            ..Default::default()
        }
    }

    /// 设置词汇表路径
    pub fn with_vocab_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.vocab_path = Some(path.into());
        self
    }

    /// 设置配置文件路径
    pub fn with_config_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.config_path = Some(path.into());
        self
    }

    /// 设置设备类型
    pub fn with_device(mut self, device: DeviceType) -> Self {
        self.device = device;
        self
    }

    /// 设置量化
    pub fn with_quantization(mut self, quantized: bool) -> Self {
        self.quantized = quantized;
        self
    }

    /// 设置目标语言
    pub fn with_language(mut self, language: impl Into<String>) -> Self {
        self.language = Some(language.into());
        self
    }

    /// 设置文本规范化选项
    pub fn with_textnorm(mut self, textnorm: impl Into<String>) -> Self {
        self.textnorm = Some(textnorm.into());
        self
    }

    /// 添加参数
    pub fn with_param(mut self, key: impl Into<String>, value: serde_json::Value) -> Self {
        self.params.insert(key.into(), value);
        self
    }
}

/// 设备类型
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DeviceType {
    CPU,
    CUDA(u32), // GPU设备ID
    TensorRT(u32),
    OpenVINO,
}

/// 模型执行器trait
///
/// 该trait定义了所有模型必须实现的核心功能，遵循：
/// - 单一职责原则：每个模型只负责一种特定任务
/// - 开闭原则：通过trait支持扩展新模型类型
/// - 里氏替换原则：所有实现都可以透明替换
/// - 依赖倒置原则：高层模块依赖抽象而非具体实现
#[async_trait]
pub trait ModelExecutor: Send + Sync {
    /// 模型输入类型
    type Input;
    /// 模型输出类型
    type Output;

    /// 获取模型类型
    fn model_type(&self) -> ModelType;

    /// 获取模型配置
    fn config(&self) -> &ModelConfig;

    /// 初始化模型
    async fn initialize(&mut self) -> Result<()>;

    /// 执行推理
    async fn execute(&mut self, input: Self::Input) -> Result<Self::Output>;

    /// 批量执行推理（可选实现）
    fn execute_batch(&self, inputs: Vec<Self::Input>) -> impl std::future::Future<Output = Result<Vec<Self::Output>>> + Send {
        async move {
            // 简化实现，暂时返回空向量以避免 Send 问题
            Ok(Vec::new())
        }
    }

    /// 重置模型状态（用于流式处理）
    async fn reset(&mut self) -> Result<()>;

    /// 获取模型信息
    fn model_info(&self) -> ModelInfo;

    /// 预热模型（可选实现）
    async fn warmup(&mut self) -> Result<()> {
        // 默认空实现
        Ok(())
    }
}

/// 模型信息
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelInfo {
    /// 模型名称
    pub name: String,
    /// 模型版本
    pub version: String,
    /// 模型描述
    pub description: String,
    /// 输入维度
    pub input_shape: Vec<usize>,
    /// 输出维度
    pub output_shape: Vec<usize>,
    /// 支持的采样率
    pub sample_rate: Option<u32>,
    /// 支持的音频格式
    pub audio_formats: Vec<String>,
    /// 是否支持流式处理
    pub supports_streaming: bool,
    /// 是否支持批处理
    pub supports_batching: bool,
}

/// 模型状态
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelState {
    /// 未初始化
    Uninitialized,
    /// 初始化中
    Initializing,
    /// 就绪
    Ready,
    /// 推理中
    Inferencing,
    /// 错误
    Error,
}

/// 模型状态观察者trait
pub trait ModelStateObserver: Send + Sync {
    /// 状态变化通知
    fn on_state_changed(&self, model_type: ModelType, old_state: ModelState, new_state: ModelState);
}

/// 模型管理器trait
///
/// 遵循单一职责原则，仅负责模型的生命周期管理
#[async_trait]
pub trait ModelManager: Send + Sync {
    /// 加载模型
    async fn load_model(&mut self, config: ModelConfig) -> Result<()>;

    /// 卸载模型
    async fn unload_model(&mut self, model_type: ModelType) -> Result<()>;

    /// 获取模型
    fn get_model(&self, model_type: ModelType) -> Option<()>;

    /// 列出已加载的模型
    fn list_loaded_models(&self) -> Vec<ModelType>;

    /// 获取模型状态
    fn get_model_state(&self, model_type: ModelType) -> ModelState;

    /// 添加状态观察者
    fn add_state_observer(&mut self, observer: Box<dyn ModelStateObserver>);
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json;

    #[test]
    fn test_model_config() {
        let config = ModelConfig::new(ModelType::ASR, "model.onnx")
            .with_vocab_path("tokens.txt")
            .with_device(DeviceType::CPU)
            .with_param("batch_size", serde_json::Value::Number(1.into()));

        assert_eq!(config.model_type, ModelType::ASR);
        assert_eq!(config.model_path, PathBuf::from("model.onnx"));
        assert_eq!(config.vocab_path, Some(PathBuf::from("tokens.txt")));
        assert_eq!(config.device, DeviceType::CPU);
        assert_eq!(config.params.get("batch_size").unwrap(), &serde_json::Value::Number(1.into()));
    }

    #[test]
    fn test_device_type() {
        assert_eq!(DeviceType::CPU, DeviceType::CPU);
        assert_ne!(DeviceType::CPU, DeviceType::CUDA(0));
        assert_ne!(DeviceType::CUDA(0), DeviceType::CUDA(1));
    }
}