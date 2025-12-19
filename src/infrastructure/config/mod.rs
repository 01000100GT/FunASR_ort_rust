//! 配置管理模块
//!
//! 实现了灵活的配置管理系统，支持多种配置源和环境变量覆盖

pub mod parser;
pub mod validator;

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;

/// 配置管理器
///
/// 实现了以下设计模式：
/// - 单例模式：全局唯一的配置管理器
/// - 策略模式：支持不同的配置源（文件、环境变量、命令行等）
/// - 建造者模式：提供流畅的配置构建API
pub struct ConfigManager {
    config: FunASRConfig,
    sources: HashMap<String, Box<dyn ConfigSource>>,
    validator: validator::ConfigValidator,
}

/// 配置源trait
///
/// 遵循开闭原则：可以添加新的配置源而不修改现有代码
/// 遵循依赖倒置原则：高层模块依赖于ConfigSource抽象
pub trait ConfigSource: Send + Sync {
    fn load(&self) -> Result<HashMap<String, String>, ConfigError>;
    fn name(&self) -> &str;
    fn priority(&self) -> u8; // 优先级，数值越大优先级越高
}

/// FunASR主配置结构
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunASRConfig {
    /// 运行时配置
    pub runtime: RuntimeConfig,
    /// 模型配置
    pub models: ModelConfigGroup,
    /// 音频处理配置
    pub audio: AudioProcessingConfig,
    /// 性能优化配置
    pub performance: PerformanceConfig,
    /// 日志配置
    pub logging: LoggingConfig,
}

/// 运行时配置
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeConfig {
    /// 工作线程数
    pub worker_threads: Option<usize>,
    /// 最大并发任务数
    pub max_concurrent_tasks: usize,
    /// 任务队列大小
    pub task_queue_size: usize,
    /// 超时设置（秒）
    pub timeout_seconds: u64,
}

/// 模型配置组
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfigGroup {
    /// 模型根目录
    pub model_root_dir: String,
    /// 模型缓存目录
    pub model_cache_dir: Option<String>,
    /// Paraformer模型配置
    pub paraformer: ParaformerConfig,
    /// VAD模型配置
    pub vad: Option<VADConfig>,
    /// 标点恢复模型配置
    pub punctuation: Option<PunctuationConfig>,
    /// 说话人识别模型配置
    pub speaker: Option<SpeakerConfig>,
}

/// Paraformer模型配置
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParaformerConfig {
    /// 模型名称
    pub name: String,
    /// 模型文件路径（相对于model_root_dir）
    pub model_path: String,
    /// 词汇表路径
    pub vocab_path: String,
    /// 是否使用量化模型
    pub quantized: bool,
    /// 设备类型
    pub device: DeviceType,
    /// 批处理大小
    pub batch_size: usize,
    /// 目标语言 (auto, zh, en, yue, ja, ko, nospeech)
    pub language: Option<String>,
    /// 文本规范化选项
    pub textnorm: Option<String>,
}

/// VAD模型配置
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VADConfig {
    /// 模型名称
    pub name: String,
    /// 模型文件路径
    pub model_path: String,
    /// 设备类型
    pub device: DeviceType,
    /// 语音活动阈值
    pub speech_threshold: f32,
    /// 最小语音片段长度（毫秒）
    pub min_speech_duration_ms: u32,
    /// 最大静音片段长度（毫秒）
    pub max_silence_duration_ms: u32,
}

/// 标点恢复模型配置
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PunctuationConfig {
    /// 模型名称
    pub name: String,
    /// 模型文件路径
    pub model_path: String,
    /// 设备类型
    pub device: DeviceType,
    /// 批处理大小
    pub batch_size: usize,
}

/// 说话人识别模型配置
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeakerConfig {
    /// 模型名称
    pub name: String,
    /// 模型文件路径
    pub model_path: String,
    /// 设备类型
    pub device: DeviceType,
    /// 嵌入维度
    pub embedding_dim: usize,
    /// 聚类阈值
    pub clustering_threshold: f32,
}

/// 设备类型
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum DeviceType {
    CPU,
    CUDA(u32), // GPU设备ID
    TensorRT,
    OpenVINO,
}

impl Default for DeviceType {
    fn default() -> Self {
        Self::CPU
    }
}

/// 音频处理配置
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioProcessingConfig {
    /// 默认采样率
    pub default_sample_rate: u32,
    /// 支持的采样率列表
    pub supported_sample_rates: Vec<u32>,
    /// 窗口大小（毫秒）
    pub window_size_ms: u32,
    /// 窗口移位（毫秒）
    pub hop_size_ms: u32,
    /// FFT大小
    pub fft_size: usize,
    /// Mel滤波器数量
    pub num_mel_filters: usize,
    /// CMVN统计文件路径
    pub cmvn_stats_path: Option<String>,
}

/// 性能优化配置
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PerformanceConfig {
    /// 是否启用模型缓存
    pub enable_model_cache: bool,
    /// 缓存大小（MB）
    pub cache_size_mb: usize,
    /// 是否启用并行处理
    pub enable_parallel_processing: bool,
    /// 最大并行度
    pub max_parallelism: Option<usize>,
    /// 内存池配置
    pub memory_pool: MemoryPoolConfig,
}

/// 内存池配置
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryPoolConfig {
    /// 是否启用内存池
    pub enabled: bool,
    /// 初始大小（MB）
    pub initial_size_mb: usize,
    /// 最大大小（MB）
    pub max_size_mb: usize,
    /// 增长因子
    pub growth_factor: f32,
}

/// 日志配置
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoggingConfig {
    /// 日志级别
    pub level: LogLevel,
    /// 日志文件路径
    pub file_path: Option<String>,
    /// 是否输出到控制台
    pub console: bool,
    /// 日志格式
    pub format: LogFormat,
    /// 是否启用日志轮转
    pub rotation: Option<LogRotationConfig>,
}

/// 日志级别
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum LogLevel {
    Error,
    Warn,
    Info,
    Debug,
    Trace,
}

/// 日志格式
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum LogFormat {
    Json,
    Text,
}

/// 日志轮转配置
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LogRotationConfig {
    /// 最大文件大小（MB）
    pub max_file_size_mb: usize,
    /// 保留文件数
    pub max_files: usize,
    /// 压缩旧文件
    pub compress: bool,
}

/// 配置错误类型
#[derive(thiserror::Error, Debug)]
pub enum ConfigError {
    #[error("配置解析错误: {0}")]
    ParseError(String),

    #[error("配置验证失败: {0}")]
    ValidationError(String),

    #[error("配置文件不存在: {0}")]
    FileNotFound(String),

    #[error("无效的配置值: {0}")]
    InvalidValue(String),

    #[error("必需的配置项缺失: {0}")]
    MissingRequired(String),

    #[error("IO错误: {0}")]
    IoError(#[from] std::io::Error),
}

impl ConfigManager {
    /// 创建新的配置管理器
    pub fn new() -> Self {
        Self {
            config: FunASRConfig::default(),
            sources: HashMap::new(),
            validator: validator::ConfigValidator::new(),
        }
    }

    /// 添加配置源
    pub fn add_source(&mut self, source: Box<dyn ConfigSource>) -> &mut Self {
        self.sources.insert(source.name().to_string(), source);
        self
    }

    /// 加载配置
    pub fn load(&mut self) -> Result<(), ConfigError> {
        // 按优先级排序配置源
        let mut sources: Vec<_> = self.sources.values().collect();
        sources.sort_by_key(|s| s.priority());

        // 合并所有配置源
        let mut merged_config = HashMap::new();
        for source in sources {
            let config = source.load()?;
            merged_config.extend(config);
        }

        // 解析配置
        self.config = self.parse_config(&merged_config)?;

        // 验证配置
        self.validator.validate(&self.config)?;

        Ok(())
    }

    /// 解析配置
    fn parse_config(&self, config_map: &HashMap<String, String>) -> Result<FunASRConfig, ConfigError> {
        // 使用环境变量替换
        let expanded_map = self.expand_variables(config_map);

        // 将HashMap转换为JSON字符串以便解析
        let json_str = self.map_to_json(&expanded_map)?;

        // 解析为配置结构
        let config: FunASRConfig = serde_json::from_str(&json_str)
            .map_err(|e| ConfigError::ParseError(format!("解析配置失败: {}", e)))?;

        Ok(config)
    }

    /// 展开环境变量
    fn expand_variables(&self, config_map: &HashMap<String, String>) -> HashMap<String, String> {
        config_map
            .iter()
            .map(|(k, v)| {
                let expanded = self.expand_string(v);
                (k.clone(), expanded)
            })
            .collect()
    }

    /// 展开字符串中的环境变量
    fn expand_string(&self, s: &str) -> String {
        // 简单的环境变量替换实现
        // 支持 ${VAR_NAME} 或 $VAR_NAME 格式
        regex::Regex::new(r"\$\{([^}]+)\}|\$([A-Za-z_][A-Za-z0-9_]*)")
            .unwrap()
            .replace_all(s, |caps: &regex::Captures| {
                let var_name = caps.get(1).or_else(|| caps.get(2)).unwrap().as_str();
                std::env::var(var_name).unwrap_or_else(|_| caps.get(0).unwrap().as_str().to_string())
            })
            .to_string()
    }

    /// 将HashMap转换为JSON字符串
    fn map_to_json(&self, config_map: &HashMap<String, String>) -> Result<String, ConfigError> {
        // 这里需要实现嵌套结构的转换
        // 为简化，使用一个基本的实现
        let mut json_map = serde_json::Map::new();

        for (key, value) in config_map {
            // 支持嵌套键，如 "model.paraformer.batch_size"
            let parts: Vec<&str> = key.split('.').collect();
            self.insert_nested(&mut json_map, &parts, value);
        }

        serde_json::to_string(&json_map)
            .map_err(|e| ConfigError::ParseError(format!("序列化配置失败: {}", e)))
    }

    /// 插入嵌套值
    fn insert_nested(&self, map: &mut serde_json::Map<String, serde_json::Value>, parts: &[&str], value: &str) {
        if parts.len() == 1 {
            map.insert(
                parts[0].to_string(),
                serde_json::Value::String(value.to_string()),
            );
        } else {
            let child = map
                .entry(parts[0].to_string())
                .or_insert_with(|| serde_json::Value::Object(serde_json::Map::new()))
                .as_object_mut()
                .unwrap();

            self.insert_nested(child, &parts[1..], value);
        }
    }

    /// 获取配置
    pub fn get_config(&self) -> &FunASRConfig {
        &self.config
    }

    /// 获取特定配置项
    pub fn get<T>(&self, key: &str) -> Option<T>
    where
        T: for<'de> Deserialize<'de>,
    {
        // 实现根据路径获取配置值
        // 这里需要更复杂的实现来支持嵌套访问
        None
    }

    /// 重新加载配置
    pub fn reload(&mut self) -> Result<(), ConfigError> {
        self.load()
    }

    /// 监听配置变化
    pub fn watch(&self) -> ConfigWatcher {
        ConfigWatcher::new()
    }
}

/// 配置监听器
pub struct ConfigWatcher {
    // 实现配置变化监听
}

impl ConfigWatcher {
    pub fn new() -> Self {
        Self {}
    }

    pub async fn wait_for_change(&mut self) -> Result<(), ConfigError> {
        // 实现配置变化监听逻辑
        tokio::time::sleep(std::time::Duration::from_secs(1)).await;
        Ok(())
    }
}

impl Default for FunASRConfig {
    fn default() -> Self {
        Self {
            runtime: RuntimeConfig {
                worker_threads: None,
                max_concurrent_tasks: 4,
                task_queue_size: 1000,
                timeout_seconds: 30,
            },
            models: ModelConfigGroup {
                model_root_dir: "resources/models".to_string(),
                model_cache_dir: Some("cache/models".to_string()),
                paraformer: ParaformerConfig {
                    name: "paraformer-large".to_string(),
                    model_path: "speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-onnx".to_string(),
                    vocab_path: "tokens.txt".to_string(),
                    quantized: true,
                    device: DeviceType::CPU,
                    batch_size: 1,
                    language: None,
                    textnorm: None,
                },
                vad: Some(VADConfig {
                    name: "fsmn-vad".to_string(),
                    model_path: "speech_fsmn_vad_zh-cn-16k-common-onnx".to_string(),
                    device: DeviceType::CPU,
                    speech_threshold: 0.5,
                    min_speech_duration_ms: 100,
                    max_silence_duration_ms: 500,
                }),
                punctuation: Some(PunctuationConfig {
                    name: "punctuation-ct-transformer".to_string(),
                    model_path: "punc_ct-transformer_cn-en-common-vocab471067-large-onnx".to_string(),
                    device: DeviceType::CPU,
                    batch_size: 32,
                }),
                speaker: Some(SpeakerConfig {
                    name: "camplus".to_string(),
                    model_path: "speech_campplus_speaker-diarization_common".to_string(),
                    device: DeviceType::CPU,
                    embedding_dim: 512,
                    clustering_threshold: 0.5,
                }),
            },
            audio: AudioProcessingConfig {
                default_sample_rate: 16000,
                supported_sample_rates: vec![8000, 16000, 22050, 44100, 48000],
                window_size_ms: 25,
                hop_size_ms: 10,
                fft_size: 512,
                num_mel_filters: 80,
                cmvn_stats_path: None,
            },
            performance: PerformanceConfig {
                enable_model_cache: true,
                cache_size_mb: 1024,
                enable_parallel_processing: true,
                max_parallelism: None,
                memory_pool: MemoryPoolConfig {
                    enabled: true,
                    initial_size_mb: 256,
                    max_size_mb: 2048,
                    growth_factor: 1.5,
                },
            },
            logging: LoggingConfig {
                level: LogLevel::Info,
                file_path: Some("logs/funasr.log".to_string()),
                console: true,
                format: LogFormat::Text,
                rotation: Some(LogRotationConfig {
                    max_file_size_mb: 100,
                    max_files: 10,
                    compress: true,
                }),
            },
        }
    }
}