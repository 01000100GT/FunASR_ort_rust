//! 错误处理模块
//!
//! 实现了统一的错误处理策略，包括错误类型定义、错误恢复机制等

pub mod handler;
pub mod types;

pub use types::*;

use thiserror::Error;
use std::fmt;

/// FunASR系统错误类型
///
/// 使用Result类型和thiserror crate实现优雅的错误处理
/// 遵循单一职责原则：每个错误类型代表特定的错误场景
#[derive(Error, Debug)]
pub enum Error {
    /// 模型相关错误
    #[error("模型错误: {message}")]
    Model {
        message: String,
        source: Option<Box<dyn std::error::Error + Send + Sync>>,
        error_code: ModelErrorCode,
    },

    /// 音频处理错误
    #[error("音频处理错误: {message}")]
    Audio {
        message: String,
        source: Option<Box<dyn std::error::Error + Send + Sync>>,
        error_code: AudioErrorCode,
    },

    /// 推理错误
    #[error("推理错误: {message}")]
    Inference {
        message: String,
        source: Option<Box<dyn std::error::Error + Send + Sync>>,
        error_code: InferenceErrorCode,
    },

    /// 配置错误
    #[error("配置错误: {message}")]
    Config {
        message: String,
        source: Option<Box<dyn std::error::Error + Send + Sync>>,
        error_code: ConfigErrorCode,
    },

    /// IO错误
    #[error("IO错误: {message}")]
    Io {
        message: String,
        source: std::io::Error,
    },

    /// ONNX运行时错误
    #[error("ONNX运行时错误: {message}")]
    ONNXRuntime {
        message: String,
        source: Option<Box<dyn std::error::Error + Send + Sync>>,
    },

    /// 内部错误
    #[error("内部错误: {message}")]
    Internal {
        message: String,
        source: Option<Box<dyn std::error::Error + Send + Sync>>,
    },

    /// 服务错误
    #[error("服务错误: {0}")]
    ServiceError(String),

    /// 推理错误（别名，用于兼容）
    #[error("推理错误: {0}")]
    InferenceError(String),

    /// 音频错误（别名，用于兼容）
    #[error("音频错误: {0}")]
    AudioError(String),

    /// 重采样错误（别名，用于兼容）
    #[error("重采样错误: {0}")]
    ResamplingError(String),

    /// 模型加载错误（别名，用于兼容）
    #[error("模型加载错误: {0}")]
    ModelLoadError(String),

    /// Rubato重采样错误
    #[error("重采样错误: {0}")]
    RubatoError(#[from] rubato::ResampleError),

    /// Rubato重采样器构造错误
    #[error("重采样器构造错误: {0}")]
    RubatoConstructionError(#[from] rubato::ResamplerConstructionError),

    /// 不支持的音频格式
    #[error("不支持的音频格式: {0}")]
    UnsupportedAudioFormat(String),

    /// Actor未找到
    #[error("Actor未找到: {0}")]
    ActorNotFound(String),

    /// 没有可用的Actor
    #[error("没有可用的Actor")]
    NoActorsAvailable,

    /// 内存分配失败
    #[error("内存分配失败: {0}")]
    MemoryAllocationFailed(usize),

    /// CPU亲和性错误
    #[error("CPU亲和性错误: {0}")]
    CPUAffinityError(String),

    /// NUMA错误
    #[error("NUMA错误: {0}")]
    NUMAError(String),

    /// 无效的音频数据
    #[error("无效的音频数据: {0}")]
    InvalidAudioData(String),

    /// 无效的音频文件
    #[error("无效的音频文件: {0}")]
    InvalidAudioFile(String),

    /// 模型未初始化
    #[error("模型未初始化")]
    ModelNotInitialized,

    /// 数据不足
    #[error("数据不足")]
    InsufficientData,
}

/// 模型错误代码
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelErrorCode {
    ModelNotFound = 1001,
    ModelLoadFailed = 1002,
    ModelVersionMismatch = 1003,
    ModelCorrupted = 1004,
    ModelNotSupported = 1005,
}

/// 音频处理错误代码
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioErrorCode {
    InvalidFormat = 2001,
    InvalidSampleRate = 2002,
    InvalidChannels = 2003,
    AudioTooShort = 2004,
    AudioTooLong = 2005,
    ResamplingFailed = 2006,
}

/// 推理错误代码
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InferenceErrorCode {
    SessionNotInitialized = 3001,
    InvalidInput = 3002,
    OutputError = 3003,
    DeviceError = 3004,
    OutOfMemory = 3005,
    ExecutionFailed = 3006,
    InvalidOutput = 3007,
}

/// 配置错误代码
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConfigErrorCode {
    ParseError = 4001,
    ValidationFailed = 4002,
    MissingRequiredField = 4003,
    InvalidValue = 4004,
}

/// 结果类型
pub type Result<T> = std::result::Result<T, Error>;

/// 为了向后兼容，提供别名
pub type FunASRError = Error;

// 实现从 ort::Error 的转换
impl From<ort::Error> for Error {
    fn from(err: ort::Error) -> Self {
        Error::ONNXRuntime {
            message: format!("ONNX Runtime error: {}", err),
            source: Some(Box::new(err)),
        }
    }
}

// 实现从 Box<dyn std::error::Error + Send + Sync> 的转换
impl From<Box<dyn std::error::Error + Send + Sync>> for Error {
    fn from(err: Box<dyn std::error::Error + Send + Sync>) -> Self {
        Error::Internal {
            message: format!("Internal error: {}", err),
            source: Some(err),
        }
    }
}

// 实现从 std::io::Error 的转换
impl From<std::io::Error> for Error {
    fn from(err: std::io::Error) -> Self {
        Error::Io {
            message: format!("IO error: {}", err),
            source: err,
        }
    }
}

// 为了兼容现有的onnx_runtime.rs实现，添加这些占位类型
// TODO: 需要完整实现这些类型

/// 错误上下文
#[derive(Debug, Clone)]
pub struct ErrorContext {
    // TODO: 实现错误上下文
}

/// 错误恢复策略
#[derive(Debug, Clone)]
pub enum RecoveryStrategy {
    // TODO: 实现错误恢复策略
    None,
}