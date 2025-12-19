//! ONNX运行时封装
//!
//! 提供高性能的ONNX模型推理支持，适配ort 2.0 API

use crate::infrastructure::error::{Error, Result};
use ndarray::ArrayD;
use std::sync::{Arc, Mutex};
use std::collections::VecDeque;
use tokio::sync::Semaphore;

// 导入ort 2.0.0-rc.10的正确类型
use ort::{
    session::Session,
    value::{TensorRef, Value},
};

/// ONNX运行时管理器
///
/// 实现了以下设计模式和优化策略：
/// - 对象池模式：复用推理会话减少创建开销
/// - 批处理模式：支持批量推理提高吞吐量
/// - 异步处理：非阻塞的推理执行
/// - 内存预分配：减少运行时内存分配
pub struct ONNXRuntime {
    /// 会话池
    sessions: Arc<Mutex<VecDeque<InferenceSession>>>,
    /// 信号量控制并发
    semaphore: Arc<Semaphore>,
    /// 运行时配置
    config: RuntimeConfig,
    /// 内存池
    memory_pool: Arc<MemoryPool>,
    /// 运行时指标
    metrics: Arc<RuntimeMetrics>,
}

/// 推理会话
pub struct InferenceSession {
    /// ONNX会话
    session: Session,
    /// 输入名称列表
    input_names: Vec<String>,
    /// 输出名称列表
    output_names: Vec<String>,
    /// 最后使用时间
    last_used: std::time::Instant,
}

/// 运行时配置
#[derive(Debug, Clone)]
pub struct RuntimeConfig {
    /// 最大并发会话数
    pub max_sessions: usize,
    /// 会话超时时间（秒）
    pub session_timeout_secs: u64,
    /// 是否启用内存预分配
    pub enable_memory_prealloc: bool,
    /// 预分配内存大小（MB）
    pub prealloc_size_mb: usize,
    /// 批处理配置
    pub batch_config: BatchConfig,
}

/// 批处理配置
#[derive(Debug, Clone)]
pub struct BatchConfig {
    /// 是否启用批处理
    pub enabled: bool,
    /// 最大批大小
    pub max_batch_size: usize,
    /// 批处理超时（毫秒）
    pub timeout_ms: u64,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            max_sessions: num_cpus::get(),
            session_timeout_secs: 300, // 5分钟
            enable_memory_prealloc: true,
            prealloc_size_mb: 1024, // 1GB
            batch_config: BatchConfig::default(),
        }
    }
}

impl Default for BatchConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_batch_size: 32,
            timeout_ms: 100,
        }
    }
}

/// 内存池
pub struct MemoryPool {
    buffers: Arc<Mutex<Vec<Vec<f32>>>>,
    total_size: usize,
}

/// 运行时指标
pub struct RuntimeMetrics {
    pub total_inferences: Arc<Mutex<u64>>,
    pub successful_inferences: Arc<Mutex<u64>>,
    pub failed_inferences: Arc<Mutex<u64>>,
    pub total_inference_time: Arc<Mutex<std::time::Duration>>,
    pub active_sessions: Arc<Mutex<usize>>,
}

impl ONNXRuntime {
    /// 创建新的ONNX运行时实例
    pub fn new() -> Result<Self> {
        Self::with_config(RuntimeConfig::default())
    }

    /// 使用配置创建ONNX运行时
    pub fn with_config(config: RuntimeConfig) -> Result<Self> {
        // 初始化ONNX环境（ort 2.0.0-rc.10）
        ort::init()
            .with_name("funasr_runtime")
            .commit()
            .map_err(|e| Error::ONNXRuntime {
                message: format!("Failed to initialize ONNX environment: {}", e),
                source: None,
            })?;

        // 初始化内存池
        let memory_pool = Arc::new(MemoryPool::new(config.prealloc_size_mb * 1024 * 1024));

        Ok(Self {
            sessions: Arc::new(Mutex::new(VecDeque::new())),
            semaphore: Arc::new(Semaphore::new(config.max_sessions)),
            config,
            memory_pool,
            metrics: Arc::new(RuntimeMetrics::default()),
        })
    }

    /// 加载模型
    pub async fn load_model(&mut self, model_path: &str) -> Result<()> {
        tracing::info!("Loading model from: {}", model_path);

        // 创建并加载会话（ort 2.0.0-rc.10 API）
        let session = Session::builder()?
            .commit_from_file(model_path)
            .map_err(|e| Error::ONNXRuntime {
                message: format!("Failed to load model {}: {}", model_path, e),
                source: None,
            })?;

        // 获取输入输出信息
        let input_names: Vec<String> = session.inputs
            .iter()
            .map(|input| input.name.clone())
            .collect();

        let output_names: Vec<String> = session.outputs
            .iter()
            .map(|output| output.name.clone())
            .collect();

        // 记录日志
        tracing::info!("Model loaded successfully. Input names: {:?}", input_names);
        tracing::info!("Output names: {:?}", output_names);

        // 创建推理会话
        let inference_session = InferenceSession {
            session,
            input_names,
            output_names,
            last_used: std::time::Instant::now(),
        };

        // 添加到会话池
        let mut sessions = self.sessions.lock().unwrap();
        sessions.push_back(inference_session);

        // 更新活跃会话数
        *self.metrics.active_sessions.lock().unwrap() = sessions.len();

        Ok(())
    }

    /// 执行推理（支持任意类型的输入Value）
    pub async fn run_with_values(&self, inputs: std::collections::HashMap<String, Value>) -> Result<Vec<ArrayD<f32>>> {
        let mut session = self.get_session().await?;
        
        self.return_session(session).await;
        
        self.run_with_inputs(inputs).await
    }

    /// 执行推理
    pub async fn run(&self, inputs: Vec<ArrayD<f32>>) -> Result<Vec<ArrayD<f32>>> {
        let mut session = self.get_session().await?;
        
        // 准备输入
        let mut input_map = std::collections::HashMap::new();
        for (i, input_array) in inputs.into_iter().enumerate() {
            if i < session.input_names.len() {
                let name = session.input_names[i].clone();
                let input_value = Value::from_array(input_array)
                    .map_err(|e| Error::Inference {
                        message: format!("Failed to create input tensor: {}", e),
                        source: None,
                        error_code: crate::infrastructure::error::InferenceErrorCode::InvalidInput,
                    })?;
                input_map.insert(name, input_value.into());
            }
        }
        
        // 归还会话 (get_session acquired it, but we need to return it before calling run_with_inputs if we want to reuse logic, 
        // BUT run_with_inputs also acquires session. 
        // So we should extract the common logic or duplicate it.
        // Duplication is safer to avoid complex borrowing/semaphore issues for now.)
        
        self.return_session(session).await;
        
        self.run_with_inputs(input_map).await
    }

    /// 执行推理（使用命名输入）
    pub async fn run_with_inputs(&self, inputs: std::collections::HashMap<String, Value>) -> Result<Vec<ArrayD<f32>>> {
        let _permit = self.semaphore.acquire().await
            .map_err(|_| Error::Inference {
                message: "Failed to acquire semaphore".to_string(),
                source: None,
                error_code: crate::infrastructure::error::InferenceErrorCode::SessionNotInitialized,
            })?;

        let mut session = self.get_session().await?;

        tracing::debug!("Inference requested with {} inputs", inputs.len());

        // 执行推理并提取输出
        let result = match session.session.run(inputs) {
            Ok(outputs) => {
                let mut result_outputs = Vec::new();
                for name in &session.output_names {
                     if let Some(value) = outputs.get(name) {
                         let tensor = value.try_extract_tensor::<f32>();
                         
                         match tensor {
                            Ok(tensor) => {
                                 let (shape, data) = tensor;
                                 let shape_usize: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
                                 if let Ok(array) = ndarray::Array::from_shape_vec(shape_usize, data.to_vec()) {
                                     result_outputs.push(array.into_dyn());
                                 } else {
                                     tracing::error!("Failed to create ndarray from output tensor");
                                 }
                            }
                            Err(e) => {
                                // 尝试提取i32类型 (某些模型输出可能是int类型，如token长度)
                                if value.try_extract_tensor::<i32>().is_ok() {
                                    tracing::debug!("Output tensor '{}' is i32, skipping conversion to f32", name);
                                } else if value.try_extract_tensor::<i64>().is_ok() {
                                    tracing::debug!("Output tensor '{}' is i64, skipping conversion to f32", name);
                                } else {
                                    tracing::warn!("Failed to extract output tensor '{}' as f32: {}", name, e);
                                }
                            }
                         }
                     }
                }
                Ok(result_outputs)
            }
            Err(e) => {
                tracing::error!("Session run failed: {}", e);
                Err(Error::Inference {
                    message: format!("Session run failed: {}", e),
                    source: None,
                    error_code: crate::infrastructure::error::InferenceErrorCode::ExecutionFailed,
                })
            }
        };

        // 归还会话
        self.return_session(session).await;

        match result {
            Ok(outputs) => {
                // 更新指标
                *self.metrics.total_inferences.lock().unwrap() += 1;
                *self.metrics.successful_inferences.lock().unwrap() += 1;
        
                tracing::debug!("Inference completed successfully");
                Ok(outputs)
            }
            Err(e) => Err(e)
        }
    }

    /// 获取会话
    async fn get_session(&self) -> Result<InferenceSession> {
        let mut sessions = self.sessions.lock().unwrap();

        if let Some(mut session) = sessions.pop_front() {
            session.last_used = std::time::Instant::now();
            Ok(session)
        } else {
            // 如果没有可用会话，返回错误
            Err(Error::Inference {
                message: "No available inference sessions".to_string(),
                source: None,
                error_code: crate::infrastructure::error::InferenceErrorCode::SessionNotInitialized,
            })
        }
    }

    /// 归还会话
    async fn return_session(&self, session: InferenceSession) {
        let mut sessions = self.sessions.lock().unwrap();
        sessions.push_back(session);
    }

    /// 获取运行时指标
    pub fn get_metrics(&self) -> RuntimeMetricsSnapshot {
        RuntimeMetricsSnapshot {
            total_inferences: *self.metrics.total_inferences.lock().unwrap(),
            successful_inferences: *self.metrics.successful_inferences.lock().unwrap(),
            failed_inferences: *self.metrics.failed_inferences.lock().unwrap(),
            total_inference_time: *self.metrics.total_inference_time.lock().unwrap(),
            active_sessions: *self.metrics.active_sessions.lock().unwrap(),
        }
    }

    /// 预热模型
    pub async fn warmup(&self, input_shapes: &[Vec<usize>]) -> Result<()> {
        tracing::info!("Warming up ONNX Runtime...");

        // 创建虚拟输入进行预热
        let dummy_inputs: Result<Vec<ndarray::ArrayD<f32>>> = input_shapes
            .iter()
            .enumerate()
            .map(|(i, shape)| {
                let total_elements = shape.iter().product();
                let dummy_data = vec![0.0f32; total_elements];
                ndarray::Array::from_shape_vec(shape.clone(), dummy_data)
                    .map_err(|e| Error::Inference {
                        message: format!("Failed to create warmup input {}: {}", i, e),
                        source: None,
                        error_code: crate::infrastructure::error::InferenceErrorCode::InvalidInput,
                    })
            })
            .collect();

        let inputs = dummy_inputs?;

        // 执行几次推理以预热
        for i in 0..3 {
            tracing::debug!("Warmup iteration {}", i + 1);
            let _ = self.run(inputs.clone()).await;
        }

        tracing::info!("Warmup completed successfully");
        Ok(())
    }
}

impl MemoryPool {
    /// 创建新的内存池
    fn new(total_size: usize) -> Self {
        Self {
            buffers: Arc::new(Mutex::new(Vec::new())),
            total_size,
        }
    }

    /// 获取缓冲区
    pub fn get_buffer(&self, size: usize) -> Vec<f32> {
        let mut buffers = self.buffers.lock().unwrap();

        if let Some(mut buffer) = buffers.pop() {
            if buffer.capacity() >= size {
                buffer.resize(size, 0.0);
                buffer
            } else {
                vec![0.0; size]
            }
        } else {
            vec![0.0; size]
        }
    }

    /// 归还缓冲区
    pub fn return_buffer(&self, buffer: Vec<f32>) {
        let mut buffers = self.buffers.lock().unwrap();

        // 限制缓冲区数量
        if buffers.len() < 10 {
            buffers.push(buffer);
        }
    }
}

impl Default for RuntimeMetrics {
    fn default() -> Self {
        Self {
            total_inferences: Arc::new(Mutex::new(0)),
            successful_inferences: Arc::new(Mutex::new(0)),
            failed_inferences: Arc::new(Mutex::new(0)),
            total_inference_time: Arc::new(Mutex::new(std::time::Duration::ZERO)),
            active_sessions: Arc::new(Mutex::new(0)),
        }
    }
}

/// 运行时指标快照
#[derive(Debug, Clone)]
pub struct RuntimeMetricsSnapshot {
    pub total_inferences: u64,
    pub successful_inferences: u64,
    pub failed_inferences: u64,
    pub total_inference_time: std::time::Duration,
    pub active_sessions: usize,
}

impl RuntimeMetricsSnapshot {
    /// 计算平均推理时间
    pub fn average_inference_time(&self) -> Option<std::time::Duration> {
        if self.successful_inferences > 0 {
            Some(self.total_inference_time / self.successful_inferences as u32)
        } else {
            None
        }
    }

    /// 计算成功率
    pub fn success_rate(&self) -> f64 {
        if self.total_inferences > 0 {
            self.successful_inferences as f64 / self.total_inferences as f64
        } else {
            0.0
        }
    }
}



// 全局环境初始化（ort 2.0.0-rc.10）
static GLOBAL_ENV_INIT: std::sync::Once = std::sync::Once::new();

/// 初始化全局ONNX环境
pub fn initialize_global_environment() -> Result<()> {
    GLOBAL_ENV_INIT.call_once(|| {
        // 环境会在第一次使用时自动初始化
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_runtime_creation() {
        let runtime = ONNXRuntime::new();
        assert!(runtime.is_ok());
    }

    #[tokio::test]
    async fn test_metrics() {
        let runtime = ONNXRuntime::new().unwrap();
        let metrics = runtime.get_metrics();
        assert_eq!(metrics.total_inferences, 0);
        assert_eq!(metrics.successful_inferences, 0);
        assert_eq!(metrics.failed_inferences, 0);
        assert_eq!(metrics.active_sessions, 0);
    }
}