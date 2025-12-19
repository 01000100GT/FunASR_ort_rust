//! VAD（Voice Activity Detection）模型实现
//!
//! VAD模型用于检测音频中的语音活动，是语音识别系统的重要前置步骤。
//! 它可以区分语音和非语音片段，帮助提高识别准确率和效率。

use crate::core::inference::onnx_runtime::ONNXRuntime;
use crate::core::models::base::{DeviceType, ModelConfig, ModelExecutor, ModelInfo, ModelState, ModelType};
use crate::infrastructure::error::{FunASRError, Result};
use async_trait::async_trait;
use ndarray::ArrayD;
use std::collections::HashMap;
use std::path::PathBuf;
use tokio::sync::RwLock;
use tracing::{debug, info, warn, error};
use ort::value::Value;

// 使用api模块中定义的类型
use crate::api::types::{VADResult, SpeechSegment};

/// 窗口检测器（滑动窗口VAD）
pub struct WindowDetector {
    /// 窗口大小（帧数）
    window_size: usize,
    /// 语音阈值
    speech_threshold: f32,
    /// 历史概率缓冲区
    probability_history: Vec<f32>,
    /// 当前位置
    current_pos: usize,
}

impl WindowDetector {
    /// 创建新的窗口检测器
    pub fn new(window_size: usize, speech_threshold: f32) -> Self {
        Self {
            window_size,
            speech_threshold,
            probability_history: vec![0.0; window_size],
            current_pos: 0,
        }
    }

    /// 更新并获取当前窗口的平滑概率
    pub fn update(&mut self, probability: f32) -> f32 {
        self.probability_history[self.current_pos] = probability;
        self.current_pos = (self.current_pos + 1) % self.window_size;
        let sum: f32 = self.probability_history.iter().sum();
        sum / self.window_size as f32
    }

    /// 检测当前状态
    pub fn is_speech(&self, smoothed_prob: f32) -> bool {
        smoothed_prob > self.speech_threshold
    }
    
    /// 重置检测器
    pub fn reset(&mut self) {
        self.probability_history.fill(0.0);
        self.current_pos = 0;
    }
}

/// VAD状态机状态
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VadState {
    Silence,
    Speech,
}

/// VAD状态机
pub struct VadStateMachine {
    state: VadState,
    min_speech_duration_ms: u64,
    min_silence_duration_ms: u64,
    state_duration_frames: usize,
    frame_duration_ms: f32,
}

impl VadStateMachine {
    pub fn new(min_speech_duration_ms: u64, min_silence_duration_ms: u64, frame_duration_ms: f32) -> Self {
        Self {
            state: VadState::Silence,
            min_speech_duration_ms,
            min_silence_duration_ms,
            state_duration_frames: 0,
            frame_duration_ms,
        }
    }

    pub fn update(&mut self, is_speech: bool) -> VadState {
        self.state_duration_frames += 1;
        let duration_ms = self.state_duration_frames as f32 * self.frame_duration_ms;

        match self.state {
            VadState::Silence => {
                if is_speech {
                    self.state = VadState::Speech;
                    self.state_duration_frames = 0;
                }
            }
            VadState::Speech => {
                if !is_speech {
                    if duration_ms as u64 >= self.min_silence_duration_ms {
                         self.state = VadState::Silence;
                         self.state_duration_frames = 0;
                    }
                }
            }
        }
        self.state
    }
    
    pub fn reset(&mut self) {
        self.state = VadState::Silence;
        self.state_duration_frames = 0;
    }
}

/// VAD模型实现
pub struct VADModel {
    /// 模型配置
    config: ModelConfig,
    /// ONNX运行时
    runtime: Option<ONNXRuntime>,
    /// 模型状态
    state: RwLock<ModelState>,
    /// 模型信息
    model_info: ModelInfo,
    /// 窗口大小（帧数）
    window_size: usize,
    /// 语音阈值
    speech_threshold: f32,
    /// 窗口检测器
    window_detector: WindowDetector,
    /// 状态机
    state_machine: VadStateMachine,
    /// 缓存状态 (FSMN 需要)
    cache: Option<Vec<ArrayD<f32>>>,
}

impl VADModel {
    /// 创建新的VAD模型实例
    pub fn new(config: ModelConfig) -> Self {
        // ... (保持原样)
        let window_size = config.params
            .get("window_size")
            .and_then(|v| v.as_u64())
            .unwrap_or(300) as usize; // 默认300帧（约3秒）

        let speech_threshold = config.params
            .get("speech_threshold")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.5) as f32; // 默认阈值0.5
            
        let smooth_window_size = config.params
            .get("smooth_window_size")
            .and_then(|v| v.as_u64())
            .unwrap_or(10) as usize; // 默认平滑窗口10帧
            
        let min_speech_ms = config.params
            .get("min_speech_duration_ms")
            .and_then(|v| v.as_u64())
            .unwrap_or(100);
            
        let min_silence_ms = config.params
            .get("min_silence_duration_ms")
            .and_then(|v| v.as_u64())
            .unwrap_or(200);

        let model_info = ModelInfo {
            name: "FSMN-VAD".to_string(),
            version: "1.0".to_string(),
            description: "FSMN-based Voice Activity Detection model".to_string(),
            input_shape: vec![1, window_size, 80], // batch, frames, features
            output_shape: vec![1, 1], // batch, probability
            sample_rate: Some(16000),
            audio_formats: vec!["WAV".to_string()],
            supports_streaming: true,
            supports_batching: true,
        };
        
        // 假设帧移为10ms
        let frame_duration_ms = 10.0;

        Self {
            config,
            runtime: None,
            state: RwLock::new(ModelState::Uninitialized),
            model_info,
            window_size,
            speech_threshold,
            window_detector: WindowDetector::new(smooth_window_size, speech_threshold),
            state_machine: VadStateMachine::new(min_speech_ms, min_silence_ms, frame_duration_ms),
            cache: None,
        }
    }

    /// 设置模型状态
    async fn set_state(&self, new_state: ModelState) {
        let mut state = self.state.write().await;
        let old_state = *state;
        *state = new_state;

        debug!("VAD Model state changed: {:?} -> {:?}", old_state, new_state);
    }

    /// 初始化缓存
    fn init_cache(&mut self) -> Result<()> {
        // FSMN-VAD 需要 4 个 cache 输入: in_cache0, in_cache1, in_cache2, in_cache3
        // 形状通常是 [1, 128, 20, 1] 或者 [1, 128, 19, 1]
        // 根据报错 "Expected: 19"，我们将 lorder 设为 19
        
        // 确保 shape 是 rank 4
        // ArrayD::zeros(shape) 会创建 rank 4 如果 shape 长度为 4
        let cache_shape = vec![1, 128, 19, 1];
        let mut caches = Vec::new();
        for _ in 0..4 {
            let cache = ndarray::Array::zeros(cache_shape.clone()).into_dyn();
            caches.push(cache);
        }
        self.cache = Some(caches);
        Ok(())
    }

    /// 检测长音频的语音片段
    /// 
    /// 自动将长音频切分为小块进行检测，并合并结果
    pub async fn detect_segments(&mut self, features: &[f32]) -> Result<Vec<SpeechSegment>> {
        self.set_state(ModelState::Inferencing).await;
        
        // 重置状态
        self.window_detector.reset();
        self.state_machine.reset();
        self.init_cache()?; // 初始化缓存
        
        // FSMN-VAD streaming 需要 continuous cache
        // 所以我们不能像之前那样随意切分，或者切分后要传递 cache。
        // 为了简单，我们每次处理 window_size 长度，并更新 cache。
        
        let chunk_size = self.window_size * 80;
        let num_chunks = (features.len() + chunk_size - 1) / chunk_size;
        
        debug!("Detecting segments for {} features ({} chunks)", features.len(), num_chunks);
        
        let mut segments = Vec::new();
        let mut current_segment_start: Option<f64> = None;
        let frame_duration_ms = 10.0; // 假设帧移10ms
        
        for i in 0..num_chunks {
            let start = i * chunk_size;
            let end = (start + chunk_size).min(features.len());
            
            // 准备chunk数据
            let mut chunk = features[start..end].to_vec();
            // 如果不足一个window，进行补零
            if chunk.len() < chunk_size {
                chunk.resize(chunk_size, 0.0);
            }
            
            // LFR 处理 (m=5, n=1)
            let lfr_m = 5;
            let lfr_n = 1;
            let feature_dim = 80;
            
            let num_frames_in = chunk.len() / feature_dim;
            let num_frames_out = if num_frames_in >= lfr_m {
                (num_frames_in - lfr_m) / lfr_n + 1
            } else {
                0
            };
            
            if num_frames_out == 0 {
                continue;
            }
            
            let mut lfr_chunk = Vec::with_capacity(num_frames_out * feature_dim * lfr_m);
            for t in 0..num_frames_out {
                let start_frame = t * lfr_n;
                for k in 0..lfr_m {
                    let frame_idx = start_frame + k;
                    let offset = frame_idx * feature_dim;
                    lfr_chunk.extend_from_slice(&chunk[offset..offset+feature_dim]);
                }
            }

            let input_shape = vec![1, num_frames_out, feature_dim * lfr_m];
            
            let input_array = ndarray::Array::from_shape_vec(input_shape, lfr_chunk)
                .map_err(|e| FunASRError::InferenceError(format!("Failed to create VAD input array: {}", e)))?;

            // 准备 Inputs (speech, speech_lengths, in_cache0...3)
            // 使用 DynValueTypeMarker 类型的 Vec<Value>
            let mut inputs: Vec<Value> = Vec::new();
            
            // 1. speech
            let speech_value = Value::from_array(input_array.into_dyn())
                .map_err(|e| FunASRError::InferenceError(format!("Failed to create input tensor: {}", e)))?;
            inputs.push(speech_value.into_dyn());
                
            // 2. speech_lengths
            // 报错 "Unexpected input data type. Actual: (tensor(int32)) , expected: (tensor(float))"
            // 说明 speech_lengths 应该是 float 类型？这比较少见，通常 length 是 int。
            // 但如果模型期望 float，我们就传 float。
            // 或者是其他的输入？speech 是 float。cache 是 float。
            // 唯一可能是 int32 的就是我们刚刚创建的 speech_lengths。
            
            // 尝试将 lengths 转为 float
            // 注意：input_names[1] 对应 speech_lengths
            let lengths_array = ndarray::Array::from_elem(vec![1], num_frames_out as i32);
            // 修正：如果模型期望 int64，我们传了 int32 也会报错
            // 但报错说 Expected: (tensor(float))。
            // 这意味着模型被导出时，lengths 输入被定义为 float？
            // 让我们尝试改为 int64，如果还不行，改为 float。
            // FunASR 导出时有时候会有这种情况。
            
            // 考虑到报错明确说 Expected: float，我们先尝试 int64 (标准 ONNX)，如果不行再 float。
            // 等等，报错说 Actual: int32, Expected: float。
            // 我们当前传的是 int32。
            // 所以我们应该传 float?
            // 让我们试试 int64 先？不，Expected float。
            // 让我们直接传 float 吧。虽然 length 是整数，但在 tensor 中可以是 float。
            
            // 尝试1: 传 int64 (也许报错信息有误导，或者 float 指的是其他 input)
             // 尝试2: 传 float (字面意思)
             
             // 错误提示明确指出：Actual: (tensor(int64)) , expected: (tensor(float))
             // 所以必须传 float。
             
             let lengths_array_f32 = ndarray::Array::from_elem(vec![1], num_frames_out as f32);
             let lengths_value = Value::from_array(lengths_array_f32.into_dyn())
                 .map_err(|e| FunASRError::InferenceError(format!("Failed to create lengths tensor: {}", e)))?;
             inputs.push(lengths_value.into_dyn());
                
            // 3. caches
            if let Some(caches) = &self.cache {
                for cache in caches {
                    // 调试: 打印 cache 的 shape
                    debug!("Cache shape: {:?}", cache.shape());
                    
                    // cache 是 ArrayD<f32>，rank=4
                    // 使用 Value::from_array(cache.view()) 尝试
                    // 之前用 cache.clone()
                    
                    // 注意：run_with_values 接受 Vec<Value>
                    // Value::from_array 创建的是 Value<Tensor>
                    // into_dyn() 转换为 DynValueTypeMarker
                    
                    // 尝试显式指定维度
                    // 也许 ndarray::Array::zeros 创建的是 Dyn dim，但我们调用了 into_dyn()
                    // 确保 cache 本身是 rank 4
                    // 我们在 init_cache 中使用了 into_dyn()，所以它是 ArrayD
                    
                    // 关键点：ort 的 Value::from_array 如果接受 ArrayD，它应该保留 rank
                    // 除非 ArrayD 实际上只有一个维度？
                    // init_cache: cache_shape = vec![1, 128, 19, 1] -> zeros -> into_dyn
                    // 所以 shape 肯定是 [1, 128, 19, 1]
                    
                    // 为什么报错 Got: 1 ?
                    // 可能是因为我们之前把 cache 放进了 inputs，而 inputs 是 Vec<Value>
                    // 也许转换过程中出了问题？
                    
                    // 尝试显式转换维度，也许是 clone 之后丢失了维度信息？
                     // 不应该。ArrayD 应该保留维度。
                     // 但是如果 `ort` 2.0 中的 `Value::from_array` 对 ArrayD 的处理有特殊行为？
                     // 
                     // 让我们尝试构造一个具体的 Array4，然后 into_dyn。
                     // 这样可以确保 rank 是 4。
                     
                     let shape = cache.shape();
                     if shape.len() == 4 {
                          // 确保是 standard layout
                          let cache_standard = cache.as_standard_layout().to_owned();
                          let array4 = cache_standard.into_dimensionality::<ndarray::Ix4>()
                             .map_err(|e| FunASRError::InferenceError(format!("Cache shape mismatch: {}", e)))?;
                             
                          let cache_value = Value::from_array(array4)
                             .map_err(|e| FunASRError::InferenceError(format!("Failed to create cache tensor: {}", e)))?;
                          inputs.push(cache_value.into_dyn());
                     } else {
                          error!("Invalid cache shape: {:?}. Expected 4 dims.", shape);
                          return Err(FunASRError::InferenceError(format!("Invalid cache shape: {:?}", shape)));
                     }
                }
            } else {
                return Err(FunASRError::InferenceError("Cache not initialized".to_string()));
            }
            
            // 执行推理
            // 使用 run_with_values
             let outputs = {
                let runtime = self.runtime.as_mut()
                    .ok_or_else(|| FunASRError::InferenceError("VAD model not initialized".to_string()))?;
                
                // inputs 已经是 Vec<Value> (DynValueTypeMarker)
                runtime.run_with_values(inputs).await?
            };
            
            if outputs.is_empty() {
                continue;
            }
            
            // 更新 Cache (从输出获取 out_cache0...3)
            // FSMN-VAD 输出: [logits, out_cache0, out_cache1, out_cache2, out_cache3]
            // logits 是第一个
            
            let logits = &outputs[0];
            
            // 更新 caches
            if outputs.len() >= 5 {
                let mut new_caches = Vec::new();
                for j in 1..5 {
                    // Extract tensor from Value (ArrayD<f32>)
                    // Note: In `onnxruntime.rs`, run_with_values returns Vec<ArrayD<f32>>
                    // So outputs[j] is ALREADY ArrayD<f32>, not Value
                    let out_cache = &outputs[j];
                    new_caches.push(out_cache.clone());
                }
                self.cache = Some(new_caches);
            }
            
            // 处理 logits
            // logits is ArrayD<f32>
            let logits_array = &outputs[0];
                
            // 遍历每一帧结果
            // logits_array shape: [1, T, D]
            // T = num_frames_out
            
            let shape = logits_array.shape();
            let time_steps = shape[1];
            
            for t in 0..time_steps {
                // 获取当前帧的概率
                // 假设 shape 是 [1, T, 1] -> get [0, t, 0]
                // 或者是 [1, T, 2] -> get [0, t, 1] (Speech class)
                
                let prob = if shape.len() == 3 && shape[2] == 2 {
                    logits_array[[0, t, 1]] // Speech probability
                } else if shape.len() == 3 && shape[2] == 1 {
                    logits_array[[0, t, 0]]
                } else {
                    0.5 // Unknown shape fallback
                };
                
                // 更新状态机
                let smoothed_probability = self.window_detector.update(prob);
                let is_speech_frame = self.window_detector.is_speech(smoothed_probability);
                let vad_state = self.state_machine.update(is_speech_frame);
                
                // 计算全局时间
                // 注意：由于 LFR，时间分辨率变了？
                // LFR n=1，所以分辨率不变，还是 10ms
                // i * chunk_size (frames) + t (frames)
                // chunk_size 是 features frames (80dim)
                // t 是 lfr frames
                // n=1 时，t 对应原始帧 t
                
                let global_frame_idx = i * (chunk_size / 80) + t;
                let current_time_sec = global_frame_idx as f64 * frame_duration_ms / 1000.0;
                
                match vad_state {
                    VadState::Speech => {
                        if current_segment_start.is_none() {
                            current_segment_start = Some(current_time_sec);
                        }
                    },
                    VadState::Silence => {
                        if let Some(start) = current_segment_start {
                            segments.push(SpeechSegment {
                                start: start as f32,
                                end: current_time_sec as f32,
                                energy: smoothed_probability,
                            });
                            current_segment_start = None;
                        }
                    }
                }
            }
        }
        
        // 处理最后一段
        if let Some(start) = current_segment_start {
            let total_duration = (features.len() / 80) as f64 * frame_duration_ms / 1000.0;
            segments.push(SpeechSegment {
                start: start as f32,
                end: total_duration as f32,
                energy: 0.5,
            });
        }
        
        self.set_state(ModelState::Ready).await;
        Ok(segments)
    }

    /// 处理音频帧
    fn process_frame(&mut self, features: &[f32]) -> Result<VADResult> {
        if features.len() != self.window_size * 80 {
            return Err(FunASRError::InferenceError(
                format!("Expected {} features, got {}", self.window_size * 80, features.len())
            ));
        }

        // 这里应该调用实际的推理逻辑
        // 目前返回一个模拟的结果
        let raw_probability = 0.8; // 模拟值，实际应为模型输出
        
        // 使用窗口检测器进行平滑处理
        let smoothed_probability = self.window_detector.update(raw_probability);
        let is_speech_frame = self.window_detector.is_speech(smoothed_probability);
        
        // 使用状态机进行状态转换
        let vad_state = self.state_machine.update(is_speech_frame);
        let is_speech = vad_state == VadState::Speech;

        Ok(VADResult {
            segments: if is_speech {
                vec![SpeechSegment {
                    start: 0.0,
                    end: 1.0,
                    energy: smoothed_probability,
                }]
            } else {
                vec![]
            },
            has_speech: is_speech,
            total_speech_duration: if is_speech { 1.0 } else { 0.0 },
        })
    }
}

#[async_trait]
impl ModelExecutor for VADModel {
    type Input = Vec<f32>;
    type Output = VADResult;

    fn model_type(&self) -> ModelType {
        ModelType::VAD
    }

    fn config(&self) -> &ModelConfig {
        &self.config
    }

    async fn initialize(&mut self) -> Result<()> {
        self.set_state(ModelState::Initializing).await;

        info!("Initializing VAD model...");

        // 创建ONNX运行时
        let mut runtime = ONNXRuntime::new()?;

        // 加载模型
        runtime.load_model(&self.config.model_path.to_string_lossy()).await?;

        self.runtime = Some(runtime);

        self.set_state(ModelState::Ready).await;

        info!("VAD model initialized successfully");
        info!("Window size: {} frames, Speech threshold: {}", self.window_size, self.speech_threshold);

        Ok(())
    }

    async fn execute(&mut self, input: Self::Input) -> Result<Self::Output> {
        self.set_state(ModelState::Inferencing).await;

        let runtime = self.runtime.as_mut()
            .ok_or_else(|| FunASRError::InferenceError("VAD model not initialized".to_string()))?;

        // 准备输入数据
        let input_shape = vec![1, self.window_size, 80];
        if input.len() != input_shape.iter().product::<usize>() {
            return Err(FunASRError::InferenceError(
                format!("Input size mismatch: expected {}, got {}",
                    input_shape.iter().product::<usize>(), input.len())
            ));
        }

        let input_array = ndarray::Array::from_shape_vec(input_shape, input)
            .map_err(|e| FunASRError::InferenceError(format!("Failed to create VAD input array: {}", e)))?;

        // 执行推理
        let outputs = runtime.run(vec![input_array]).await?;

        if outputs.is_empty() {
            return Err(FunASRError::InferenceError("No output from VAD model".to_string()));
        }

        // 处理输出
        let output = &outputs[0];
        if output.len() != 1 {
            return Err(FunASRError::InferenceError(
                format!("Unexpected VAD output size: {}", output.len())
            ));
        }

        let raw_probability = output[[0]];
        
        // 使用窗口检测器进行平滑处理
        let smoothed_probability = self.window_detector.update(raw_probability);
        let is_speech_frame = self.window_detector.is_speech(smoothed_probability);
        
        // 使用状态机进行状态转换
        let vad_state = self.state_machine.update(is_speech_frame);
        let is_speech = vad_state == VadState::Speech;

        let result = VADResult {
            segments: if is_speech {
                vec![SpeechSegment {
                    start: 0.0,
                    end: 1.0,
                    energy: smoothed_probability,
                }]
            } else {
                vec![]
            },
            has_speech: is_speech,
            total_speech_duration: if is_speech { 1.0 } else { 0.0 },
        };

        self.set_state(ModelState::Ready).await;

        Ok(result)
    }

    async fn reset(&mut self) -> Result<()> {
        debug!("Resetting VAD model state");

        self.window_detector.reset();
        self.state_machine.reset();
        self.set_state(ModelState::Ready).await;
        Ok(())
    }

    fn model_info(&self) -> ModelInfo {
        self.model_info.clone()
    }

    async fn warmup(&mut self) -> Result<()> {
        info!("Warming up VAD model...");

        // 创建虚拟输入进行预热
        let dummy_input = vec![0.0f32; self.window_size * 80];

        // 执行几次推理以预热模型
        for i in 0..3 {
            debug!("VAD warmup iteration {}", i + 1);
            let _ = self.execute(dummy_input.clone()).await;
        }

        info!("VAD model warmup completed");
        Ok(())
    }
}

// 注意：VADSegmentDetector需要重新设计以适应新的VADResult结构
// 暂时注释掉，保留实现思路
/*
/// VAD片段检测器
/// 用于将连续的VAD结果合并成语音片段
pub struct VADSegmentDetector {
    /// 最小语音片段长度（毫秒）
    min_segment_duration_ms: u64,
    /// 最小静音长度（毫秒）
    min_silence_duration_ms: u64,
    /// 当前片段
    current_segment: Option<VADSegment>,
    /// 已完成的片段
    completed_segments: Vec<VADSegment>,
}

/// VAD检测到的语音片段
#[derive(Debug, Clone)]
pub struct VADSegment {
    /// 开始时间（毫秒）
    pub start_ms: u64,
    /// 结束时间（毫秒）
    pub end_ms: u64,
    /// 平均语音概率
    pub avg_probability: f32,
    /// 包含的帧数
    pub frame_count: usize,
}
*/

/*
impl VADSegmentDetector {
    /// 创建新的VAD片段检测器
    pub fn new(min_segment_duration_ms: u64, min_silence_duration_ms: u64) -> Self {
        Self {
            min_segment_duration_ms,
            min_silence_duration_ms,
            current_segment: None,
            completed_segments: Vec::new(),
        }
    }

    /// 处理VAD结果
    pub fn process(&mut self, result: VADResult) {
        // 需要根据新的VADResult结构重新实现
        // VADResult现在包含segments列表，而不是单一帧的结果
        todo!("VADSegmentDetector需要根据新的VADResult结构重新实现")
    }

    /// 完成处理并返回所有片段
    pub fn finalize(mut self) -> Vec<VADSegment> {
        if let Some(segment) = self.current_segment {
            let duration = segment.end_ms - segment.start_ms;
            if duration >= self.min_segment_duration_ms {
                self.completed_segments.push(segment);
            }
        }
        self.completed_segments
    }
}
*/

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vad_model_creation() {
        let config = ModelConfig::new(
            ModelType::VAD,
            "resources/test_models/speech_fsmn_vad_zh-cn-16k-common-onnx/model_quant.onnx"
        )
        .with_device(DeviceType::CPU)
        .with_param("window_size", serde_json::Value::Number(300.into()));

        let model = VADModel::new(config);

        assert_eq!(model.model_type(), ModelType::VAD);
        assert_eq!(model.model_info().name, "FSMN-VAD");
        assert_eq!(model.window_size, 300);
        assert_eq!(model.speech_threshold, 0.5);
    }

    #[test]
    fn test_vad_result_creation() {
        // 测试新的VADResult结构
        let result = VADResult {
            segments: vec![
                SpeechSegment {
                    start: 0.0,
                    end: 1.0,
                    energy: 0.8,
                }
            ],
            has_speech: true,
            total_speech_duration: 1.0,
        };

        assert!(result.has_speech);
        assert_eq!(result.segments.len(), 1);
        assert_eq!(result.total_speech_duration, 1.0);
    }
}