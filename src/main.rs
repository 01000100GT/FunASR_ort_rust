//! FunASR命令行工具
//!
//! 提供简单的命令行接口用于语音识别

use clap::{Arg, Command};
use funasr_ort_rust::{services::ASRService, services::ASRConfig, DeviceType};
use std::path::PathBuf;
use tracing::{error, info, warn, Level};
use tracing_subscriber::FmtSubscriber;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 初始化日志
    let subscriber = FmtSubscriber::builder()
        .with_max_level(Level::INFO)
        .with_target(false)
        .with_thread_ids(false)
        .with_file(false)
        .with_line_number(false)
        .finish();

    tracing::subscriber::set_global_default(subscriber)?;

    // 解析命令行参数
    let matches = Command::new("funasr")
        .version(env!("CARGO_PKG_VERSION"))
        .about("FunASR语音识别命令行工具")
        .subcommand_required(true)
        .arg_required_else_help(true)
        .subcommand(
            Command::new("recognize")
                .about("识别音频文件")
                .arg(Arg::new("input")
                    .help("输入音频文件路径")
                    .required(true)
                    .index(1))
                .arg(Arg::new("model")
                    .long("model")
                    .short('m')
                    .help("ASR模型路径")
                    .value_name("PATH"))
                .arg(Arg::new("vad")
                    .long("vad")
                    .short('v')
                    .help("VAD模型路径")
                    .value_name("PATH"))
                .arg(Arg::new("vocab")
                    .long("vocab")
                    .short('t')
                    .help("词汇表路径")
                    .value_name("PATH"))
                .arg(Arg::new("device")
                    .long("device")
                    .short('d')
                    .help("设备类型 (cpu/cuda)")
                    .value_name("DEVICE")
                    .default_value("cpu"))
        )
        .subcommand(
            Command::new("test")
                .about("测试系统配置和模型")
        )
        .get_matches();

    match matches.subcommand() {
        Some(("recognize", recognize_matches)) => {
            let input_path = recognize_matches.get_one::<String>("input").unwrap();
            let model_path = recognize_matches.get_one::<String>("model")
                .map(|s| s.as_str())
                .unwrap_or("resources/test_models/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-onnx/model_quant.onnx");
            let vad_path = recognize_matches.get_one::<String>("vad")
                .map(|s| s.as_str())
                .map(|s| Some(s.to_string()))
                .unwrap_or(Some("resources/test_models/speech_fsmn_vad_zh-cn-16k-common-onnx/model_quant.onnx".to_string()));
            let vocab_path = recognize_matches.get_one::<String>("vocab")
                .map(|s| s.as_str())
                .unwrap_or("resources/test_models/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-onnx/tokens.txt");
            let device_str = recognize_matches.get_one::<String>("device").unwrap();

            info!("开始处理音频文件: {}", input_path);

            // 创建ASR配置
            let mut config = ASRConfig::new()
                .with_asr_model_path(model_path)
                .with_vocab_path(vocab_path);

            if let Some(vad) = vad_path {
                config = config.with_vad_model_path(vad);
            }

            // 设置设备类型
            match device_str.to_lowercase().as_str() {
                "cpu" => {
                    config = config.with_device(DeviceType::CPU);
                }
                "cuda" => {
                    config = config.with_device(DeviceType::CUDA(0));
                }
                _ => {
                    error!("不支持的设备类型: {}", device_str);
                    return Err(format!("不支持的设备类型: {}", device_str).into());
                }
            }

            // 创建ASR服务
            let service = ASRService::new(config);

            // 初始化服务
            info!("正在初始化ASR服务...");
            service.initialize().await?;

            // 识别音频
            info!("正在识别音频...");
            match service.recognize_file(input_path).await {
                Ok(result) => {
                    println!("\n识别结果:");
                    println!("==========");
                    println!("{}", result.text);
                    println!("==========");
                    println!("\n置信度: {:.2}", result.confidence);
                    
                    if let Some(timestamps) = &result.timestamps {
                        if let (Some(first), Some(last)) = (timestamps.first(), timestamps.last()) {
                            println!("时间范围: {:.2}秒 - {:.2}秒", first.0, last.1);
                        }
                    }
                }
                Err(e) => {
                    error!("识别失败: {}", e);
                    return Err(e.into());
                }
            }
        }
        Some(("test", _)) => {
            info!("测试系统配置...");

            // 测试音频文件
            test_audio_files().await?;

            // 测试模型加载
            test_model_loading().await?;
        }
        _ => unreachable!(), // clap应该已经处理了无效命令
    }

    Ok(())
}

/// 测试音频文件
async fn test_audio_files() -> Result<(), Box<dyn std::error::Error>> {
    info!("\n=== 测试音频文件 ===");

    use funasr_ort_rust::services::AudioProcessorService;

    let processor = AudioProcessorService::new();

    let test_files = vec![
        ("resources/test_models/speech_campplus_speaker-diarization_common/examples/2speakers_example.wav", "测试音频"),
    ];

    for (path, description) in test_files {
        let path = PathBuf::from(path);
        if path.exists() {
            info!("✅ {} - {}", description, path.display());
            match processor.get_audio_info(path.to_str().unwrap()).await {
                Ok(info) => {
                    info!("   采样率: {} Hz", info.sample_rate);
                    info!("   声道数: {}", info.channels);
                    info!("   时长: {:.2}秒", info.duration);
                }
                Err(e) => {
                    warn!("   获取音频信息失败: {}", e);
                }
            }
        } else {
            warn!("❌ {} - 不存在", description);
        }
    }

    Ok(())
}

/// 测试模型加载
async fn test_model_loading() -> Result<(), Box<dyn std::error::Error>> {
    info!("\n=== 测试模型加载 ===");

    let models = vec![
        ("ASR模型", "resources/test_models/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-onnx/model_quant.onnx"),
        ("VAD模型", "resources/test_models/speech_fsmn_vad_zh-cn-16k-common-onnx/model_quant.onnx"),
    ];

    for (name, path) in models {
        let path = PathBuf::from(path);
        if path.exists() {
            info!("✅ {} - 存在", name);
            let metadata = std::fs::metadata(&path)?;
            let size_mb = metadata.len() / 1024 / 1024;
            info!("   大小: {} MB", size_mb);
        } else {
            warn!("❌ {} - 不存在", name);
        }
    }

    let vocab_path = PathBuf::from("resources/test_models/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-onnx/tokens.txt");
    if vocab_path.exists() {
        info!("✅ 词汇表 - 存在");
        let content = tokio::fs::read_to_string(&vocab_path).await?;
        let lines_count = content.lines().count();
        info!("   词汇数: {}", lines_count);
    } else {
        warn!("❌ 词汇表 - 不存在");
    }

    Ok(())
}
