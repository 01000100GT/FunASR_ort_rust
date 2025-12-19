//! FunASR Rust - 批量处理示例
//!
//! 演示如何高效处理大量音频文件

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::Semaphore;
use funasr_ort_rust::{AutoModel, ASRConfig, DeviceType};

#[derive(Debug)]
struct AudioFile {
    path: PathBuf,
    size: u64,
    format: String,
}

#[derive(Debug)]
struct BatchResult {
    file_path: String,
    success: bool,
    text: Option<String>,
    confidence: Option<f32>,
    processing_time: Duration,
    error_message: Option<String>,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 初始化日志
    tracing_subscriber::fmt::init();

    println!("🚀 FunASR Rust - 批量处理示例");
    println!("===============================");

    // 1. 配置高性能模型
    println!("\n⚙️  配置高性能模型");
    let config = ASRConfig::default()
        .with_device(DeviceType::CPU)
        .with_batch_size(32)  // 增大批处理大小
        .with_vad(true);

    println!("✅ 配置完成:");
    println!("   - 批处理大小: {}", config.batch_size);
    // println!("   - 线程数: {}", config.num_threads);
    // println!("   - 内存限制: {}MB", config.memory_limit.unwrap_or(0) / 1024 / 1024);

    // 2. 初始化模型
    println!("\n📦 加载模型...");
    let start_time = Instant::now();
    let model = Arc::new(AutoModel::from_asr_config(config).await?);
    let load_time = start_time.elapsed();
    println!("✅ 模型加载时间: {:?}", load_time);

    // 3. 收集音频文件
    println!("\n📁 收集音频文件...");
    let audio_files = collect_audio_files("resources/test_media")?;
    println!("✅ 找到 {} 个音频文件", audio_files.len());

    // 显示文件信息
    for file in &audio_files {
        println!("   - {} ({}, {:.1}MB)",
            file.path.file_name().unwrap().to_string_lossy(),
            file.format,
            file.size as f64 / 1024.0 / 1024.0
        );
    }

    if audio_files.is_empty() {
        println!("❌ 没有找到音频文件，请检查 resources/test_media 目录");
        return Ok(());
    }

    // 4. 批量处理配置
    let max_concurrent = num_cpus::get() * 2; // 并发数为CPU核心数的2倍
    let semaphore = Arc::new(Semaphore::new(max_concurrent));

    println!("\n⚡ 批量处理配置:");
    println!("   - 并发数: {}", max_concurrent);
    println!("   - 文件总数: {}", audio_files.len());

    // 5. 执行批量处理
    println!("\n🔄 开始批量处理...");
    let batch_start_time = Instant::now();

    let mut handles = Vec::new();

    for audio_file in audio_files {
        let model_clone = model.clone();
        let semaphore_clone = semaphore.clone();

        let handle = tokio::spawn(async move {
            let _permit = semaphore_clone.acquire().await.unwrap();
            process_audio_file(&model_clone, &audio_file).await
        });

        handles.push(handle);
    }

    // 收集结果
    let mut results = Vec::new();
    for handle in handles {
        match handle.await {
            Ok(result) => results.push(result),
            Err(e) => {
                eprintln!("❌ 任务失败: {}", e);
            }
        }
    }

    let total_time = batch_start_time.elapsed();

    // 6. 统计结果
    println!("\n📊 批量处理结果:");
    println!("================");

    let mut successful_count = 0;
    let mut failed_count = 0;
    let mut total_audio_size = 0u64;
    let mut total_processing_time = Duration::ZERO;

    for result in &results {
        if result.success {
            successful_count += 1;
            println!("✅ {:<50} | {:.2}s | {:.0}% | {} chars",
                result.file_path,
                result.processing_time.as_secs_f64(),
                result.confidence.unwrap_or(0.0) * 100.0,
                result.text.as_ref().map_or(0, |t| t.len())
            );
        } else {
            failed_count += 1;
            println!("❌ {:<50} | {:.2}s | {}",
                result.file_path,
                result.processing_time.as_secs_f64(),
                result.error_message.as_deref().unwrap_or("未知错误")
            );
        }

        // 计算音频文件大小
        if let Ok(metadata) = std::fs::metadata(&result.file_path) {
            total_audio_size += metadata.len();
        }

        total_processing_time += result.processing_time;
    }

    println!("\n📈 统计摘要:");
    println!("================");
    println!("✅ 成功处理: {} 个文件", successful_count);
    println!("❌ 处理失败: {} 个文件", failed_count);
    println!("📁 总音频大小: {:.1}MB", total_audio_size as f64 / 1024.0 / 1024.0);
    println!("⏱️  总处理时间: {:?}", total_time);
    println!("🔥 总CPU时间: {:?}", total_processing_time);
    println!("⚡ 平均延迟: {:.2}s", total_processing_time.as_secs_f64() / results.len() as f64);
    println!("🚀 吞吐量: {:.1} files/sec", results.len() as f64 / total_time.as_secs_f64());
    println!("🚀 音频处理速度: {:.1} MB/sec",
        (total_audio_size as f64 / 1024.0 / 1024.0) / total_time.as_secs_f64()
    );

    // 7. 计算并发效率
    let parallel_efficiency = total_processing_time.as_secs_f64() /
        (total_time.as_secs_f64() * max_concurrent as f64);

    println!("⚙️  并发效率: {:.1}%", parallel_efficiency * 100.0);

    if parallel_efficiency < 0.5 {
        println!("💡 建议: 并发效率较低，可以尝试增加批处理大小或优化I/O");
    }

    // 8. 保存结果到文件
    println!("\n💾 保存结果到 batch_results.csv");
    save_results_to_csv(&results, "batch_results.csv")?;

    // 9. 显示成功处理的文本
    println!("\n📝 成功处理的文本预览:");
    println!("========================");
    for result in results.iter().filter(|r| r.success).take(3) {
        println!("📄 {}: {}",
            Path::new(&result.file_path)
                .file_name()
                .unwrap()
                .to_string_lossy(),
            result.text.as_ref().map_or("", |s| s.as_str())
        );
    }

    if successful_count > 3 {
        println!("... 还有 {} 个文件", successful_count - 3);
    }

    // 10. 内存使用情况
    println!("模型统计信息:");
    let final_stats = model.get_stats().await?;
    println!("   - 总请求数: {}", final_stats.total_requests);
    println!("   - 成功请求: {}", final_stats.successful_requests);
    println!("   - 失败请求: {}", final_stats.failed_requests);
    println!("   - 平均处理时间: {:.2?}", final_stats.avg_processing_time);
    println!("   - 当前内存使用: {:.2}MB", final_stats.memory_usage_bytes as f64 / 1024.0 / 1024.0);
    // println!("   - 峰值内存使用: {:.2}MB", final_stats.peak_memory_usage_mb);
    // println!("   - 缓存命中率: {:.1}%", final_stats.cache_hit_rate * 100.0);

    println!("\n🎉 批量处理示例完成!");
    println!("💡 提示: 调整 max_concurrent 和 batch_size 参数以优化性能");

    Ok(())
}

/// 收集指定目录下的音频文件
fn collect_audio_files(dir: &str) -> Result<Vec<AudioFile>, Box<dyn std::error::Error>> {
    let mut audio_files = Vec::new();

    let path = Path::new(dir);
    if !path.exists() {
        println!("⚠️  目录不存在: {}，创建虚拟文件用于演示", dir);

        // 创建虚拟文件用于演示
        audio_files.push(AudioFile {
            path: PathBuf::from(format!("{}/罗文 - 尘缘.wav", dir)),
            size: 8_700_000, // 8.7MB
            format: "WAV".to_string(),
        });

        audio_files.push(AudioFile {
            path: PathBuf::from(format!("{}/罗文 - 尘缘.mp3", dir)),
            size: 11_000_000, // 11MB
            format: "MP3".to_string(),
        });

        return Ok(audio_files);
    }

    let supported_formats = ["wav", "mp3", "flac", "aac", "ogg"];

    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();

        if let Some(extension) = path.extension().and_then(|s| s.to_str()).map(|s| s.to_string()) {
            if supported_formats.contains(&extension.to_lowercase().as_str()) {
                let metadata = std::fs::metadata(&path)?;
                audio_files.push(AudioFile {
                    path,
                    size: metadata.len(),
                    format: extension.to_uppercase(),
                });
            }
        }
    }

    Ok(audio_files)
}

/// 处理单个音频文件
async fn process_audio_file(
    model: &AutoModel,
    audio_file: &AudioFile,
) -> BatchResult {
    let file_path = audio_file.path.to_string_lossy().to_string();
    let start_time = Instant::now();

    match model.recognize_file(&audio_file.path).await {
        Ok(result) => {
            let processing_time = start_time.elapsed();
            BatchResult {
                file_path: file_path.clone(),
                success: true,
                text: Some(result.text),
                confidence: Some(result.confidence),
                processing_time,
                error_message: None,
            }
        }
        Err(e) => {
            let processing_time = start_time.elapsed();
            BatchResult {
                file_path: file_path.clone(),
                success: false,
                text: None,
                confidence: None,
                processing_time,
                error_message: Some(e.to_string()),
            }
        }
    }
}

/// 保存结果到CSV文件
fn save_results_to_csv(results: &[BatchResult], filename: &str) -> Result<(), Box<dyn std::error::Error>> {
    use std::io::Write;

    let mut file = std::fs::File::create(filename)?;

    // 写入CSV头部
    writeln!(file, "文件路径,成功状态,处理时间(ms),置信度,识别文本,错误信息")?;

    // 写入数据
    for result in results {
        writeln!(file, "{},{},{:.2},{},{},{}",
            result.file_path,
            result.success,
            result.processing_time.as_millis(),
            result.confidence.map_or("".to_string(), |c| format!("{:.2}", c)),
            result.text.as_ref().map_or("".to_string(), |t| t.replace(',', "，")),
            result.error_message.as_ref().map_or("".to_string(), |e| e.replace(',', "，"))
        )?;
    }

    println!("✅ 结果已保存到: {}", filename);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_collect_audio_files() {
        // 测试文件收集功能
        let files = collect_audio_files("resources/test_media").unwrap();
        assert!(!files.is_empty());
    }

    #[test]
    fn test_batch_result_creation() {
        // 测试BatchResult创建
        let result = BatchResult {
            file_path: "test.wav".to_string(),
            success: true,
            text: Some("测试文本".to_string()),
            confidence: Some(0.95),
            processing_time: Duration::from_millis(100),
            error_message: None,
        };

        assert!(result.success);
        assert_eq!(result.text.unwrap(), "测试文本");
        assert_eq!(result.confidence.unwrap(), 0.95);
    }
}