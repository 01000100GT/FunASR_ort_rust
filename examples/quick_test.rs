//! Quick test without external dependencies

use std::path::PathBuf;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("🎙️  FunASR Rust - Quick Test");
    println!("=============================");

    test_files()?;

    println!("\n✅ 测试完成！");
    Ok(())
}

fn test_files() -> Result<(), Box<dyn std::error::Error>> {
    println!("\n📁 测试文件存在性...");

    let paths = vec![
        ("Paraformer模型", "resources/test_models/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-onnx/model_quant.onnx"),
        ("词汇表", "resources/test_models/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-onnx/tokens.txt"),
        ("测试音频", "resources/test_models/speech_campplus_speaker-diarization_common/examples/2speakers_example.wav"),
    ];

    for (name, path) in paths {
        let path = PathBuf::from(path);
        if path.exists() {
            let metadata = std::fs::metadata(&path)?;
            let size_mb = metadata.len() / 1024 / 1024;

            println!("✅ {}: 存在 ({} MB)", name, size_mb);

            // 如果是音频文件，显示额外信息
            if path.extension().map_or(false, |ext| ext == "wav") {
                if let Ok(info) = get_wav_info(&path) {
                    println!("   采样率: {} Hz, 时长: {:.2}秒", info.sample_rate, info.duration);
                }
            }
        } else {
            println!("❌ {}: 不存在", name);
        }
    }

    // 测试词汇表
    test_vocabulary()?;

    Ok(())
}

fn test_vocabulary() -> Result<(), Box<dyn std::error::Error>> {
    println!("\n📚 测试词汇表...");

    let token_path = PathBuf::from("resources/test_models/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-onnx/tokens.txt");

    if !token_path.exists() {
        return Ok(());
    }

    let content = std::fs::read_to_string(&token_path)?;
    let lines: Vec<&str> = content.lines().collect();
    let total_lines = lines.len();

    println!("✅ 词汇表加载成功:");
    println!("   总行数: {}", total_lines);

    // 显示前10行
    println!("\n   前10行:");
    for (i, line) in lines.iter().take(10).enumerate() {
        if let Some((token, id_str)) = line.split_once(' ') {
            if let Ok(id) = id_str.parse::<usize>() {
                println!("     {}: {} -> \"{}\"", i + 1, id, token);

                // 检查是否是中文
                if token.chars().any(|c| is_chinese_char(c)) {
                    println!("         🇨🇳 中文字符");
                }
            }
        }
    }

    // 检查特殊token
    let special_tokens = ["<blank>", "<s>", "</s>", "<unk>"];
    println!("\n   特殊token检查:");
    for special in &special_tokens {
        let found = lines.iter().any(|line| line.contains(special));
        println!("     \"{}\": {}", special, if found { "✅ 存在" } else { "❌ 不存在" });
    }

    // 显示一些有趣的事实
    println!("\n   📊 统计信息:");
    let chinese_chars = content.chars().filter(|c| is_chinese_char(*c)).count();
    let english_chars = content.chars().filter(|c| ('a'..='z').contains(&c) || ('A'..='Z').contains(&c)).count();
    println!("     中文字符数: {}", chinese_chars);
    println!("     英文字符数: {}", english_chars);

    Ok(())
}

fn is_chinese_char(c: char) -> bool {
    let cp = c as u32;
    (0x4E00..=0x9FFF).contains(&cp) // CJK Unified Ideographs
}

struct WavInfo {
    sample_rate: u32,
    channels: u16,
    duration: f32,
}

fn get_wav_info(path: &PathBuf) -> Result<WavInfo, Box<dyn std::error::Error>> {
    let audio_bytes = std::fs::read(path)?;

    if audio_bytes.len() < 44 {
        return Err("文件太小，不是有效的WAV文件".into());
    }

    // 检查RIFF和WAVE标识
    let riff_header = &audio_bytes[0..4];
    let wave_header = &audio_bytes[8..12];

    if riff_header != b"RIFF" || wave_header != b"WAVE" {
        return Err("不是有效的WAV格式".into());
    }

    // 获取音频信息
    let sample_rate = u32::from_le_bytes([
        audio_bytes[24], audio_bytes[25], audio_bytes[26], audio_bytes[27]
    ]);

    let channels = u16::from_le_bytes([audio_bytes[22], audio_bytes[23]]);
    let data_size = u32::from_le_bytes([
        audio_bytes[40], audio_bytes[41], audio_bytes[42], audio_bytes[43]
    ]);

    let duration = data_size as f32 / (sample_rate as f32 * channels as f32 * 2.0); // 16-bit PCM

    Ok(WavInfo {
        sample_rate,
        channels,
        duration,
    })
}