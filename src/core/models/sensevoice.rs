//! SenseVoice模型支持
//!
//! 实现多语言语音识别模型SenseVoice的支持

use std::collections::HashMap;

/// 语言ID映射
/// 对应 Python 版本中的 self.lid_dict
pub fn get_language_id(lang: &str) -> i32 {
    let lid_dict: HashMap<&str, i32> = [
        ("auto", 0),
        ("zh", 3),
        ("en", 4),
        ("yue", 7),
        ("ja", 11),
        ("ko", 12),
        ("nospeech", 13),
    ].iter().cloned().collect();

    *lid_dict.get(lang).unwrap_or(&0) // 默认为auto
}

/// 文本规范化选项映射
/// 对应 Python 版本中的 textnorm_list
pub fn get_textnorm_id(norm: &str) -> i32 {
    let norm_dict: HashMap<&str, i32> = [
        ("woitn", 15), // without inverse text normalization
        ("witn", 14),  // with inverse text normalization
    ].iter().cloned().collect();

    *norm_dict.get(norm).unwrap_or(&15) // 默认为woitn
}

/// 解析语言和文本规范化标签
/// 对应 Python 版本中的 read_tags
pub fn read_tags(language: &str, textnorm: &str) -> (Vec<i32>, Vec<i32>) {
    let lang_id = get_language_id(language);
    let norm_id = get_textnorm_id(textnorm);
    
    (vec![lang_id], vec![norm_id])
}
