//! 特征提取模块
//!
//! 实现各种语音特征提取算法，包括：
//! - FBank（Filter Bank）特征
//! - MFCC（Mel-frequency Cepstral Coefficients）特征
//! - 特征归一化处理

pub mod extractor;
pub mod fbank;
pub mod mfcc;
pub mod normalizer;

// 测试模块
#[cfg(test)]
mod tests;

// Re-export
pub use extractor::*;
pub use fbank::*;
pub use mfcc::*;
pub use normalizer::*;