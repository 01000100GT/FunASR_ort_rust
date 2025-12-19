# FunASR Rust 项目代码组织结构

```
funasr-ort-rust/
├── Cargo.toml                     # 项目配置
├── README.md                      # 项目说明
├── src/                           # 源代码目录
│   ├── lib.rs                     # 库入口，导出公共API
│   ├── main.rs                    # 二进制入口（可选）
│   │
│   ├── api/                       # API层 - 对外接口
│   │   ├── mod.rs                 # API模块导出
│   │   ├── auto_model.rs          # AutoModel自动模型系统
│   │   ├── funasr.rs              # FunASR主API接口
│   │   └── types.rs               # 公共类型定义
│   │
│   ├── services/                  # 服务层 - 业务逻辑
│   │   ├── mod.rs                 # 服务模块导出
│   │   ├── asr_service.rs         # 语音识别服务
│   │   ├── vad_service.rs         # VAD服务
│   │   ├── punc_service.rs        # 标点恢复服务
│   │   └── speaker_service.rs     # 说话人识别服务
│   │
│   ├── core/                      # 核心层 - 核心功能
│   │   ├── mod.rs                 # 核心模块导出
│   │   ├── models/                # 模型管理
│   │   │   ├── mod.rs
│   │   │   ├── paraformer.rs      # Paraformer模型
│   │   │   ├── vad.rs             # VAD模型
│   │   │   ├── punc.rs            # 标点恢复模型
│   │   │   └── speaker.rs         # 说话人识别模型
│   │   │
│   │   ├── features/              # 特征提取
│   │   │   ├── mod.rs
│   │   │   ├── fbank.rs           # FBANK特征
│   │   │   ├── cmvn.rs            # CMVN归一化
│   │   │   └── extractor.rs       # 特征提取器
│   │   │
│   │   ├── inference/             # 推理引擎
│   │   │   ├── mod.rs
│   │   │   ├── onnx_runtime.rs    # ONNX运行时封装
│   │   │   ├── session.rs         # 推理会话管理
│   │   │   └── tensor.rs          # Tensor操作封装
│   │   │
│   │   └── pipeline/              # 处理流水线
│   │       ├── mod.rs
│   │       ├── asr_pipeline.rs    # ASR处理流水线
│   │       └── pipeline.rs        # 流水线框架
│   │
│   ├── infrastructure/            # 基础设施层
│   │   ├── mod.rs                 # 基础设施模块导出
│   │   ├── audio/                 # 音频处理
│   │   │   ├── mod.rs
│   │   │   ├── processor.rs       # 音频处理器
│   │   │   ├── resampler.rs       # 重采样
│   │   │   └── vad.rs             # VAD预处理
│   │   │
│   │   ├── config/                # 配置管理
│   │   │   ├── mod.rs
│   │   │   ├── parser.rs          # 配置解析
│   │   │   └── validator.rs       # 配置验证
│   │   │
│   │   ├── error/                 # 错误处理
│   │   │   ├── mod.rs
│   │   │   ├── types.rs           # 错误类型定义
│   │   │   └── handler.rs         # 错误处理器
│   │   │
│   │   └── utils/                 # 工具函数
│   │       ├── mod.rs
│   │       ├── logging.rs         # 日志工具
│   │       └── metrics.rs         # 性能指标
│   │
│   └── prelude/                   # 常用导入
│       └── mod.rs                 # 重新导出常用类型和trait
│
├── examples/                      # 示例代码
│   ├── basic_usage.rs             # 基础使用示例
│   ├── batch_processing.rs        # 批量处理示例
│   ├── realtime_asr.rs            # 实时ASR示例
│   └── custom_model.rs            # 自定义模型示例
│
├── tests/                         # 测试目录
│   ├── integration/               # 集成测试
│   └── unit/                      # 单元测试
│
├── benches/                       # 性能测试
├── resources/                     # 资源文件
│   └── models/                    # 模型文件
│
└── docs/                          # 文档目录
    ├── architecture.md            # 架构文档
    └── api_reference.md           # API参考
```