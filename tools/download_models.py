#!/usr/bin/env python3
import os
import sys
import urllib.request
import hashlib

MODELS = [
    {
        "name": "Paraformer (Quantized)",
        "url": "https://modelscope.cn/models/damo/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-onnx/resolve/master/model_quant.onnx",
        "path": "resources/test_models/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-onnx/model_quant.onnx",
    },
    {
        "name": "Paraformer Tokens",
        "url": "https://modelscope.cn/models/damo/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-onnx/resolve/master/tokens.txt",
        "path": "resources/test_models/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-onnx/tokens.txt",
    },
    {
        "name": "VAD (Quantized)",
        "url": "https://modelscope.cn/models/damo/speech_fsmn_vad_zh-cn-16k-common-onnx/resolve/master/model_quant.onnx",
        "path": "resources/test_models/speech_fsmn_vad_zh-cn-16k-common-onnx/model_quant.onnx",
    },
    {
        "name": "Example Audio",
        "url": "https://modelscope.cn/models/damo/speech_campplus_speaker-diarization_common/resolve/master/examples/2speakers_example.wav",
        "path": "resources/test_models/speech_campplus_speaker-diarization_common/examples/2speakers_example.wav",
    }
]

def download_file(url, path):
    if os.path.exists(path):
        # Check if it's likely a Git LFS pointer (small text file)
        if os.path.getsize(path) < 2048:
            with open(path, 'rb') as f:
                header = f.read(100)
                if b"version https://git-lfs.github.com/spec/v1" in header:
                    print(f"🔄 Re-downloading LFS pointer: {path}")
                    os.remove(path)
                else:
                    print(f"✅ Skipping existing file: {path}")
                    return
        else:
            print(f"✅ Skipping existing file: {path}")
            return

    print(f"⬇️  Downloading {url} -> {path}...")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    
    try:
        urllib.request.urlretrieve(url, path)
        print(f"   Success! ({os.path.getsize(path) / 1024 / 1024:.2f} MB)")
    except Exception as e:
        print(f"❌ Failed to download {path}: {e}")

def main():
    print("🚀 Downloading models from ModelScope...")
    
    # Ensure resources directory exists
    os.makedirs("resources", exist_ok=True)
    
    for model in MODELS:
        download_file(model["url"], model["path"])
        
    print("\n✨ All downloads completed!")

if __name__ == "__main__":
    main()
