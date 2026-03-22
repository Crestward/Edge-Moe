# EdgeMoE: On-Device Mixture of Experts for Mobile

> ⚠️ **Project Status: Indefinite Hiatus**
>
> EdgeMoE is currently on **indefinite hiatus**. Development has been paused in light of Google's [Edge Gallery](https://github.com/nicholasgasior/edge-gallery) and the **Offgrid** app, which are tackling similar on-device AI experiences. The core offline model inference **works** and has been validated on Android — this project may be revisited in the future, as the concept of **modular, pluggable knowledge packs** (domain-specific LoRA experts that can be added/removed at will) remains a compelling and unique direction.

---

**Efficient domain-specific AI for Android without cloud dependency**

EdgeMoE is an open-source framework for running Mixture-of-Experts (MoE) language models directly on Android devices using LoRA adapters and lightweight routing. Get GPT-3.5 level responses for code, research, and general queries — completely offline, with full privacy.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Android](https://img.shields.io/badge/Platform-Android%208.0%2B-green.svg)](https://www.android.com/)
[![Model](https://img.shields.io/badge/Model-Llama%203.2%201B-blue.svg)](https://huggingface.co/meta-llama/Llama-3.2-1B)
[![Status](https://img.shields.io/badge/Status-Hiatus-orange.svg)](#)

---

## 🚀 Key Features

- **📱 On-Device Inference** — Runs entirely on Android (no cloud, no API costs)
- **🎯 Domain Specialization** — 3 LoRA experts (Code, Research, General) for better quality
- **🧠 Lightweight Router** — Model2Vec ONNX router (85-90% accuracy, <100ms latency)
- **⚡ Fast** — llama.cpp + Q4_K_M quantization (30-40 tok/s on modern phones)
- **🔒 Privacy-First** — All data stays on device, zero telemetry
- **💾 Small** — <1GB total (770MB base + 3×100MB LoRA experts)
- **🧩 Modular Knowledge Packs** — Swap domain experts in and out without retraining the base model

---

## 🏗️ Architecture

```
User Query
    ↓
[Model2Vec Router] (ONNX, 29KB)
    ↓
Domain Classification (code/research/general)
    ↓
[LoRA Expert Selection] (100MB each)
    ↓
[Llama 3.2 1B Q4_K_M Base] (770MB)
    ↓
Response (streaming)
```

**Key Components:**
- **Base Model:** Llama 3.2 1B Instruct (Q4_K_M quantization)
- **Router:** Model2Vec 256-dim embeddings → Logistic Regression
- **Experts:** LoRA adapters (rank=32) trained on domain-specific data
- **Inference:** llama.cpp (C++ JNI bindings for Android)

---

## 📦 Installation

### Prerequisites

- **Development:**
  - Android Studio 2022.3+ (Hedgehog)
  - Android SDK 34 + NDK 26+
  - CMake 3.22+
  - JDK 17+
  - Python 3.10+ (for training scripts)

- **Target Devices:**
  - Android 8.0+ (API 26+)
  - 6GB+ RAM (8GB recommended)
  - ARM64 architecture (arm64-v8a)
  - 2GB+ free storage

### Build from Source

1. **Clone the repository:**
   ```bash
   git clone https://github.com/YOUR_USERNAME/edgemoe-mobile.git
   cd edgemoe-mobile
   ```

2. **Build native libraries:**
   ```bash
   # On Windows (PowerShell)
   powershell -ExecutionPolicy Bypass -File build_native.ps1

   # On Linux/macOS
   chmod +x build_native.sh
   ./build_native.sh
   ```

3. **Build Android APK:**
   ```bash
   cd android
   ./gradlew assembleDebug
   ```

4. **Install:**
   ```bash
   adb install app/build/outputs/apk/debug/app-debug.apk
   ```

**See [docs/BUILD_INSTRUCTIONS.md](docs/BUILD_INSTRUCTIONS.md) for detailed build instructions.**

---

## 🎯 Usage

### Android App

**Basic inference:**
1. Launch the EdgeMoE app
2. Type your query in the input box
3. Press "Generate"
4. Watch the router select the expert (Code/Research/General)
5. Response streams in real-time

**Examples:**
- **Code:** "Write a Python function to check if a number is prime"
- **Research:** "Explain the methodology of a double-blind clinical trial"
- **General:** "What are the health benefits of green tea?"

### Python Training Scripts

**Train custom LoRA experts:**

```bash
python runpod/train_lora_expert.py \
  --domain code \
  --data_file data/balanced/code_balanced.jsonl \
  --output_dir checkpoints/lora_code \
  --base_model meta-llama/Llama-3.2-1B-Instruct \
  --epochs 3 \
  --batch_size 4
```

**Train Model2Vec router:**

```bash
python runpod/train_mobilebert_router.py \
  --data_dir data/balanced \
  --output_dir models/router \
  --model_name minishlab/M2V_base_output \
  --epochs 10
```

**See [docs/LORA_TRAINING_PLAN.md](docs/LORA_TRAINING_PLAN.md) for training guides.**

---

## 📁 Project Structure

```
edgemoe-mobile/
├── android/                    # Android app (Kotlin + JNI)
│   ├── app/src/main/
│   │   ├── java/com/edgemoe/
│   │   │   ├── MainActivity.kt          # Main activity + inference
│   │   │   ├── LlamaAndroid.kt          # llama.cpp JNI wrapper
│   │   │   ├── Model2VecRouter.kt       # ONNX router
│   │   │   └── BPETokenizer.kt          # Tokenizer for router
│   │   ├── assets/                      # ONNX models + tokenizer
│   │   └── jniLibs/arm64-v8a/          # Compiled native libs
│   └── build.gradle.kts
├── llama.cpp/                  # Submodule: llama.cpp for inference
│   └── examples/android-jni/
│       └── llama-android.cpp            # JNI bindings (UTF-8 fix)
├── runpod/                     # Training scripts (Python)
│   ├── train_lora_expert.py             # LoRA expert training
│   ├── train_mobilebert_router.py       # Router training
│   └── README.md
├── scripts/                    # Utility scripts
│   ├── export_model2vec_onnx.py         # Router export
│   └── validate_onnx_router.py          # Router validation
├── tests/                      # Test scripts
│   ├── test_llama32_1b.py               # Base model tests
│   └── demo.py                          # Desktop demo
├── src/                        # Core Python modules
│   ├── models/                          # Model architectures
│   ├── training/                        # Training utils
│   └── router/                          # Router modules
├── .gitignore                  # Git ignore rules
├── LICENSE                     # MIT License
├── README.md                   # This file
└── requirements.txt            # Python dependencies
```

---

## 🧪 Performance

Tested on **Samsung Galaxy S21 (Snapdragon 888, 8GB RAM)**:

| Metric | Value |
|--------|-------|
| **Model Load Time** | ~5-8 seconds |
| **Inference Speed** | 30-40 tokens/s |
| **Router Latency** | <100ms |
| **Memory Usage** | ~1.5GB RAM |
| **APK Size** | 872MB (with all experts) |
| **Router Accuracy** | 85-90% (3-class) |

---

## 🔬 Technical Details

### Model Quantization

- **Format:** GGUF Q4_K_M (4-bit quantization)
- **Base Model:** Llama 3.2 1B Instruct (770MB)
- **Precision:** Mixed 4-bit/6-bit (important matrices use 6-bit)
- **Quality:** ~3.7/5 vs FP16 baseline

### LoRA Configuration

```python
{
    "r": 32,                    # LoRA rank
    "lora_alpha": 64,           # Scaling factor
    "target_modules": [
        "q_proj", "k_proj",
        "v_proj", "o_proj"
    ],
    "lora_dropout": 0.05,
    "bias": "none"
}
```

### Router Architecture

- **Model:** Model2Vec (PoNet + StaticEmbedding)
- **Dimensions:** 256
- **Classifier:** Logistic Regression (L2 regularization)
- **Format:** ONNX (optimized for mobile)
- **Size:** 29KB

---

## 🗺️ Roadmap

### What Works ✅
- [x] Llama 3.2 1B on-device inference
- [x] LoRA expert training pipeline
- [x] Model2Vec ONNX router
- [x] Streaming generation with UTF-8 fix
- [x] Auto-scroll UI
- [x] 3 domain experts (Code, Research, General)

### Future Ideas (Post-Hiatus) 💡
- [ ] **Modular knowledge packs** — user-installable domain expert add-ons
- [ ] Router accuracy improvements (target: 90%+)
- [ ] Expert cache optimization
- [ ] iOS port (Swift + llama.cpp)
- [ ] Custom expert training UI
- [ ] Hexagon NPU acceleration (Snapdragon)

---

## 📄 License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

**Third-Party Licenses:**
- [llama.cpp](https://github.com/ggerganov/llama.cpp) — MIT License
- [Model2Vec](https://github.com/MinishLab/model2vec) — MIT License
- [ONNX Runtime](https://github.com/microsoft/onnxruntime) — MIT License

---

## 🙏 Acknowledgments

- **[llama.cpp](https://github.com/ggerganov/llama.cpp)** by Georgi Gerganov — Efficient LLM inference in C++
- **[Model2Vec](https://github.com/MinishLab/model2vec)** by MinishLab — Distilled embeddings
- **[Llama 3.2](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct)** by Meta — Base model
- **[PEFT](https://github.com/huggingface/peft)** by Hugging Face — LoRA training

---

**Built with ❤️ for privacy-first mobile AI**
