# EdgeMoE Android App

**Status**: Week 14-15 Mobile POC Setup Complete
**Target**: <1GB offline Android app with good quality
**Base Model**: Llama 3.2 1B Q4_K_M GGUF (770MB)

---

## Project Structure

```
android/
├── app/
│   ├── src/main/
│   │   ├── java/com/edgemoe/
│   │   │   └── MainActivity.kt          # Main activity (model loading + inference)
│   │   ├── res/
│   │   │   ├── layout/
│   │   │   │   └── activity_main.xml    # UI layout (input/output)
│   │   │   └── values/
│   │   │       ├── strings.xml
│   │   │       ├── colors.xml
│   │   │       └── themes.xml
│   │   └── AndroidManifest.xml
│   ├── build.gradle.kts                 # App-level build config
│   ├── proguard-rules.pro              # ProGuard rules for release
│   └── libs/                            # MLC LLM AAR (to be added)
├── gradle/
│   └── wrapper/
│       └── gradle-wrapper.properties
├── build.gradle.kts                     # Project-level build config
├── settings.gradle.kts
├── gradle.properties
└── README.md (this file)
```

---

## Requirements

**Development**:
- Android Studio (installed) + SDK 34 + NDK
- Gradle 8.2+
- JDK 8+
- 20GB+ free disk space (for models + build)

**Target Devices**:
- Android 8.0+ (API 26+)
- 6GB+ RAM (8GB+ recommended)
- ARM64 architecture (arm64-v8a)
- 2GB+ free storage

---

## Current Status (Week 14 Setup)

### ✅ Completed
- Android project structure created
- Gradle build configuration (Kotlin, AndroidX, Coroutines)
- Basic UI layout (input text, output text, generate button)
- MainActivity skeleton with async coroutines
- Resource files (strings, colors, themes)
- ProGuard rules for llama.cpp
- Llama 3.2 1B Q4_K_M downloaded and tested (3.7/5 quality, 38.9 tok/s)

### 🔄 In Progress (Week 14-15)
- llama.cpp Android library integration
- GGUF model packaging in assets
- On-device testing and validation

### ⬜ Next Steps (Week 16-17)
- Router training (MobileBERT or keyword-based)
- LoRA expert training on Llama 3.2 1B base
- Multi-expert cache manager

---

## Building the App

### From VS Code Terminal (Recommended)

**Build debug APK**:
```bash
cd android
.\gradlew assembleDebug
```

**Install on connected device**:
```bash
adb install app/build/outputs/apk/debug/app-debug.apk
```

**View logs**:
```bash
adb logcat | findstr "EdgeMoE"
```

**Build release APK** (requires signing):
```bash
.\gradlew assembleRelease
```

---

## Week 14-15: MLC LLM Integration

### Step 1: Download MLC LLM AAR

```bash
# From project root
cd android/app/libs
# Download MLC LLM Android library from:
# https://github.com/mlc-ai/mlc-llm/releases
# File: mlc-llm-android-0.1.0.aar (or latest)
```

### Step 2: Update `app/build.gradle.kts`

Uncomment the MLC LLM dependency:
```kotlin
dependencies {
    // ...
    implementation(files("libs/mlc-llm-android.aar"))
}
```

### Step 3: Download & Quantize Gemma 3n 2B

**On desktop (Python)**:
```bash
# Install MLC LLM
pip install mlc-llm

# Download Gemma 3n 2B
huggingface-cli download google/gemma-3n-2b

# Quantize to INT4
mlc_llm quantize \
  --model google/gemma-3n-2b \
  --quantization q4f16_1 \
  --output android/app/src/main/assets/gemma-3n-2b-q4
```

**Expected size**: ~900MB INT4

### Step 4: Update MainActivity.kt

Replace TODOs with actual MLC LLM code:
```kotlin
// Initialize model
private suspend fun initializeModel() {
    withContext(Dispatchers.IO) {
        val modelPath = "${filesDir.absolutePath}/gemma-3n-2b-q4"
        mlcEngine = MLCEngine.create(modelPath, MLCEngineConfig(
            temperature = 0.7f,
            topP = 0.9f,
            maxTokens = 150
        ))
        updateStatus("Model ready (900MB INT4)")
    }
}

// Generate response
private suspend fun generateResponse(query: String): String {
    return withContext(Dispatchers.IO) {
        mlcEngine?.generate(query) ?: "Model not loaded"
    }
}
```

---

## Architecture Timeline

### Week 14-15: Single Model POC
```
User Query → Gemma 3n 2B → Response
```
- **Goal**: Prove Gemma 3n 2B works on-device
- **Size**: ~900MB
- **Quality**: Validate GPT-3.5 level

### Week 16-17: Full MoE System
```
User Query → Router → Expert Selection → LoRA + Gemma Base → Response
```
- **Router**: MobileBERT (100MB) or keyword-based (0MB)
- **Base**: Gemma 3n 2B (900MB)
- **LoRAs**: 3x adapters (21MB)
- **Total**: ~1,021MB (2% over budget, acceptable)

---

## Key Components

### MainActivity.kt
- **Model Loading**: Initialize Gemma 3n 2B on app start
- **Inference**: Generate text from user queries
- **UI Updates**: Async coroutines for non-blocking UI
- **Error Handling**: Try-catch with status messages

### activity_main.xml
- **Input**: Multi-line EditText for queries
- **Output**: Scrollable TextView for responses
- **Status**: Real-time status updates (loading, generating, done)
- **Progress**: ProgressBar during generation

---

## Performance Targets

| Metric | Target | Validation Method |
|--------|--------|-------------------|
| **Model Size** | <1GB | Check APK size |
| **Load Time** | <10s | Time model init |
| **Inference Speed** | 20-30 tok/s | Benchmark on device |
| **Quality** | 4.0+/5 | Human eval vs GPT-3.5 |
| **Memory Usage** | <2GB RAM | Android Profiler |
| **Battery Drain** | <20%/hour | Battery historian |

---

## Testing Strategy

### Week 14 Tests (Single Model)
1. Load Gemma 3n 2B on device
2. Test 9 queries (3 per domain: code, general, research)
3. Compare responses with desktop GPT-3.5
4. Measure latency, memory, battery

### Week 16 Tests (Full MoE)
1. Router accuracy on-device (target: 85%+)
2. Cache hit rate (target: 60%+)
3. Expert loading time (target: <100ms)
4. End-to-end latency (target: <5s)

---

## Troubleshooting

### Build Issues

**Gradle sync failed**:
```bash
# In android/ directory
.\gradlew clean
.\gradlew build --refresh-dependencies
```

**NDK not found**:
- Open Android Studio → Tools → SDK Manager → SDK Tools
- Install "NDK (Side by side)"

**Out of memory during build**:
- Edit `gradle.properties`:
```properties
org.gradle.jvmargs=-Xmx6144m -Dfile.encoding=UTF-8
```

### Runtime Issues

**App crashes on launch**:
```bash
# Check logcat for errors
adb logcat | findstr "EdgeMoE\|AndroidRuntime"
```

**Model not loading**:
- Verify assets folder contains quantized model
- Check file permissions in AndroidManifest.xml
- Ensure device has 2GB+ free RAM

**Slow inference**:
- Check device specs (6GB+ RAM required)
- Verify INT4 quantization (not FP16)
- Profile with Android Studio Profiler

---

## Size Optimization Tips

If over 1GB budget:

1. **Reduce LoRA rank**: 32 → 16 (saves 10MB)
2. **Use smaller router**: MobileBERT → TinyBERT (saves 50MB)
3. **Use keyword router**: Remove model router (saves 100MB)
4. **Aggressive quantization**: INT4 → INT3 (saves 200MB, quality loss)

---

## Next Steps (Week 14)

1. **Download MLC LLM AAR** from GitHub releases
2. **Quantize Gemma 3n 2B** to INT4 using MLC LLM
3. **Copy model to assets** (`app/src/main/assets/`)
4. **Update MainActivity.kt** with MLC LLM code
5. **Build and test** on physical device (6GB+ RAM)
6. **Validate quality** with 9 test queries
7. **Measure performance** (speed, memory, battery)

**Estimated Time**: 6-8 hours
**Blockers**: Need MLC LLM documentation for Gemma 3n 2B

---

## References

- [MLC LLM Android Tutorial](https://llm.mlc.ai/docs/deploy/android.html)
- [Gemma 3n 2B on HuggingFace](https://huggingface.co/google/gemma-3n-2b)
- [EdgeMoE Mobile Deployment Plan](../MOBILE_DEPLOYMENT_PLAN.md)
- [LFM2 to Gemma Switch Decision](../docs/lfm2_to_gemma_switch.md)

---

**Status**: Ready for Week 14 MLC LLM integration
**Last Updated**: December 27, 2024
