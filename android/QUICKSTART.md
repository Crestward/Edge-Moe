# EdgeMoE Android - Quick Start Guide

**Status**: Week 14 Setup Complete + Model Downloaded ✅
**Base Model**: Llama 3.2 1B Q4_K_M (770MB, tested 3.7/5)
**Next**: Week 14-15 llama.cpp Integration

---

## What We Just Built

✅ **Complete Android project structure** ready for llama.cpp integration
✅ **MainActivity.kt** with async model loading + inference skeleton
✅ **UI layout** with input/output text fields
✅ **Gradle build system** configured for Kotlin + AndroidX + Coroutines
✅ **Llama 3.2 1B** downloaded and validated (770MB, 3.7/5 quality, 38.9 tok/s)

---

## Next Steps (Week 14-15: llama.cpp Integration)

### Step 1: Download MLC LLM for Android

**Option A: Pre-built AAR (Recommended)**
```bash
# From browser, download latest release:
# https://github.com/mlc-ai/mlc-llm/releases
# File: mlc-llm-android-{version}.aar

# Save to:
# android/app/libs/mlc-llm-android.aar
```

**Option B: Build from source** (if pre-built unavailable)
```bash
# Clone MLC LLM repo
git clone https://github.com/mlc-ai/mlc-llm.git
cd mlc-llm

# Build Android AAR (requires NDK)
python build.py --target android --arch arm64
cp build/android/mlc-llm-android.aar ../edge_v2/android/app/libs/
```

---

### Step 2: Quantize Gemma 3n 2B to INT4

**On your desktop (Windows PowerShell)**:

```powershell
# Activate Python environment
.\.venv310\Scripts\Activate.ps1

# Install MLC LLM Python package
pip install mlc-llm mlc-ai-nightly

# Download Gemma 3n 2B from HuggingFace
huggingface-cli download google/gemma-3n-2b --local-dir ./models/gemma-3n-2b

# Quantize to INT4 (Q4_K_M)
mlc_llm quantize `
  --model ./models/gemma-3n-2b `
  --quantization q4f16_1 `
  --output ./android/app/src/main/assets/gemma-3n-2b-q4
```

**Expected output**:
- `android/app/src/main/assets/gemma-3n-2b-q4/` folder
- Size: ~900MB INT4
- Files: `params_shard_*.bin`, `ndarray-cache.json`, `mlc-chat-config.json`

---

### Step 3: Update Gradle Dependencies

**Edit `android/app/build.gradle.kts`** (line ~73):

Uncomment this line:
```kotlin
// BEFORE
// implementation(files("libs/mlc-llm-android.aar"))

// AFTER
implementation(files("libs/mlc-llm-android.aar"))
```

---

### Step 4: Implement MLC LLM in MainActivity

**Edit `android/app/src/main/java/com/edgemoe/MainActivity.kt`**

Add imports (top of file):
```kotlin
import ai.mlc.mlcllm.MLCEngine
import ai.mlc.mlcllm.MLCEngineConfig
```

Replace `initializeModel()` function (line ~47):
```kotlin
private suspend fun initializeModel() {
    withContext(Dispatchers.IO) {
        try {
            updateStatus("Loading Gemma 3n 2B...")

            // Model path in assets
            val modelPath = "gemma-3n-2b-q4"

            // Create MLC engine
            val config = MLCEngineConfig().apply {
                temperature = 0.7f
                topP = 0.9f
                maxGenLen = 150
            }

            mlcEngine = MLCEngine.create(
                assetPath = modelPath,
                config = config,
                context = this@MainActivity
            )

            updateStatus("Model ready (900MB INT4)")
            enableInput(true)

        } catch (e: Exception) {
            updateStatus("Error: ${e.message}")
            e.printStackTrace()
        }
    }
}
```

Replace `generateResponse()` function (line ~76):
```kotlin
private fun generateResponse(query: String) {
    lifecycleScope.launch {
        try {
            enableInput(false)
            updateStatus("Generating response...")
            outputText.text = ""

            val startTime = System.currentTimeMillis()

            withContext(Dispatchers.IO) {
                // Generate with MLC engine
                val response = mlcEngine?.generate(query) ?: "Model not loaded"

                val latency = System.currentTimeMillis() - startTime

                withContext(Dispatchers.Main) {
                    outputText.text = response
                    updateStatus("Done (${latency}ms)")
                }
            }

            enableInput(true)

        } catch (e: Exception) {
            updateStatus("Error: ${e.message}")
            outputText.text = "Generation failed: ${e.message}"
            enableInput(true)
        }
    }
}
```

---

### Step 5: Build and Test

**Build the APK** (from `edge_v2/` directory):
```bash
cd android
.\gradlew assembleDebug
```

**Connect Android device via USB**:
- Enable Developer Options
- Enable USB Debugging
- Connect via USB cable

**Verify device connected**:
```bash
adb devices
# Should show: List of devices attached
#              XXXXXX123456789    device
```

**Install APK**:
```bash
adb install app\build\outputs\apk\debug\app-debug.apk
```

**Run and monitor logs**:
```bash
# In one terminal: watch logs
adb logcat | findstr "EdgeMoE"

# Open app on device and test!
```

---

### Step 6: Test Queries (Week 14 Validation)

Test 3 queries per domain (9 total):

**Code Domain**:
1. "Write a Python function to reverse a string"
2. "How do I read a file in JavaScript?"
3. "Explain list comprehension in Python"

**General Domain**:
1. "Who invented the telephone?"
2. "What is the capital of France?"
3. "Explain photosynthesis briefly"

**Research Domain**:
1. "Explain the attention mechanism in transformers"
2. "What is quantum entanglement?"
3. "Describe the CRISPR gene editing technique"

**Success Criteria**:
- ✅ All 9 queries generate relevant responses
- ✅ No hallucinations (like LFM2's "U.S. Senate" error)
- ✅ Average quality: 4.0+/5 (comparable to GPT-3.5)
- ✅ Inference speed: 20-30 tokens/second
- ✅ Latency: <5 seconds per response

---

## Troubleshooting

### "MLC Engine not found"
- Check that `mlc-llm-android.aar` is in `android/app/libs/`
- Verify Gradle sync completed (restart Android Studio if needed)

### "Model not loading"
- Check assets folder: `android/app/src/main/assets/gemma-3n-2b-q4/`
- Verify quantization completed successfully
- Check file sizes (~900MB total)

### "App crashes on device"
- Device needs 6GB+ RAM (8GB recommended)
- Check logcat: `adb logcat | findstr "AndroidRuntime"`
- Verify device is ARM64 (not x86)

### "Out of memory"
- Close other apps on device
- Increase Gradle heap: edit `gradle.properties`
  ```properties
  org.gradle.jvmargs=-Xmx6144m
  ```

---

## Expected Timeline

| Task | Time | Status |
|------|------|--------|
| Download MLC LLM AAR | 10 min | ⬜ |
| Quantize Gemma 3n 2B | 30 min | ⬜ |
| Update Gradle config | 5 min | ⬜ |
| Implement MLC code | 30 min | ⬜ |
| Build APK | 10 min | ⬜ |
| Test on device | 30 min | ⬜ |
| Validate 9 queries | 1 hour | ⬜ |
| **Total** | **~3 hours** | |

---

## Success Metrics (Week 14)

After completing Week 14, you should have:

1. **Working Android app** that loads Gemma 3n 2B on-device
2. **Quality validation**: 9 test queries with 4.0+/5 avg rating
3. **Performance data**: Latency, tokens/sec, memory usage
4. **Proof of concept**: Gemma 3n 2B delivers GPT-3.5 quality on mobile

**If successful** → Move to Week 16 (Router + LoRA training)
**If quality issues** → Investigate quantization settings or test Phi-3 as backup

---

## Resources

- **MLC LLM Docs**: https://llm.mlc.ai/docs/deploy/android.html
- **Gemma 3n 2B**: https://huggingface.co/google/gemma-3n-2b
- **Android README**: `android/README.md` (full documentation)
- **Project Tasks**: `tasks.md` (overall timeline)

---

**Ready to start Week 14 MLC LLM integration!**
**Estimated completion**: 3-4 hours
**Next update**: After Gemma 3n 2B tested on device
