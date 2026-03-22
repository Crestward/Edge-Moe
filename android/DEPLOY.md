# EdgeMoE Android - Deployment Guide

**App**: EdgeMoE Mobile POC
**Base Model**: Llama 3.2 1B Q4_K_M (770MB)
**Target**: Android 8.0+ (API 26+), 6GB+ RAM

---

## Build Status

### ✅ Completed (Week 14-15)
- Android project structure created
- Llama 3.2 1B model downloaded (770MB)
- Model copied to assets directory
- Kotlin wrapper for llama.cpp created (`LlamaAndroid.kt`)
- MainActivity updated for llama.cpp integration
- JNI bindings structure created

### ⏳ Pending
- Native library compilation (`libllama-android.so`)
- On-device testing
- Performance benchmarking

---

## Prerequisites

### Development Machine
- ✅ Windows 10/11
- ✅ Android Studio installed
- ✅ Android SDK Platform 34 installed
- ✅ Android NDK 26.1+ installed
- ✅ CMake 3.22.1+ installed

### Target Device
- Android 8.0+ (API 26+)
- 6GB+ RAM (8GB+ recommended)
- ARM64 processor (arm64-v8a)
- 2GB+ free storage
- USB debugging enabled

---

## Step-by-Step Deployment

### Step 1: Build Native Library

**IMPORTANT**: Before building the APK, you must compile the native library.

```bash
# Follow instructions in:
android/BUILD_NATIVE.md

# This creates:
# android/app/src/main/jniLibs/arm64-v8a/libllama-android.so
```

**Estimated time**: 30-60 minutes (first time)

---

### Step 2: Build APK

#### Option A: Command Line (Recommended)

```bash
# From project root
cd android

# Build debug APK
.\gradlew assembleDebug

# Output:
# android\app\build\outputs\apk\debug\app-debug.apk
# Expected size: ~790MB (770MB model + 20MB app)
```

#### Option B: Android Studio

1. Open `android/` folder in Android Studio
2. Wait for Gradle sync to complete
3. Build → Build Bundle(s) / APK(s) → Build APK(s)
4. Wait for build (may take 5-10 minutes first time)
5. APK location shown in notification

---

### Step 3: Install on Device

#### Prepare Device

1. **Enable Developer Options**:
   - Settings → About Phone
   - Tap "Build Number" 7 times
   - Developer Options now visible

2. **Enable USB Debugging**:
   - Settings → Developer Options
   - Toggle "USB Debugging" ON
   - Confirm prompt

3. **Connect via USB**:
   - Use USB cable
   - Select "File Transfer" mode
   - Accept "Allow USB Debugging" prompt on device

4. **Verify Connection**:
```bash
adb devices

# Should show:
# List of devices attached
# ABC123DEF456    device
```

#### Install APK

```bash
# From android/ directory
adb install app\build\outputs\apk\debug\app-debug.apk

# Or force reinstall:
adb install -r app\build\outputs\apk\debug\app-debug.apk

# Success message:
# Performing Streamed Install
# Success
```

---

### Step 4: Run and Test

1. **Launch App**:
   - Open EdgeMoE app from device home screen
   - Wait for "Loading Llama 3.2 1B..." message
   - Status will show "Model ready" when loaded (may take 10-30s first time)

2. **Test Generation**:

**CODE Test**:
```
Input: Write a Python function to reverse a string
Expected: Working Python code with docstring
```

**GENERAL Test**:
```
Input: Who invented the telephone?
Expected: "Alexander Graham Bell invented the telephone in 1876..."
```

**RESEARCH Test**:
```
Input: Explain the attention mechanism in transformers
Expected: Technical explanation of attention in neural networks
```

3. **Check Logs**:
```bash
# Monitor app logs
adb logcat | findstr "EdgeMoE\|LlamaAndroid"

# Look for:
# - "Model loaded successfully"
# - "Generated X tokens in Yms"
# - Any error messages
```

---

### Step 5: Benchmark Performance

#### Measure Load Time

First app launch:
- **Target**: <30 seconds to "Model ready"
- **Desktop reference**: 1.1s

#### Measure Inference Speed

Run 3 test queries (50 tokens each):
- **Target**: 20-30 tokens/second
- **Desktop reference**: 38.9 tokens/second

#### Measure Memory

```bash
# Check memory usage
adb shell dumpsys meminfo com.edgemoe

# Look for:
# TOTAL PSS: Should be <2GB
```

#### Measure Battery

1. Fully charge device
2. Note battery percentage
3. Run continuous generation for 30 minutes
4. Note battery percentage
- **Target**: <10% drain in 30 minutes

---

## Troubleshooting

### App Crashes on Launch

**Symptoms**: App closes immediately after opening

**Causes**:
1. Native library not loaded
2. Model file corrupted
3. Insufficient RAM

**Fix**:
```bash
# Check logcat for errors
adb logcat -c  # Clear logs
adb logcat | findstr "AndroidRuntime\|FATAL"

# Common errors:
# - "UnsatisfiedLinkError": Native library missing → See BUILD_NATIVE.md
# - "OutOfMemoryError": Insufficient RAM → Close other apps
# - "FileNotFoundException": Model not in assets → Rebuild APK
```

---

### Model Loading Fails

**Symptoms**: Status shows "Failed to load model"

**Causes**:
1. Model file not in assets
2. Insufficient storage
3. File permissions issue

**Fix**:
```bash
# Verify model is in APK
unzip -l app-debug.apk | findstr "Llama"

# Should show:
# assets/Llama-3.2-1B-Instruct-Q4_K_M.gguf (770MB)

# Check device storage
adb shell df /data

# Ensure >2GB free
```

---

### Slow Performance

**Symptoms**: Generation takes >10s per query

**Causes**:
1. Device too slow (low-end phone)
2. Thermal throttling
3. Background apps using resources

**Fix**:
- Close all background apps
- Let device cool down
- Use "Performance Mode" if available
- Try reducing max tokens to 50-100

---

### Generation Produces Garbage

**Symptoms**: Output is random characters or gibberish

**Causes**:
1. Model file corrupted
2. Wrong quantization format
3. JNI bug in native code

**Fix**:
```bash
# Verify model hash
md5sum models/llama-3.2-1b-gguf/Llama-3.2-1B-Instruct-Q4_K_M.gguf

# Should match HuggingFace checksum

# Re-download if needed
```

---

## File Size Breakdown

```
APK Components:
├── App code (Kotlin/Java)          ~10 MB
├── Android libraries               ~10 MB
├── Native library (llama-android)  ~15 MB
├── Model (Llama 3.2 1B Q4_K_M)    770 MB
└── Resources                        ~5 MB
────────────────────────────────────────
TOTAL APK SIZE                      ~810 MB

Installed Size:
├── APK (extracted)                 ~810 MB
├── Model (copied to internal)      770 MB
├── Runtime cache                    ~50 MB
────────────────────────────────────────
TOTAL INSTALLED                    ~1,630 MB

Peak Memory Usage:
├── Model in RAM                    ~900 MB
├── Context buffer                  ~200 MB
├── App overhead                    ~100 MB
├── Android system                  ~300 MB
────────────────────────────────────────
TOTAL MEMORY                       ~1,500 MB (need 2GB+ RAM)
```

---

## Performance Targets

| Metric | Target | Desktop (Ref) | Notes |
|--------|--------|---------------|-------|
| **Load Time** | <30s | 1.1s | First launch only |
| **Inference Speed** | 20-30 tok/s | 38.9 tok/s | Mid-range device |
| **Latency** | <5s | 3.9s | Per 150 tokens |
| **Memory** | <2GB | ~1.5GB | Total app memory |
| **Quality** | 3.5+/5 | 3.7/5 | Human eval |

---

## Next Steps After Deployment

### Week 16-17: Full MoE System
1. Train lightweight router (MobileBERT or keyword-based)
2. Train 3 LoRA adapters on Llama 3.2 1B
3. Integrate multi-expert system
4. Test routing accuracy on-device

### Week 18: Optimization
1. Test on multiple devices (low/mid/high-end)
2. Optimize memory usage
3. Profile battery consumption
4. Polish UI and UX

---

## Support & Resources

**Documentation**:
- Build Guide: `android/BUILD_NATIVE.md`
- Quick Start: `android/QUICKSTART.md`
- Full README: `android/README.md`

**Model Info**:
- Source: [HuggingFace (bartowski)](https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF)
- Size: 770MB Q4_K_M
- Quality: 3.7/5 tested (desktop)

**llama.cpp**:
- GitHub: https://github.com/ggml-org/llama.cpp
- Android docs: https://github.com/ggml-org/llama.cpp/blob/master/docs/android.md
- Examples: https://github.com/shubham0204/SmolChat-Android

---

**Last Updated**: December 29, 2024
**Status**: Ready for native library compilation and on-device testing
