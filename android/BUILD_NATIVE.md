# Building llama.cpp Native Library for Android

**Target**: Compile `libllama-android.so` for EdgeMoE app
**Platform**: ARM64-v8a (64-bit Android devices)
**Minimum SDK**: API 26 (Android 8.0)

---

## Prerequisites

✅ Android Studio installed (done)
✅ Android NDK installed via SDK Manager (done)
✅ CMake installed via SDK Manager (check: SDK Manager → SDK Tools → CMake)
✅ Git installed

---

## Step 1: Clone llama.cpp Repository

```bash
# From project root
cd C:\Users\oladi\Documents\code\edge_v2

# Clone llama.cpp
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
```

---

## Step 2: Create JNI Wrapper for Android

The `LlamaAndroid.kt` class expects these JNI methods:
- `nativeLoadModel()`
- `nativeGenerate()`
- `nativeReleaseModel()`

### Create C++ JNI Wrapper

Create `llama.cpp/examples/android-jni/llama-android.cpp`:

```cpp
#include <jni.h>
#include <string>
#include <android/log.h>
#include "llama.h"
#include "common.h"

#define TAG "LlamaAndroid"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__)

struct llama_context_wrapper {
    llama_model * model;
    llama_context * ctx;
};

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_edgemoe_LlamaAndroid_nativeLoadModel(
    JNIEnv* env,
    jobject /* this */,
    jstring modelPath,
    jint nThreads,
    jint nCtx,
    jint nBatch
) {
    const char* model_path = env->GetStringUTFChars(modelPath, nullptr);

    LOGI("Loading model from: %s", model_path);
    LOGI("Threads: %d, Context: %d, Batch: %d", nThreads, nCtx, nBatch);

    // Initialize llama.cpp backend
    llama_backend_init();

    // Set model parameters
    llama_model_params model_params = llama_model_default_params();

    // Load model
    llama_model* model = llama_load_model_from_file(model_path, model_params);
    env->ReleaseStringUTFChars(modelPath, model_path);

    if (!model) {
        LOGE("Failed to load model");
        return 0;
    }

    // Create context
    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = nCtx;
    ctx_params.n_batch = nBatch;
    ctx_params.n_threads = nThreads;
    ctx_params.n_threads_batch = nThreads;

    llama_context* ctx = llama_new_context_with_model(model, ctx_params);

    if (!ctx) {
        LOGE("Failed to create context");
        llama_free_model(model);
        return 0;
    }

    // Wrap in struct
    auto* wrapper = new llama_context_wrapper{model, ctx};

    LOGI("Model loaded successfully (ptr: %p)", wrapper);
    return reinterpret_cast<jlong>(wrapper);
}

JNIEXPORT jstring JNICALL
Java_com_edgemoe_LlamaAndroid_nativeGenerate(
    JNIEnv* env,
    jobject /* this */,
    jlong modelPtr,
    jstring prompt,
    jint maxTokens,
    jfloat temperature,
    jfloat topP,
    jfloat repeatPenalty
) {
    auto* wrapper = reinterpret_cast<llama_context_wrapper*>(modelPtr);
    if (!wrapper || !wrapper->ctx) {
        return env->NewStringUTF("Error: Invalid model pointer");
    }

    const char* prompt_text = env->GetStringUTFChars(prompt, nullptr);
    LOGI("Generating from prompt: %.50s...", prompt_text);

    // Tokenize prompt
    std::vector<llama_token> tokens_list = ::llama_tokenize(
        wrapper->ctx, prompt_text, true
    );
    env->ReleaseStringUTFChars(prompt, prompt_text);

    const int n_ctx = llama_n_ctx(wrapper->ctx);
    const int n_prompt = tokens_list.size();

    if (n_prompt > n_ctx) {
        LOGE("Prompt too long (%d tokens, max %d)", n_prompt, n_ctx);
        return env->NewStringUTF("Error: Prompt too long");
    }

    // Generate tokens
    std::string result;
    int n_generated = 0;

    // Evaluate prompt
    if (llama_decode(wrapper->ctx, llama_batch_get_one(tokens_list.data(), n_prompt, 0, 0))) {
        LOGE("Failed to evaluate prompt");
        return env->NewStringUTF("Error: Failed to evaluate prompt");
    }

    // Generate loop
    while (n_generated < maxTokens) {
        // Sample next token
        llama_token new_token = llama_sample_token_greedy(wrapper->ctx, nullptr);

        // Check for EOS
        if (new_token == llama_token_eos(wrapper->model)) {
            break;
        }

        // Decode token to text
        char buf[128];
        int n = llama_token_to_piece(wrapper->model, new_token, buf, sizeof(buf));
        if (n > 0) {
            result.append(buf, n);
        }

        // Feed token back
        if (llama_decode(wrapper->ctx, llama_batch_get_one(&new_token, 1, n_prompt + n_generated, 0))) {
            LOGE("Failed to decode token");
            break;
        }

        n_generated++;
    }

    LOGI("Generated %d tokens", n_generated);
    return env->NewStringUTF(result.c_str());
}

JNIEXPORT void JNICALL
Java_com_edgemoe_LlamaAndroid_nativeReleaseModel(
    JNIEnv* env,
    jobject /* this */,
    jlong modelPtr
) {
    auto* wrapper = reinterpret_cast<llama_context_wrapper*>(modelPtr);
    if (wrapper) {
        LOGI("Releasing model (ptr: %p)", wrapper);
        if (wrapper->ctx) {
            llama_free(wrapper->ctx);
        }
        if (wrapper->model) {
            llama_free_model(wrapper->model);
        }
        delete wrapper;
    }
    llama_backend_free();
}

} // extern "C"
```

---

## Step 3: Create CMakeLists.txt

Create `llama.cpp/examples/android-jni/CMakeLists.txt`:

```cmake
cmake_minimum_required(VERSION 3.18)
project(llama-android)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Include llama.cpp
include_directories(${CMAKE_SOURCE_DIR}/../..)
include_directories(${CMAKE_SOURCE_DIR}/../../common)

# Add llama.cpp library
add_subdirectory(${CMAKE_SOURCE_DIR}/../.. llama_build)

# Create shared library
add_library(llama-android SHARED
    llama-android.cpp
)

# Link libraries
target_link_libraries(llama-android
    llama
    common
    log
    android
)
```

---

## Step 4: Build with Android NDK

### Option A: Command Line Build (Recommended)

```bash
# Set NDK path
$env:ANDROID_NDK = "C:\Users\oladi\AppData\Local\Android\Sdk\ndk\26.1.10909125"

# Navigate to JNI directory
cd llama.cpp/examples/android-jni

# Create build directory
mkdir build-android
cd build-android

# Configure CMake for Android
cmake .. `
  -DCMAKE_TOOLCHAIN_FILE=$env:ANDROID_NDK/build/cmake/android.toolchain.cmake `
  -DANDROID_ABI=arm64-v8a `
  -DANDROID_PLATFORM=android-26 `
  -DCMAKE_BUILD_TYPE=Release

# Build
cmake --build . --config Release

# Copy library to Android project
cp libllama-android.so ../../../../android/app/src/main/jniLibs/arm64-v8a/
```

### Option B: Gradle Integration (Alternative)

Add to `android/app/build.gradle.kts`:

```kotlin
android {
    // ...
    externalNativeBuild {
        cmake {
            path = file("../../llama.cpp/examples/android-jni/CMakeLists.txt")
            version = "3.22.1"
        }
    }

    defaultConfig {
        // ...
        externalNativeBuild {
            cmake {
                cppFlags += "-std=c++11"
                arguments += listOf(
                    "-DANDROID_ARM_NEON=ON",
                    "-DANDROID_STL=c++_shared"
                )
            }
        }
    }
}
```

---

## Step 5: Verify Build

```bash
# Check library was created
ls android/app/src/main/jniLibs/arm64-v8a/

# Should see:
# libllama-android.so (~10-20MB)

# Verify symbols
$env:ANDROID_NDK/toolchains/llvm/prebuilt/windows-x86_64/bin/llvm-nm.exe `
  android/app/src/main/jniLibs/arm64-v8a/libllama-android.so | `
  findstr "Java_com_edgemoe"

# Should show:
# Java_com_edgemoe_LlamaAndroid_nativeLoadModel
# Java_com_edgemoe_LlamaAndroid_nativeGenerate
# Java_com_edgemoe_LlamaAndroid_nativeReleaseModel
```

---

## Step 6: Build Android APK

```bash
cd android

# Build debug APK
.\gradlew assembleDebug

# APK location:
# android\app\build\outputs\apk\debug\app-debug.apk

# Size should be ~790MB (770MB model + 20MB app)
```

---

## Troubleshooting

### Error: "NDK not found"
```bash
# Install via Android Studio:
# Tools → SDK Manager → SDK Tools → NDK (Side by side)

# Or download manually:
# https://developer.android.com/ndk/downloads
```

### Error: "CMake not found"
```bash
# Install via Android Studio:
# Tools → SDK Manager → SDK Tools → CMake
```

### Error: "Undefined reference to llama_*"
- Make sure llama.cpp is fully cloned (not just shallow clone)
- Check CMakeLists.txt includes correct paths
- Verify llama library builds successfully

### Error: Library loads but methods not found
- Check JNI method signatures match exactly
- Verify package name is `com.edgemoe`
- Run `llvm-nm` to check symbols are exported

---

## Alternative: Use Pre-built Library

If building from source is too complex, you can use a pre-built library:

1. **Download from llama.cpp releases**:
   - https://github.com/ggml-org/llama.cpp/releases
   - Look for Android ARM64 builds

2. **Or use SmolChat-Android library**:
   - https://github.com/shubham0204/SmolChat-Android
   - Extract `libsmollm.so` and adapt JNI calls

3. **Or wait for official Android AAR**:
   - llama.cpp team is working on official Android package
   - Check releases for `llama-android.aar`

---

## References

- [llama.cpp Android docs](https://github.com/ggml-org/llama.cpp/blob/master/docs/android.md)
- [SmolChat-Android example](https://github.com/shubham0204/SmolChat-Android)
- [Android NDK docs](https://developer.android.com/ndk/guides)
- [JNI tips](https://developer.android.com/training/articles/perf-jni)

---

**Status**: Native library compilation pending
**Next**: Build `libllama-android.so` following steps above
**Estimated time**: 30-60 minutes

