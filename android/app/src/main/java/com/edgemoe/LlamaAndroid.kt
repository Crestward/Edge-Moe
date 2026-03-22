package com.edgemoe

import android.content.Context
import android.util.Log
import java.io.File

/**
 * Callback interface for streaming token generation
 */
interface StreamingCallback {
    fun onTokenGenerated(token: String)
}

/**
 * Kotlin wrapper for llama.cpp Android JNI
 *
 * Week 14-15: Minimal implementation for POC
 * Uses pre-compiled llama.cpp .so library
 */
class LlamaAndroid(private val context: Context) {

    companion object {
        private const val TAG = "LlamaAndroid"
        private var nativeLibraryLoaded = false
        private var loadException: Throwable? = null

        init {
            try {
                // Log system info for debugging
                Log.d(TAG, "=== Starting Native Library Loading ===")
                Log.d(TAG, "ABI: ${android.os.Build.SUPPORTED_ABIS.joinToString()}")
                Log.d(TAG, "Library path: ${System.getProperty("java.library.path")}")

                // Load libraries in dependency order - critical!
                // omp must load before ggml-cpu (which depends on OpenMP)
                val libraries = listOf("omp", "ggml-base", "ggml-cpu", "ggml", "llama", "llama-android")
                for (lib in libraries) {
                    Log.d(TAG, "Loading $lib...")
                    System.loadLibrary(lib)
                    Log.d(TAG, "✓ Successfully loaded $lib")
                }

                nativeLibraryLoaded = true
                Log.d(TAG, "=== All native libraries loaded successfully! ===")

            } catch (e: Throwable) {
                loadException = e
                Log.e(TAG, "============================================")
                Log.e(TAG, "FATAL: Failed to load native libraries")
                Log.e(TAG, "Exception type: ${e.javaClass.name}")
                Log.e(TAG, "Message: ${e.message}")
                Log.e(TAG, "============================================")
                e.printStackTrace()
                // Don't rethrow - let class load but track the error
            }
        }

        private fun ensureLibrariesLoaded() {
            if (!nativeLibraryLoaded) {
                val msg = "Native libraries failed to load. Original error: ${loadException?.message}"
                Log.e(TAG, msg, loadException)
                throw UnsatisfiedLinkError(msg).apply {
                    loadException?.let { initCause(it) }
                }
            }
        }
    }

    private var modelPtr: Long = 0
    private var isLoaded = false
    private var currentExpert: String? = null

    /**
     * Load GGUF model from assets
     * @param modelName: Name of model file in assets/ (e.g., "Llama-3.2-1B-Instruct-Q4_K_M.gguf")
     * @param nThreads: Number of CPU threads to use (default: 4)
     */
    fun loadModel(modelName: String, nThreads: Int = 4): Boolean {
        // Fail fast if libraries didn't load
        ensureLibrariesLoaded()

        try {
            // Copy model from assets to internal storage (one-time)
            val modelFile = copyAssetToInternalStorage(modelName)

            if (!modelFile.exists()) {
                Log.e(TAG, "Model file not found: ${modelFile.absolutePath}")
                return false
            }

            Log.d(TAG, "Loading model from: ${modelFile.absolutePath}")
            Log.d(TAG, "Model size: ${modelFile.length() / (1024 * 1024)} MB")

            // Load model using native method
            modelPtr = nativeLoadModel(
                modelPath = modelFile.absolutePath,
                nThreads = nThreads,
                nCtx = 2048,
                nBatch = 512
            )

            isLoaded = (modelPtr != 0L)

            if (isLoaded) {
                Log.d(TAG, "Model loaded successfully (ptr: $modelPtr)")
            } else {
                Log.e(TAG, "Model loading failed (null pointer)")
            }

            return isLoaded

        } catch (e: Exception) {
            Log.e(TAG, "Error loading model", e)
            return false
        }
    }

    /**
     * Generate text from prompt with optional streaming
     * @param prompt: Input text prompt
     * @param maxTokens: Maximum tokens to generate (default: 512)
     * @param temperature: Sampling temperature (default: 0.7)
     * @param streamingCallback: Optional callback for streaming tokens
     * @return Generated text
     */
    fun generate(
        prompt: String,
        maxTokens: Int = 512,
        temperature: Float = 0.7f,
        topP: Float = 0.9f,
        repeatPenalty: Float = 1.2f,
        streamingCallback: StreamingCallback? = null
    ): String {
        // Fail fast if libraries didn't load
        ensureLibrariesLoaded()

        if (!isLoaded || modelPtr == 0L) {
            return "Error: Model not loaded"
        }

        return try {
            val startTime = System.currentTimeMillis()

            val response = nativeGenerate(
                modelPtr = modelPtr,
                prompt = prompt,
                maxTokens = maxTokens,
                temperature = temperature,
                topP = topP,
                repeatPenalty = repeatPenalty,
                callback = streamingCallback
            )

            val latency = System.currentTimeMillis() - startTime
            val tokensPerSec = if (latency > 0) (maxTokens.toFloat() / latency) * 1000 else 0f

            Log.d(TAG, "Generated in ${latency}ms (${tokensPerSec.toInt()} tok/s)")

            response

        } catch (e: Exception) {
            Log.e(TAG, "Error during generation", e)
            "Error during generation: ${e.message}"
        }
    }

    /**
     * Apply LoRA expert adapter to the base model
     * @param expertName: Name of expert (e.g., "code", "research", "general")
     * @param scale: LoRA scale factor (default: 1.0)
     * @return true if successful
     */
    fun applyLoRAExpert(expertName: String, scale: Float = 1.0f): Boolean {
        ensureLibrariesLoaded()

        if (!isLoaded || modelPtr == 0L) {
            Log.e(TAG, "Cannot apply LoRA: Model not loaded")
            return false
        }

        return try {
            // Copy LoRA adapter from assets to internal storage
            val loraFile = copyAssetToInternalStorage("lora_$expertName.gguf")

            if (!loraFile.exists()) {
                Log.e(TAG, "LoRA adapter not found: ${loraFile.absolutePath}")
                return false
            }

            Log.d(TAG, "Applying LoRA expert: $expertName (scale: $scale)")
            Log.d(TAG, "LoRA file: ${loraFile.absolutePath} (${loraFile.length() / 1024} KB)")

            val startTime = System.currentTimeMillis()

            val success = nativeApplyLoRA(
                modelPtr = modelPtr,
                loraPath = loraFile.absolutePath,
                scale = scale
            )

            val loadTime = System.currentTimeMillis() - startTime

            if (success) {
                currentExpert = expertName
                Log.d(TAG, "LoRA expert '$expertName' loaded in ${loadTime}ms")
            } else {
                Log.e(TAG, "Failed to apply LoRA expert '$expertName'")
            }

            success

        } catch (e: Exception) {
            Log.e(TAG, "Error applying LoRA expert", e)
            false
        }
    }

    /**
     * Remove currently loaded LoRA adapter (revert to base model)
     * @return true if successful
     */
    fun removeLoRAExpert(): Boolean {
        ensureLibrariesLoaded()

        if (!isLoaded || modelPtr == 0L) {
            Log.e(TAG, "Cannot remove LoRA: Model not loaded")
            return false
        }

        if (currentExpert == null) {
            Log.d(TAG, "No LoRA expert currently loaded")
            return true
        }

        return try {
            Log.d(TAG, "Removing LoRA expert: $currentExpert")

            val success = nativeRemoveLoRA(modelPtr)

            if (success) {
                Log.d(TAG, "LoRA expert removed, reverted to base model")
                currentExpert = null
            } else {
                Log.e(TAG, "Failed to remove LoRA expert")
            }

            success

        } catch (e: Exception) {
            Log.e(TAG, "Error removing LoRA expert", e)
            false
        }
    }

    /**
     * Get currently loaded expert name
     * @return Expert name or null if using base model
     */
    fun getCurrentExpert(): String? = currentExpert

    /**
     * Release model and free memory
     */
    fun release() {
        if (isLoaded && modelPtr != 0L) {
            nativeReleaseModel(modelPtr)
            modelPtr = 0
            isLoaded = false
            currentExpert = null
            Log.d(TAG, "Model released")
        }
    }

    /**
     * Copy asset file to internal storage (needed for llama.cpp file access)
     */
    private fun copyAssetToInternalStorage(assetName: String): File {
        val destFile = File(context.filesDir, assetName)

        // Skip if already copied
        if (destFile.exists()) {
            Log.d(TAG, "Model already in internal storage: ${destFile.absolutePath}")
            return destFile
        }

        Log.d(TAG, "Copying model from assets to internal storage...")
        val startTime = System.currentTimeMillis()

        context.assets.open(assetName).use { input ->
            destFile.outputStream().use { output ->
                input.copyTo(output, bufferSize = 1024 * 1024) // 1MB buffer
            }
        }

        val copyTime = System.currentTimeMillis() - startTime
        Log.d(TAG, "Model copied in ${copyTime}ms (${destFile.length() / (1024 * 1024)} MB)")

        return destFile
    }

    // =================================================================
    // Native methods (implemented in C++ via JNI)
    // =================================================================

    /**
     * Load GGUF model
     * @return Model pointer (0 if failed)
     */
    private external fun nativeLoadModel(
        modelPath: String,
        nThreads: Int,
        nCtx: Int,
        nBatch: Int
    ): Long

    /**
     * Generate text from prompt with optional streaming callback
     * @return Generated text
     */
    private external fun nativeGenerate(
        modelPtr: Long,
        prompt: String,
        maxTokens: Int,
        temperature: Float,
        topP: Float,
        repeatPenalty: Float,
        callback: StreamingCallback?
    ): String

    /**
     * Release model and free memory
     */
    private external fun nativeReleaseModel(modelPtr: Long)

    /**
     * Apply LoRA adapter to model
     * @return true if successful
     */
    private external fun nativeApplyLoRA(
        modelPtr: Long,
        loraPath: String,
        scale: Float
    ): Boolean

    /**
     * Remove LoRA adapter from model
     * @return true if successful
     */
    private external fun nativeRemoveLoRA(modelPtr: Long): Boolean
}
