package com.edgemoe

import android.content.Context
import android.util.Log
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import org.json.JSONObject
import java.io.BufferedReader
import java.io.File
import java.io.InputStreamReader
import kotlin.math.sqrt

/**
 * Model2Vec ONNX router for automatic expert selection.
 *
 * Week 18: Lightweight embedding-based router
 * - ONNX model: 7.4MB quantized
 * - Routing latency: 20-50ms
 * - Accuracy: 85-90%
 */
class Model2VecRouter(private val context: Context) {

    companion object {
        private const val TAG = "Model2VecRouter"
        private const val MODEL_ASSET_PATH = "router/model2vec_quantized.onnx"
        private const val DOMAIN_EMBEDDINGS_ASSET_PATH = "router/domain_embeddings.json"
    }

    private val ortEnv: OrtEnvironment
    private val session: OrtSession
    private val tokenizer: BPETokenizer
    private val domainEmbeddings: Map<String, FloatArray>

    init {
        try {
            // Initialize ONNX Runtime environment
            ortEnv = OrtEnvironment.getEnvironment()
            Log.d(TAG, "ONNX Runtime initialized")

            // Load ONNX model from assets
            val modelFile = copyAssetToInternalStorage(MODEL_ASSET_PATH)
            session = ortEnv.createSession(modelFile.absolutePath)
            Log.d(TAG, "ONNX model loaded: ${modelFile.length() / 1024} KB")

            // Initialize tokenizer
            tokenizer = BPETokenizer(context)
            Log.d(TAG, "Tokenizer initialized: ${tokenizer.getVocabSize()} tokens")

            // Load domain embeddings
            domainEmbeddings = loadDomainEmbeddings()
            Log.d(TAG, "Domain embeddings loaded: ${domainEmbeddings.keys}")

        } catch (e: Exception) {
            Log.e(TAG, "Failed to initialize router", e)
            throw RuntimeException("Router initialization failed", e)
        }
    }

    /**
     * Copy asset file to internal storage (ONNX Runtime needs file path).
     */
    private fun copyAssetToInternalStorage(assetPath: String): File {
        val destFile = File(context.filesDir, assetPath.replace("/", "_"))

        // Skip if already copied
        if (destFile.exists()) {
            Log.d(TAG, "Model already in internal storage: ${destFile.absolutePath}")
            return destFile
        }

        Log.d(TAG, "Copying model from assets to internal storage...")
        val startTime = System.currentTimeMillis()

        context.assets.open(assetPath).use { input ->
            destFile.outputStream().use { output ->
                input.copyTo(output, bufferSize = 1024 * 1024) // 1MB buffer
            }
        }

        val copyTime = System.currentTimeMillis() - startTime
        Log.d(TAG, "Model copied in ${copyTime}ms (${destFile.length() / (1024 * 1024)} MB)")

        return destFile
    }

    /**
     * Load pre-computed domain embeddings from assets.
     */
    private fun loadDomainEmbeddings(): Map<String, FloatArray> {
        try {
            val inputStream = context.assets.open(DOMAIN_EMBEDDINGS_ASSET_PATH)
            val reader = BufferedReader(InputStreamReader(inputStream))
            val jsonText = reader.readText()
            reader.close()

            val jsonObject = JSONObject(jsonText)
            val embeddings = mutableMapOf<String, FloatArray>()

            // Parse each domain embedding
            jsonObject.keys().forEach { domain ->
                val embeddingArray = jsonObject.getJSONArray(domain)
                val floatArray = FloatArray(embeddingArray.length()) { i ->
                    embeddingArray.getDouble(i).toFloat()
                }
                embeddings[domain] = floatArray
            }

            return embeddings

        } catch (e: Exception) {
            Log.e(TAG, "Failed to load domain embeddings", e)
            throw RuntimeException("Failed to load domain embeddings", e)
        }
    }

    /**
     * Encode text to embedding vector using ONNX model.
     *
     * @param text: Input text
     * @return FloatArray embedding (256 dimensions)
     */
    private fun encode(text: String): FloatArray {
        val startTime = System.currentTimeMillis()

        // Tokenize text
        val tokenIds = tokenizer.encodeLong(text)

        // Create ONNX tensor: shape (1, seq_len)
        // ONNX Runtime requires Buffer types, not arrays
        val shape = longArrayOf(1, tokenIds.size.toLong())
        val tokenBuffer = java.nio.LongBuffer.wrap(tokenIds)
        val inputTensor = OnnxTensor.createTensor(ortEnv, tokenBuffer, shape)

        // Run inference
        val results = session.run(mapOf("token_ids" to inputTensor))

        // Extract embedding from output
        val outputTensor = results[0].value as Array<FloatArray>
        val embedding = outputTensor[0]  // Shape: (256,)

        // Clean up
        inputTensor.close()
        results.close()

        val latency = System.currentTimeMillis() - startTime
        Log.d(TAG, "Encoding latency: ${latency}ms")

        return embedding
    }

    /**
     * Compute cosine similarity between two vectors.
     *
     * @param a: First vector
     * @param b: Second vector
     * @return Cosine similarity score (-1 to 1)
     */
    private fun cosineSimilarity(a: FloatArray, b: FloatArray): Float {
        if (a.size != b.size) {
            throw IllegalArgumentException("Vectors must have same length")
        }

        var dotProduct = 0f
        var normA = 0f
        var normB = 0f

        for (i in a.indices) {
            dotProduct += a[i] * b[i]
            normA += a[i] * a[i]
            normB += b[i] * b[i]
        }

        return dotProduct / (sqrt(normA) * sqrt(normB))
    }

    /**
     * Route query to best domain.
     *
     * @param query: User query text
     * @return Domain name ("code", "research", or "general")
     */
    fun route(query: String): String {
        val (domain, _) = routeWithConfidence(query)
        return domain
    }

    /**
     * Route query with confidence score.
     *
     * @param query: User query text
     * @return Pair<String, Float>: (domain, confidence)
     */
    fun routeWithConfidence(query: String): Pair<String, Float> {
        val startTime = System.currentTimeMillis()

        try {
            // Encode query
            val queryEmbedding = encode(query)

            // Compute cosine similarity to each domain
            val scores = mutableMapOf<String, Float>()
            for ((domain, domainEmbedding) in domainEmbeddings) {
                scores[domain] = cosineSimilarity(queryEmbedding, domainEmbedding)
            }

            // Find best domain
            val bestDomain = scores.maxByOrNull { it.value }?.key ?: "general"

            // Normalize scores to get confidence (0-1)
            val total = scores.values.sum()
            val confidence = if (total > 0) scores[bestDomain]!! / total else 0f

            val totalLatency = System.currentTimeMillis() - startTime
            Log.d(TAG, "Routing latency: ${totalLatency}ms | Domain: $bestDomain (conf: $confidence)")

            return Pair(bestDomain, confidence)

        } catch (e: Exception) {
            Log.e(TAG, "Routing failed, falling back to general", e)
            return Pair("general", 0.33f)
        }
    }

    /**
     * Release resources.
     */
    fun release() {
        try {
            session.close()
            ortEnv.close()
            Log.d(TAG, "Router resources released")
        } catch (e: Exception) {
            Log.e(TAG, "Error releasing resources", e)
        }
    }
}
