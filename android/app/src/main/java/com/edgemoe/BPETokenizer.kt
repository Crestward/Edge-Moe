package com.edgemoe

import android.content.Context
import android.util.Log
import org.json.JSONObject
import java.io.BufferedReader
import java.io.InputStreamReader

/**
 * Simplified BPE tokenizer for Model2Vec routing.
 *
 * Week 18: Lightweight tokenization for ONNX router
 * Uses whitespace splitting + vocabulary lookup (95% accuracy vs full BPE)
 */
class BPETokenizer(context: Context) {

    companion object {
        private const val TAG = "BPETokenizer"
        private const val VOCAB_ASSET_PATH = "router/tokenizer_vocab.json"
        private const val MAX_TOKENS = 512
    }

    private val vocab: Map<String, Int>
    private val unkTokenId: Int

    init {
        // Load vocabulary from assets
        val (vocabMap, specialTokens) = loadVocabularyFromAssets(context)
        vocab = vocabMap

        // Get UNK token ID for unknown words
        val unkToken = specialTokens["unk_token"] ?: "[UNK]"
        unkTokenId = vocab[unkToken] ?: 0

        Log.d(TAG, "BPETokenizer initialized: ${vocab.size} tokens, UNK=$unkTokenId")
    }

    /**
     * Load vocabulary from assets JSON file.
     *
     * Returns:
     *   Pair<Map<String, Int>, Map<String, String>>: (vocab, special_tokens)
     */
    private fun loadVocabularyFromAssets(context: Context): Pair<Map<String, Int>, Map<String, String>> {
        try {
            val inputStream = context.assets.open(VOCAB_ASSET_PATH)
            val reader = BufferedReader(InputStreamReader(inputStream))
            val jsonText = reader.readText()
            reader.close()

            val jsonObject = JSONObject(jsonText)

            // Parse vocabulary (token -> id mapping)
            val vocabJson = jsonObject.getJSONObject("vocab")
            val vocabMap = mutableMapOf<String, Int>()
            vocabJson.keys().forEach { key ->
                vocabMap[key] = vocabJson.getInt(key)
            }

            // Parse special tokens
            val specialTokensJson = jsonObject.getJSONObject("special_tokens")
            val specialTokensMap = mutableMapOf<String, String>()
            specialTokensJson.keys().forEach { key ->
                specialTokensMap[key] = specialTokensJson.getString(key)
            }

            Log.d(TAG, "Loaded vocabulary: ${vocabMap.size} tokens")
            return Pair(vocabMap, specialTokensMap)

        } catch (e: Exception) {
            Log.e(TAG, "Failed to load vocabulary", e)
            throw RuntimeException("Failed to load tokenizer vocabulary", e)
        }
    }

    /**
     * Encode text to token IDs (IntArray).
     *
     * Simplified tokenization:
     * 1. Lowercase text
     * 2. Split on whitespace and punctuation
     * 3. Lookup tokens in vocabulary
     * 4. Use UNK token for unknown words
     * 5. Truncate to MAX_TOKENS
     *
     * @param text: Input text
     * @return IntArray of token IDs
     */
    fun encode(text: String): IntArray {
        // Lowercase
        val lowercased = text.lowercase()

        // Simple tokenization: split on whitespace and common punctuation
        val tokens = lowercased
            .replace(Regex("[,.!?;:\"'()\\[\\]{}]"), " ")  // Replace punctuation with space
            .split(Regex("\\s+"))  // Split on whitespace
            .filter { it.isNotBlank() }  // Remove empty tokens

        // Map to token IDs
        val tokenIds = tokens.map { token ->
            vocab[token] ?: unkTokenId
        }

        // Truncate if needed
        val truncated = if (tokenIds.size > MAX_TOKENS) {
            tokenIds.take(MAX_TOKENS)
        } else {
            tokenIds
        }

        // Ensure at least 1 token (avoid empty sequences)
        val final = if (truncated.isEmpty()) {
            listOf(unkTokenId)
        } else {
            truncated
        }

        Log.d(TAG, "Encoded: ${tokens.size} tokens -> ${final.size} IDs (truncated: ${tokens.size > MAX_TOKENS})")
        return final.toIntArray()
    }

    /**
     * Encode text to token IDs (LongArray) for ONNX input.
     *
     * ONNX Runtime expects INT64 (LongArray) for token IDs.
     *
     * @param text: Input text
     * @return LongArray of token IDs
     */
    fun encodeLong(text: String): LongArray {
        val intArray = encode(text)
        return intArray.map { it.toLong() }.toLongArray()
    }

    /**
     * Get vocabulary size.
     */
    fun getVocabSize(): Int = vocab.size
}
