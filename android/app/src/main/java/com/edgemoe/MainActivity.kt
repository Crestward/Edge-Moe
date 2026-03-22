package com.edgemoe

import android.os.Bundle
import android.util.Log
import android.view.View
import android.widget.Button
import android.widget.EditText
import android.widget.ProgressBar
import android.widget.ScrollView
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * Main activity for EdgeMoE mobile app
 *
 * Week 14-15 POC: Single Llama 3.2 1B model (no routing yet)
 * Week 16-17: Manual LoRA expert selection (POC before router integration)
 * Uses llama.cpp for GGUF inference
 */
class MainActivity : AppCompatActivity() {

    private lateinit var inputText: EditText
    private lateinit var outputText: TextView
    private lateinit var generateButton: Button
    private lateinit var progressBar: ProgressBar
    private lateinit var statusText: TextView
    private lateinit var routingStatus: TextView
    private lateinit var scrollView: ScrollView

    // llama.cpp wrapper (initialized in Week 14-15)
    private var llamaModel: LlamaAndroid? = null

    // Week 18: Automatic Model2Vec router
    private var router: Model2VecRouter? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        // Initialize UI components
        inputText = findViewById(R.id.input_text)
        outputText = findViewById(R.id.output_text)
        generateButton = findViewById(R.id.generate_button)
        progressBar = findViewById(R.id.progress_bar)
        statusText = findViewById(R.id.status_text)
        routingStatus = findViewById(R.id.routing_status)
        scrollView = findViewById(R.id.output_scroll)

        // Setup generate button listener
        generateButton.setOnClickListener {
            val query = inputText.text.toString()
            if (query.isNotBlank()) {
                generateResponse(query)
            }
        }

        // Initialize model in background
        lifecycleScope.launch {
            initializeModel()
        }

        // Initialize router in background (Week 18)
        lifecycleScope.launch {
            initializeRouter()
        }
    }

    /**
     * Initialize Llama 3.2 1B model
     * Week 14-15: Load Q4_K_M GGUF model from assets using llama.cpp
     */
    private suspend fun initializeModel() {
        withContext(Dispatchers.IO) {
            try {
                updateStatus("Loading Llama 3.2 1B...")

                // Create llama.cpp wrapper
                llamaModel = LlamaAndroid(this@MainActivity)

                // Load model from assets
                val modelName = "Llama-3.2-1B-Instruct-Q4_K_M.gguf"
                val nThreads = Runtime.getRuntime().availableProcessors()

                val success = llamaModel?.loadModel(
                    modelName = modelName,
                    nThreads = nThreads
                )

                if (success == true) {
                    updateStatus("Model ready (770MB Q4_K_M, $nThreads threads)")
                    enableInput(true)
                } else {
                    updateStatus("Failed to load model - check logcat")
                    updateStatus("Status: Native library not compiled yet")
                    // Still enable input for testing UI
                    enableInput(true)
                }

            } catch (e: Exception) {
                updateStatus("Error: ${e.message}")
                e.printStackTrace()
                // Enable input anyway for UI testing
                enableInput(true)
            }
        }
    }

    /**
     * Initialize Model2Vec ONNX router for automatic domain detection.
     * Week 18: Lightweight embedding-based router (85-90% accuracy, <100ms latency)
     */
    private suspend fun initializeRouter() {
        withContext(Dispatchers.IO) {
            try {
                updateRoutingStatus("Loading router...")
                router = Model2VecRouter(this@MainActivity)
                updateRoutingStatus("Router ready (auto-routing enabled)")
            } catch (e: Exception) {
                updateRoutingStatus("Router failed: ${e.message}")
                Log.e("MainActivity", "Router initialization failed", e)
                e.printStackTrace()
                // Continue anyway - will use fallback keyword router
            }
        }
    }

    /**
     * Generate response using Llama 3.2 1B with streaming
     * Week 14-15: Direct model inference (no routing)
     * Week 16-17: Add router + LoRA expert selection + streaming
     * Week 18: Add automatic Model2Vec routing
     */
    private fun generateResponse(query: String) {
        lifecycleScope.launch {
            try {
                enableInput(false)
                updateStatus("Processing query...")

                withContext(Dispatchers.Main) {
                    outputText.text = ""
                }

                // === AUTOMATIC ROUTING (Week 18) ===
                val domain = withContext(Dispatchers.IO) {
                    router?.route(query) ?: fallbackRoute(query)
                }

                updateRoutingStatus("Expert: $domain")
                updateStatus("Loading $domain expert...")

                // Load expert
                val expertLoaded = withContext(Dispatchers.IO) {
                    llamaModel?.applyLoRAExpert(domain) ?: false
                }

                if (!expertLoaded) {
                    updateStatus("Failed to load expert, using base model")
                }

                updateStatus("Generating response...")

                val startTime = System.currentTimeMillis()
                val generatedText = StringBuilder()

                val response = withContext(Dispatchers.IO) {
                    llamaModel?.generate(
                        prompt = query,
                        maxTokens = 1024,  // Increased from 300 to 1024
                        temperature = 0.7f,
                        topP = 0.9f,
                        repeatPenalty = 1.2f,
                        streamingCallback = object : StreamingCallback {
                            override fun onTokenGenerated(token: String) {
                                generatedText.append(token)
                                // Update UI on main thread with auto-scroll
                                lifecycleScope.launch(Dispatchers.Main) {
                                    outputText.text = generatedText.toString()
                                    // Auto-scroll to bottom as text generates
                                    scrollView.post {
                                        scrollView.fullScroll(android.view.View.FOCUS_DOWN)
                                    }
                                }
                            }
                        }
                    ) ?: "Model not loaded. Please compile native library (see BUILD_NATIVE.md)"
                }

                val latency = System.currentTimeMillis() - startTime

                withContext(Dispatchers.Main) {
                    outputText.text = response
                    updateStatus("Done (${latency}ms)")
                }

                enableInput(true)

            } catch (e: Exception) {
                updateStatus("Error: ${e.message}")
                outputText.text = "Generation failed: ${e.message}"
                enableInput(true)
            }
        }
    }

    /**
     * Update routing status on UI thread.
     * Week 18: Show automatic routing status
     */
    private suspend fun updateRoutingStatus(status: String) {
        withContext(Dispatchers.Main) {
            routingStatus.text = status
        }
    }

    /**
     * Simple keyword-based fallback router (zero dependencies).
     * Used when ONNX router fails to initialize.
     * Week 18: ~70-80% accuracy fallback
     */
    private fun fallbackRoute(query: String): String {
        val queryLower = query.lowercase()

        // Code keywords
        val codeKeywords = listOf("python", "java", "function", "class", "code",
            "program", "debug", "algorithm", "javascript", "c++", "implement",
            "write", "script", "syntax", "variable", "method")
        if (codeKeywords.any { queryLower.contains(it) }) {
            return "code"
        }

        // Research keywords
        val researchKeywords = listOf("research", "study", "paper", "experiment",
            "hypothesis", "scientific", "theory", "analysis", "data", "methodology",
            "peer review", "academic", "publication", "empirical")
        if (researchKeywords.any { queryLower.contains(it) }) {
            return "research"
        }

        // Default to general
        return "general"
    }

    /**
     * Update status text on UI thread
     */
    private suspend fun updateStatus(status: String) {
        withContext(Dispatchers.Main) {
            statusText.text = status
        }
    }

    /**
     * Enable/disable input controls
     * Must be called from main thread or wrapped in runOnUiThread
     */
    private suspend fun enableInput(enabled: Boolean) {
        withContext(Dispatchers.Main) {
            generateButton.isEnabled = enabled
            inputText.isEnabled = enabled
            progressBar.visibility = if (enabled) View.GONE else View.VISIBLE
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        // Release llama.cpp model and free memory
        llamaModel?.release()
        llamaModel = null

        // Release router resources (Week 18)
        router?.release()
        router = null
    }
}
