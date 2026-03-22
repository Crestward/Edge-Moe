#!/usr/bin/env python3
"""
EdgeMoE Web Demo
================

Interactive Gradio web interface for the EdgeMoE Mixture-of-Experts system.

Features:
- Text input with example queries
- Domain auto-routing with confidence visualization
- Cache hit rate tracking
- Expert activation patterns
- Real-time performance metrics

Usage:
    python demo.py

Then open browser to http://localhost:7860
"""

import gradio as gr
import torch
import sys
import os
from typing import Dict, Tuple
import plotly.graph_objects as go
import pandas as pd

# Add src to path
sys.path.insert(0, os.path.dirname(__file__))

from src.inference.edgemoe_pipeline import EdgeMoEPipeline


# Example queries for each domain
EXAMPLE_QUERIES = {
    "code": [
        "Write a Python function to reverse a string",
        "Implement a binary search algorithm in JavaScript",
        "Create a REST API endpoint using Flask",
        "How do I sort a list in Python?",
        "Write a function to calculate fibonacci numbers"
    ],
    "general": [
        "Who was Albert Einstein?",
        "What is the capital of France?",
        "Explain the history of the internet",
        "Who invented the telephone?",
        "What are the largest countries by area?"
    ],
    "research": [
        "Explain the attention mechanism in transformers",
        "Describe the process of photosynthesis in plants",
        "What is quantum entanglement?",
        "How does CRISPR gene editing work?",
        "Explain the theory of relativity"
    ]
}


class EdgeMoEDemo:
    """Web demo wrapper for EdgeMoE pipeline"""

    def __init__(self):
        print("=" * 70)
        print("INITIALIZING EDGEMOE WEB DEMO")
        print("=" * 70)

        # Initialize pipeline
        self.pipeline = EdgeMoEPipeline(
            router_path="./checkpoints/router_balanced",
            expert_dir="./checkpoints",
            base_model_name="LiquidAI/LFM2-1.2B",
            cache_capacity=2,
            device="cuda" if torch.cuda.is_available() else "cpu"
        )

        # Session statistics
        self.session_queries = []

        print("\n" + "=" * 70)
        print("DEMO READY - Starting Gradio interface...")
        print("=" * 70)

    def generate_response(
        self,
        query: str,
        force_domain: str = "Auto"
    ) -> Tuple[str, str, str, str, str]:
        """
        Generate response and return all UI components

        Returns:
            (response_text, domain_info, confidence_chart, timing_info, cache_info)
        """
        if not query.strip():
            return "Please enter a query.", "", "", "", ""

        # Generate with stats
        result = self.pipeline.generate(
            query,
            max_length=150,
            temperature=0.7,
            return_stats=True
        )

        # Track query
        self.session_queries.append({
            'query': query,
            'domain': result['domain'],
            'expert_id': result['expert_id'],
            'confidence': result['confidence']
        })

        # Format response text
        response_text = result['text']

        # Domain info with emoji
        domain_emoji = {'code': '💻', 'general': '📚', 'research': '🔬'}
        emoji = domain_emoji.get(result['domain'], '🤖')
        domain_info = f"### {emoji} Domain: **{result['domain'].upper()}** (Expert {result['expert_id']})"

        # Confidence scores visualization
        confidence_chart = self._create_confidence_chart(result['confidence'])

        # Timing info
        timing_info = f"""
### ⚡ Performance Metrics
- **Total Time**: {result['timing']['total']}
- **Routing**: {result['timing']['routing']}
- **Cache**: {result['timing']['cache']} {'✅ HIT' if result['cache_hit'] else '❌ MISS'}
- **Generation**: {result['timing']['generation']}
"""

        # Cache statistics
        stats = self.pipeline.get_statistics()
        cache_info = f"""
### 📊 Session Statistics
- **Total Queries**: {stats['total_queries']}
- **Cache Hit Rate**: {stats['cache_hit_rate']:.1%}
- **Average Latency**: {stats['avg_latency_ms']:.0f}ms
- **Domain Distribution**: {self._format_domain_dist(stats['domain_distribution'])}
"""

        return response_text, domain_info, confidence_chart, timing_info, cache_info

    def _create_confidence_chart(self, confidence: Dict[str, str]) -> gr.Plot:
        """Create confidence score bar chart"""
        # Parse confidence percentages
        domains = list(confidence.keys())
        scores = [float(v.strip('%')) for v in confidence.values()]
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c']  # Blue, orange, green

        # Create plotly bar chart
        fig = go.Figure(data=[
            go.Bar(
                x=domains,
                y=scores,
                marker_color=colors,
                text=[f"{s:.1f}%" for s in scores],
                textposition='outside'
            )
        ])

        fig.update_layout(
            title="Routing Confidence Scores",
            xaxis_title="Domain",
            yaxis_title="Confidence (%)",
            yaxis_range=[0, 100],
            height=300,
            showlegend=False,
            margin=dict(l=20, r=20, t=40, b=20)
        )

        return fig

    def _format_domain_dist(self, dist: Dict) -> str:
        """Format domain distribution for display"""
        total = sum(dist.values())
        if total == 0:
            return "No queries yet"

        parts = []
        for domain, count in dist.items():
            pct = (count / total) * 100
            parts.append(f"{domain}: {count} ({pct:.0f}%)")
        return ", ".join(parts)

    def get_example_query(self, domain: str) -> str:
        """Get random example query for domain"""
        import random
        domain_lower = domain.lower()
        if domain_lower in EXAMPLE_QUERIES:
            return random.choice(EXAMPLE_QUERIES[domain_lower])
        return ""

    def create_interface(self):
        """Create Gradio interface"""

        # Custom CSS for better styling
        css = """
        .container {max-width: 1200px; margin: auto;}
        .header {text-align: center; padding: 20px;}
        .output-box {min-height: 150px;}
        .confidence-box {background: #f0f0f0; padding: 15px; border-radius: 5px;}
        """

        with gr.Blocks(css=css, title="EdgeMoE Demo") as demo:
            # Header
            gr.Markdown("""
            # 🚀 EdgeMoE - Mixture of Experts Language Model

            **Interactive demo of domain-aware text generation using specialized LoRA experts**

            This system routes your query to one of three domain-specific experts:
            - 💻 **Code Expert**: Programming, algorithms, software development
            - 📚 **General Expert**: Facts, history, common knowledge
            - 🔬 **Research Expert**: Science, technical explanations, academic topics
            """, elem_classes=["header"])

            with gr.Row():
                # Left column: Input
                with gr.Column(scale=1):
                    query_input = gr.Textbox(
                        label="Enter your query",
                        placeholder="Type your question here...",
                        lines=3
                    )

                    with gr.Row():
                        submit_btn = gr.Button("Generate", variant="primary", scale=2)
                        clear_btn = gr.Button("Clear", scale=1)

                    # Example queries
                    gr.Markdown("### 📝 Example Queries")
                    with gr.Row():
                        code_example = gr.Button("💻 Code", size="sm")
                        general_example = gr.Button("📚 General", size="sm")
                        research_example = gr.Button("🔬 Research", size="sm")

                    # System info
                    gr.Markdown(f"""
                    ### ℹ️ System Info
                    - **Base Model**: LFM2-1.2B
                    - **Experts**: 3 domain-specific LoRA adapters
                    - **Cache**: 2-expert capacity (LRU eviction)
                    - **Device**: {'CUDA (GPU)' if torch.cuda.is_available() else 'CPU'}
                    """)

                # Right column: Output
                with gr.Column(scale=2):
                    # Response text
                    response_output = gr.Textbox(
                        label="Generated Response",
                        lines=6,
                        elem_classes=["output-box"]
                    )

                    # Domain info
                    domain_output = gr.Markdown()

                    # Confidence chart
                    confidence_plot = gr.Plot(label="Routing Confidence")

            # Bottom row: Statistics
            with gr.Row():
                with gr.Column():
                    timing_output = gr.Markdown()
                with gr.Column():
                    cache_output = gr.Markdown()

            # Usage guide
            with gr.Accordion("📖 How to Use", open=False):
                gr.Markdown("""
                ### Using the Demo

                1. **Enter a query** in the text box above
                2. **Click "Generate"** to route and generate a response
                3. **View the routing decision** and confidence scores
                4. **Check performance metrics** including cache hit rate

                ### Tips for Best Results

                - Be specific in your queries for better routing
                - Try different domains to see expert specialization
                - Watch the cache hit rate improve with repeated domains
                - Code queries work best with "write", "implement", "function"
                - General queries work best with "who", "what", "where"
                - Research queries work best with "explain", "how does", "mechanism"

                ### Understanding the Metrics

                - **Confidence Scores**: How confident the router is for each domain (higher is better)
                - **Cache Hit**: Whether the expert was already loaded (✅) or needed loading (❌)
                - **Latency**: Total time from query to response
                - **Domain Distribution**: Which experts are being used over the session
                """)

            # Event handlers
            submit_btn.click(
                fn=self.generate_response,
                inputs=[query_input],
                outputs=[response_output, domain_output, confidence_plot, timing_output, cache_output]
            )

            clear_btn.click(
                fn=lambda: ("", "", None, "", ""),
                inputs=None,
                outputs=[query_input, response_output, confidence_plot, timing_output, cache_output]
            )

            # Example query buttons
            code_example.click(
                fn=lambda: self.get_example_query("code"),
                inputs=None,
                outputs=query_input
            )

            general_example.click(
                fn=lambda: self.get_example_query("general"),
                inputs=None,
                outputs=query_input
            )

            research_example.click(
                fn=lambda: self.get_example_query("research"),
                inputs=None,
                outputs=query_input
            )

        return demo


def main():
    """Launch the web demo"""
    print("\n" + "=" * 70)
    print("EDGEMOE WEB DEMO")
    print("=" * 70)

    try:
        # Create demo
        demo_app = EdgeMoEDemo()
        interface = demo_app.create_interface()

        # Launch
        print("\n🌐 Launching web interface...")
        print("=" * 70)

        interface.launch(
            server_name="0.0.0.0",  # Allow external access
            server_port=7860,
            share=False,  # Set to True to create public link
            show_error=True
        )

    except KeyboardInterrupt:
        print("\n\n👋 Demo stopped by user")
    except Exception as e:
        print(f"\n❌ Error launching demo: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
