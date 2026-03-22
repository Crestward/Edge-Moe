"""
EdgeMoE Inference Pipeline
Production-ready end-to-end inference system

Integrates:
- Domain Router (99.98% accuracy)
- Cache Manager (69-90% hit rate, 66ms load time)
- LoRA Expert Models (14MB each)
- Text Generation

Usage:
    pipeline = EdgeMoEPipeline()
    response = pipeline.generate("Write a Python function to reverse a string")
"""

import torch
import time
from typing import Dict, Optional, List
from transformers import AutoTokenizer, AutoModel
import os
import sys

# Add src to path for imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from .cache_manager import CacheManager
from src.models.moe_layer import DomainRouter as DomainRouterModule


class DomainRouter:
    """
    Domain Router for expert selection
    Wraps the trained router model for inference
    """

    def __init__(self, router_path: str, base_model_name: str, device: str = "cuda"):
        self.device = device

        print(f"Loading router from: {router_path}")

        # Load checkpoint
        checkpoint = torch.load(
            os.path.join(router_path, 'best_router.pt'),
            map_location=device
        )

        # Load base model
        self.base_model = AutoModel.from_pretrained(
            base_model_name,
            torch_dtype=torch.bfloat16,
            device_map=device,
            trust_remote_code=True
        )
        self.base_model.eval()

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(base_model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Recreate router head using the actual DomainRouter class
        hidden_size = self.base_model.config.hidden_size
        self.router_head = DomainRouterModule(hidden_size=hidden_size, num_experts=3).to(device)

        # Load router weights
        # The checkpoint has keys like 'router_head.router.0.weight'
        # DomainRouter expects keys like 'router.0.weight'
        router_state = {}
        for k, v in checkpoint['router_state_dict'].items():
            if 'router_head' in k:
                # Remove 'router_head.' prefix to get 'router.0.weight'
                new_key = k.replace('router_head.', '')
                router_state[new_key] = v

        self.router_head.load_state_dict(router_state, strict=False)
        self.router_head.eval()

        print("Router loaded successfully")

    def route(self, text: str) -> tuple[int, torch.Tensor]:
        """
        Route input text to appropriate expert

        Args:
            text: Input text to route

        Returns:
            (expert_id, confidence_scores)
        """
        # Tokenize
        inputs = self.tokenizer(
            text,
            max_length=256,
            truncation=True,
            padding='max_length',
            return_tensors='pt'
        ).to(self.device)

        with torch.no_grad():
            # Get embeddings from base model
            outputs = self.base_model(
                input_ids=inputs['input_ids'],
                attention_mask=inputs['attention_mask'],
                output_hidden_states=True
            )

            hidden_states = outputs.last_hidden_state

            # Mean pooling
            mask_expanded = inputs['attention_mask'].unsqueeze(-1).expand(hidden_states.size()).float()
            sum_hidden = torch.sum(hidden_states * mask_expanded, dim=1)
            sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
            pooled = sum_hidden / sum_mask

            # Get router predictions
            # DomainRouter.forward() returns (expert_indices, router_logits)
            _, router_logits = self.router_head(pooled.unsqueeze(1))
            router_logits = router_logits.squeeze(1)  # Remove seq_len dimension

            # Get probabilities
            probs = torch.softmax(router_logits, dim=-1)

            # Select expert
            expert_id = torch.argmax(probs, dim=-1).item()

        return expert_id, probs[0]


class EdgeMoEPipeline:
    """
    Complete EdgeMoE inference pipeline

    Combines router, cache manager, and expert models for
    efficient domain-aware text generation.

    Args:
        router_path: Path to trained router
        expert_dir: Directory containing expert adapters
        base_model_name: Base model name (LFM2-1.2B)
        cache_capacity: Number of experts to keep in cache
        device: Device for inference (cuda/cpu)
    """

    def __init__(
        self,
        router_path: str = "./models/router/router_real",
        expert_dir: str = "./models/experts",
        base_model_name: str = "LiquidAI/LFM2-1.2B",
        cache_capacity: int = 2,
        device: str = "cuda"
    ):
        self.device = device
        self.domain_names = {0: 'code', 1: 'general', 2: 'research'}

        print("=" * 70)
        print("INITIALIZING EDGEMOE PIPELINE")
        print("=" * 70)

        # Initialize router
        print("\n1. Loading domain router...")
        self.router = DomainRouter(router_path, base_model_name, device)

        # Initialize cache manager
        print("\n2. Initializing cache manager...")
        self.cache = CacheManager(
            base_model_name=base_model_name,
            expert_dir=expert_dir,
            capacity=cache_capacity,
            device=device
        )

        # Get tokenizer from cache
        self.tokenizer = self.cache.tokenizer

        # Statistics
        self.inference_stats = {
            'total_queries': 0,
            'domain_counts': {0: 0, 1: 0, 2: 0},
            'total_latency': 0,
            'routing_latency': 0,
            'generation_latency': 0
        }

        print("\n" + "=" * 70)
        print("[SUCCESS] EDGEMOE PIPELINE READY")
        print("=" * 70)

    def generate(
        self,
        prompt: str,
        max_length: int = 100,
        temperature: float = 0.7,
        top_p: float = 0.9,
        return_stats: bool = False
    ) -> str | Dict:
        """
        Generate text using domain-aware expert routing

        Args:
            prompt: Input prompt
            max_length: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling threshold
            return_stats: Whether to return detailed statistics

        Returns:
            Generated text (or dict with text + stats if return_stats=True)
        """
        start_time = time.time()

        # Step 1: Route to expert
        route_start = time.time()
        expert_id, confidences = self.router.route(prompt)
        routing_time = time.time() - route_start

        domain_name = self.domain_names[expert_id]

        # Step 2: Get expert from cache
        cache_start = time.time()
        expert_model = self.cache.get_expert(expert_id)
        cache_time = time.time() - cache_start

        # Step 3: Generate
        gen_start = time.time()

        inputs = self.tokenizer(
            prompt,
            return_tensors='pt',
            truncation=True,
            max_length=512
        ).to(self.device)

        with torch.no_grad():
            outputs = expert_model.generate(
                **inputs,
                max_new_tokens=max_length,
                temperature=temperature,
                top_p=top_p,
                do_sample=True,
                repetition_penalty=1.2,        # Penalize repeated tokens
                no_repeat_ngram_size=3,        # Block repeated 3-grams
                pad_token_id=self.tokenizer.eos_token_id
            )

        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        # Remove prompt from output
        if generated_text.startswith(prompt):
            generated_text = generated_text[len(prompt):].strip()

        generation_time = time.time() - gen_start

        total_time = time.time() - start_time

        # Update statistics
        self.inference_stats['total_queries'] += 1
        self.inference_stats['domain_counts'][expert_id] += 1
        self.inference_stats['total_latency'] += total_time
        self.inference_stats['routing_latency'] += routing_time
        self.inference_stats['generation_latency'] += generation_time

        if return_stats:
            cache_stats = self.cache.get_statistics()

            return {
                'text': generated_text,
                'domain': domain_name,
                'expert_id': expert_id,
                'confidence': {
                    'code': f"{confidences[0].item():.2%}",
                    'general': f"{confidences[1].item():.2%}",
                    'research': f"{confidences[2].item():.2%}"
                },
                'timing': {
                    'total': f"{total_time*1000:.1f}ms",
                    'routing': f"{routing_time*1000:.1f}ms",
                    'cache': f"{cache_time*1000:.1f}ms",
                    'generation': f"{generation_time*1000:.1f}ms"
                },
                'cache_hit': expert_id in [e for e in self.cache.get_cached_experts()[:1]],
                'cache_stats': cache_stats
            }

        return generated_text

    def get_statistics(self) -> Dict:
        """Get inference statistics"""
        avg_latency = (
            self.inference_stats['total_latency'] / self.inference_stats['total_queries']
            if self.inference_stats['total_queries'] > 0 else 0
        )

        cache_stats = self.cache.get_statistics()

        return {
            'total_queries': self.inference_stats['total_queries'],
            'domain_distribution': {
                self.domain_names[k]: v
                for k, v in self.inference_stats['domain_counts'].items()
            },
            'avg_latency_ms': avg_latency * 1000,
            'cache_hit_rate': cache_stats['hit_rate'],
            'cache_stats': cache_stats
        }

    def reset_statistics(self):
        """Reset all statistics"""
        self.inference_stats = {
            'total_queries': 0,
            'domain_counts': {0: 0, 1: 0, 2: 0},
            'total_latency': 0,
            'routing_latency': 0,
            'generation_latency': 0
        }
        self.cache.reset_statistics()


def demo():
    """Quick demo of EdgeMoE pipeline"""
    print("\n" + "=" * 70)
    print("EDGEMOE PIPELINE DEMO")
    print("=" * 70)

    # Initialize pipeline
    pipeline = EdgeMoEPipeline()

    # Test queries
    queries = [
        "Write a Python function to calculate fibonacci numbers",
        "Who was Albert Einstein?",
        "Explain the attention mechanism in transformers"
    ]

    print("\n" + "=" * 70)
    print("GENERATING RESPONSES")
    print("=" * 70)

    for i, query in enumerate(queries, 1):
        print(f"\nQuery {i}: {query}")
        print("-" * 70)

        result = pipeline.generate(query, max_length=50, return_stats=True)

        print(f"Domain: {result['domain']} (confidence: {result['confidence'][result['domain']]})")
        print(f"Response: {result['text'][:200]}...")
        print(f"Timing: {result['timing']['total']} (routing: {result['timing']['routing']}, "
              f"cache: {result['timing']['cache']}, gen: {result['timing']['generation']})")

    # Show statistics
    print("\n" + "=" * 70)
    print("PIPELINE STATISTICS")
    print("=" * 70)

    stats = pipeline.get_statistics()
    print(f"Total queries: {stats['total_queries']}")
    print(f"Domain distribution: {stats['domain_distribution']}")
    print(f"Average latency: {stats['avg_latency_ms']:.1f}ms")
    print(f"Cache hit rate: {stats['cache_hit_rate']:.1%}")


if __name__ == "__main__":
    demo()
