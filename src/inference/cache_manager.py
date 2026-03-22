"""
Cache Manager for Expert Models
Week 7-8: Basic Cache Manager with LRU Eviction

Manages loading/unloading of LoRA expert adapters to minimize memory usage
while keeping frequently-used experts in cache for fast access.

Based on PEFT documentation:
https://huggingface.co/docs/peft/main/en/index
"""

import torch
from collections import OrderedDict
from typing import Optional, Dict, Tuple
import time
import os
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import gc


class CacheStatistics:
    """Track cache performance metrics"""

    def __init__(self):
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.load_times = []  # Track load times for benchmarking

    def record_hit(self):
        """Record a cache hit"""
        self.hits += 1

    def record_miss(self, load_time: float):
        """Record a cache miss and load time"""
        self.misses += 1
        self.load_times.append(load_time)

    def record_eviction(self):
        """Record an eviction"""
        self.evictions += 1

    def get_hit_rate(self) -> float:
        """Calculate cache hit rate"""
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0

    def get_avg_load_time(self) -> float:
        """Get average expert load time in milliseconds"""
        if not self.load_times:
            return 0.0
        return (sum(self.load_times) / len(self.load_times)) * 1000  # Convert to ms

    def get_stats(self) -> Dict:
        """Get all statistics"""
        return {
            'hits': self.hits,
            'misses': self.misses,
            'evictions': self.evictions,
            'hit_rate': self.get_hit_rate(),
            'avg_load_time_ms': self.get_avg_load_time(),
            'total_accesses': self.hits + self.misses
        }

    def reset(self):
        """Reset all statistics"""
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.load_times = []


class CacheManager:
    """
    LRU Cache Manager for Expert Models

    Keeps a limited number of experts in memory using LRU eviction policy.
    When cache is full and a new expert is requested, the least recently
    used expert is evicted to make room.

    Args:
        base_model_name: Name/path of base model (LFM2-1.2B)
        expert_dir: Directory containing expert adapters
        capacity: Maximum number of experts to keep in cache (default: 2)
        device: Device to load models on (cuda/cpu)
    """

    def __init__(
        self,
        base_model_name: str,
        expert_dir: str,
        capacity: int = 2,
        device: str = "cuda"
    ):
        self.base_model_name = base_model_name
        self.expert_dir = expert_dir
        self.capacity = capacity
        self.device = device

        # LRU cache using OrderedDict (maintains insertion order)
        # Key: expert_id, Value: (PeftModel, load_time)
        self.cache: OrderedDict = OrderedDict()

        # Load base model once (shared by all experts)
        print(f"Loading base model: {base_model_name}")
        self.base_model = AutoModelForCausalLM.from_pretrained(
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

        # Statistics tracking
        self.stats = CacheStatistics()

        print(f"CacheManager initialized:")
        print(f"  Capacity: {capacity} experts")
        print(f"  Device: {device}")
        print(f"  Expert directory: {expert_dir}")

    def _get_expert_path(self, expert_id: int) -> str:
        """Get path to expert adapter directory"""
        expert_names = {
            0: 'expert_code',
            1: 'expert_general',
            2: 'expert_research'
        }

        if expert_id not in expert_names:
            raise ValueError(f"Invalid expert_id: {expert_id}. Must be 0, 1, or 2.")

        expert_path = os.path.join(self.expert_dir, expert_names[expert_id])

        if not os.path.exists(expert_path):
            raise FileNotFoundError(f"Expert not found: {expert_path}")

        return expert_path

    def _load_expert(self, expert_id: int) -> PeftModel:
        """
        Load expert adapter from disk

        Uses PEFT's PeftModel.from_pretrained() to load LoRA adapter
        onto the base model. Returns a new model instance with adapter applied.
        """
        expert_path = self._get_expert_path(expert_id)

        start_time = time.time()

        # Load LoRA adapter using PEFT
        # Reference: https://huggingface.co/docs/peft/main/en/package_reference/peft_model
        model = PeftModel.from_pretrained(
            self.base_model,
            expert_path,
            device_map=self.device
        )
        model.eval()

        load_time = time.time() - start_time

        return model, load_time

    def _evict_lru(self):
        """
        Evict least recently used expert from cache

        OrderedDict maintains insertion order, so first item is LRU
        """
        if not self.cache:
            return

        # Pop first (least recently used) item
        evicted_id, (evicted_model, _) = self.cache.popitem(last=False)

        # Free memory
        del evicted_model
        if self.device == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

        self.stats.record_eviction()

        print(f"  Evicted expert {evicted_id} (LRU)")

    def get_expert(self, expert_id: int) -> PeftModel:
        """
        Get expert model (from cache or load from disk)

        Args:
            expert_id: Expert ID (0=code, 1=general, 2=research)

        Returns:
            PeftModel with LoRA adapter applied

        Uses LRU policy:
        - If in cache: Move to end (mark as recently used), return model
        - If not in cache: Load from disk, add to cache, evict LRU if full
        """
        # Cache hit
        if expert_id in self.cache:
            # Move to end (most recently used)
            self.cache.move_to_end(expert_id)
            model, _ = self.cache[expert_id]
            self.stats.record_hit()
            return model

        # Cache miss - load from disk
        print(f"  Cache miss: Loading expert {expert_id}...")
        model, load_time = self._load_expert(expert_id)
        self.stats.record_miss(load_time)

        # Evict LRU if cache is full
        if len(self.cache) >= self.capacity:
            self._evict_lru()

        # Add to cache (most recently used position)
        self.cache[expert_id] = (model, load_time)

        print(f"  Loaded expert {expert_id} in {load_time*1000:.1f}ms")

        return model

    def get_statistics(self) -> Dict:
        """Get cache performance statistics"""
        return self.stats.get_stats()

    def reset_statistics(self):
        """Reset cache statistics"""
        self.stats.reset()

    def clear_cache(self):
        """Clear all cached experts"""
        for expert_id, (model, _) in self.cache.items():
            del model

        self.cache.clear()

        if self.device == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

        print("Cache cleared")

    def get_cached_experts(self) -> list:
        """Get list of currently cached expert IDs (in LRU order)"""
        return list(self.cache.keys())

    def __del__(self):
        """Cleanup when CacheManager is destroyed"""
        self.clear_cache()
        if hasattr(self, 'base_model'):
            del self.base_model


def test_cache_manager():
    """Test CacheManager functionality"""
    print("=" * 70)
    print("CACHE MANAGER TEST")
    print("=" * 70)

    # Configuration
    base_model = "LiquidAI/LFM2-1.2B"
    expert_dir = "./models/experts"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Create cache manager with capacity=2
    print("\n1. Initializing CacheManager (capacity=2)...")
    cache = CacheManager(
        base_model_name=base_model,
        expert_dir=expert_dir,
        capacity=2,
        device=device
    )

    # Test sequence: 0, 1, 2, 0, 1
    # Expected:
    # - Load 0 (miss)
    # - Load 1 (miss)
    # - Load 2 (miss, evicts 0)
    # - Load 0 (miss, evicts 1)
    # - Load 1 (miss, evicts 2)

    print("\n2. Testing cache with access pattern: 0, 1, 2, 0, 1")
    print("-" * 70)

    test_sequence = [0, 1, 2, 0, 1]

    for expert_id in test_sequence:
        print(f"\nAccessing expert {expert_id}...")
        expert = cache.get_expert(expert_id)
        print(f"  Cached experts: {cache.get_cached_experts()}")

    # Show statistics
    print("\n3. Cache Statistics:")
    print("-" * 70)
    stats = cache.get_statistics()
    for key, value in stats.items():
        if 'rate' in key:
            print(f"  {key}: {value:.2%}")
        elif 'time' in key:
            print(f"  {key}: {value:.1f}ms")
        else:
            print(f"  {key}: {value}")

    # Benchmark load time
    print("\n4. Load Time Benchmark:")
    print("-" * 70)
    avg_load_time = stats['avg_load_time_ms']
    target_time = 150.0

    if avg_load_time < target_time:
        print(f"  ✓ PASS: {avg_load_time:.1f}ms < {target_time}ms target")
    else:
        print(f"  ✗ FAIL: {avg_load_time:.1f}ms >= {target_time}ms target")

    print("\n" + "=" * 70)
    print("Test complete!")
    print("=" * 70)


if __name__ == "__main__":
    test_cache_manager()
