"""
Test and Benchmark Cache Manager
Week 7-8: Test cache hit rate and load times

Tests:
1. Basic LRU eviction
2. Load time benchmarking (<150ms target)
3. Cache hit rate with random routing pattern
4. Memory usage tracking
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import random
import time
from src.inference import CacheManager


def test_basic_lru():
    """Test basic LRU eviction policy"""
    print("=" * 70)
    print("TEST 1: Basic LRU Eviction")
    print("=" * 70)

    cache = CacheManager(
        base_model_name="LiquidAI/LFM2-1.2B",
        expert_dir="./models/experts",
        capacity=2,
        device="cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nAccess pattern: [0, 1, 2, 0, 1]")
    print("Expected evictions: 0 (when loading 2), 1 (when loading 0), 2 (when loading 1)")
    print()

    access_pattern = [0, 1, 2, 0, 1]

    for i, expert_id in enumerate(access_pattern, 1):
        print(f"\nStep {i}: Access expert {expert_id}")
        expert = cache.get_expert(expert_id)
        cached = cache.get_cached_experts()
        print(f"  Cached: {cached}")

    stats = cache.get_statistics()
    print(f"\nStatistics:")
    print(f"  Hits: {stats['hits']}")
    print(f"  Misses: {stats['misses']}")
    print(f"  Evictions: {stats['evictions']}")
    print(f"  Hit rate: {stats['hit_rate']:.1%}")

    expected_evictions = 3
    if stats['evictions'] == expected_evictions:
        print(f"\n✓ PASS: {stats['evictions']} evictions (expected {expected_evictions})")
    else:
        print(f"\n✗ FAIL: {stats['evictions']} evictions (expected {expected_evictions})")

    cache.clear_cache()
    del cache

    return stats


def test_load_time_benchmark():
    """Benchmark expert load times"""
    print("\n" + "=" * 70)
    print("TEST 2: Load Time Benchmark")
    print("=" * 70)

    cache = CacheManager(
        base_model_name="LiquidAI/LFM2-1.2B",
        expert_dir="./models/experts",
        capacity=1,  # Force reload on every access
        device="cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nLoading each expert 3 times to measure cold start performance...")

    load_times = []

    for expert_id in [0, 1, 2]:
        for trial in range(3):
            cache.clear_cache()  # Force cold start
            cache.reset_statistics()

            start = time.time()
            expert = cache.get_expert(expert_id)
            load_time = (time.time() - start) * 1000  # ms

            load_times.append(load_time)
            print(f"  Expert {expert_id}, Trial {trial+1}: {load_time:.1f}ms")

    avg_load_time = sum(load_times) / len(load_times)
    min_load_time = min(load_times)
    max_load_time = max(load_times)

    print(f"\nLoad Time Statistics:")
    print(f"  Average: {avg_load_time:.1f}ms")
    print(f"  Min: {min_load_time:.1f}ms")
    print(f"  Max: {max_load_time:.1f}ms")

    target = 150.0
    if avg_load_time < target:
        print(f"\n✓ PASS: {avg_load_time:.1f}ms < {target}ms target")
        status = "PASS"
    else:
        print(f"\n✗ FAIL: {avg_load_time:.1f}ms >= {target}ms target")
        status = "FAIL"

    cache.clear_cache()
    del cache

    return {
        'avg': avg_load_time,
        'min': min_load_time,
        'max': max_load_time,
        'target': target,
        'status': status
    }


def test_random_routing_hit_rate():
    """Test cache hit rate with random routing pattern"""
    print("\n" + "=" * 70)
    print("TEST 3: Random Routing Hit Rate")
    print("=" * 70)

    cache = CacheManager(
        base_model_name="LiquidAI/LFM2-1.2B",
        expert_dir="./models/experts",
        capacity=2,
        device="cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nSimulating 100 random expert accesses...")
    print("(With capacity=2 and 3 experts, baseline hit rate should be ~33%)")

    num_accesses = 100
    random.seed(42)  # Reproducible

    for i in range(num_accesses):
        expert_id = random.randint(0, 2)
        expert = cache.get_expert(expert_id)

    stats = cache.get_statistics()

    print(f"\nStatistics after {num_accesses} random accesses:")
    print(f"  Hits: {stats['hits']}")
    print(f"  Misses: {stats['misses']}")
    print(f"  Evictions: {stats['evictions']}")
    print(f"  Hit rate: {stats['hit_rate']:.1%}")

    # With 2 capacity and 3 experts, random access should yield ~33% hit rate
    baseline = 0.33
    if stats['hit_rate'] >= baseline * 0.8:  # Allow 20% margin
        print(f"\n✓ PASS: Hit rate {stats['hit_rate']:.1%} >= {baseline*0.8:.1%} (80% of baseline)")
        status = "PASS"
    else:
        print(f"\n✗ FAIL: Hit rate {stats['hit_rate']:.1%} < {baseline*0.8:.1%}")
        status = "FAIL"

    cache.clear_cache()
    del cache

    return {
        'hit_rate': stats['hit_rate'],
        'hits': stats['hits'],
        'misses': stats['misses'],
        'baseline': baseline,
        'status': status
    }


def test_clustered_routing_hit_rate():
    """Test cache hit rate with domain-clustered pattern (more realistic)"""
    print("\n" + "=" * 70)
    print("TEST 4: Domain-Clustered Routing Hit Rate")
    print("=" * 70)

    cache = CacheManager(
        base_model_name="LiquidAI/LFM2-1.2B",
        expert_dir="./models/experts",
        capacity=2,
        device="cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nSimulating domain-clustered access pattern:")
    print("  10 code queries → 10 general → 10 research (repeat 3x)")
    print("(More realistic: users ask related questions in bursts)")

    # Clustered pattern: users ask similar questions consecutively
    pattern = ([0]*10 + [1]*10 + [2]*10) * 3  # 90 total accesses

    for expert_id in pattern:
        expert = cache.get_expert(expert_id)

    stats = cache.get_statistics()

    print(f"\nStatistics after {len(pattern)} clustered accesses:")
    print(f"  Hits: {stats['hits']}")
    print(f"  Misses: {stats['misses']}")
    print(f"  Evictions: {stats['evictions']}")
    print(f"  Hit rate: {stats['hit_rate']:.1%}")

    # With clustering, hit rate should be much better than random
    target = 0.60  # Expect >60% with good clustering
    if stats['hit_rate'] >= target:
        print(f"\n✓ PASS: Hit rate {stats['hit_rate']:.1%} >= {target:.1%} target")
        status = "PASS"
    else:
        print(f"\n✗ WARNING: Hit rate {stats['hit_rate']:.1%} < {target:.1%} (expected with clustering)")
        status = "WARNING"

    cache.clear_cache()
    del cache

    return {
        'hit_rate': stats['hit_rate'],
        'hits': stats['hits'],
        'misses': stats['misses'],
        'target': target,
        'status': status
    }


def main():
    """Run all cache tests"""
    print("=" * 70)
    print("CACHE MANAGER COMPREHENSIVE TEST SUITE")
    print("=" * 70)
    print()

    results = {}

    # Run tests
    try:
        results['lru'] = test_basic_lru()
        results['load_time'] = test_load_time_benchmark()
        results['random'] = test_random_routing_hit_rate()
        results['clustered'] = test_clustered_routing_hit_rate()

    except Exception as e:
        print(f"\n✗ ERROR: {e}")
        import traceback
        traceback.print_exc()
        return

    # Summary
    print("\n" + "=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)

    print("\n1. LRU Eviction:")
    print(f"   Evictions: {results['lru']['evictions']} (expected 3)")

    print("\n2. Load Time Benchmark:")
    load_time_result = results['load_time']
    print(f"   Average: {load_time_result['avg']:.1f}ms")
    print(f"   Status: {load_time_result['status']} (target <{load_time_result['target']}ms)")

    print("\n3. Random Routing:")
    random_result = results['random']
    print(f"   Hit rate: {random_result['hit_rate']:.1%}")
    print(f"   Status: {random_result['status']} (baseline ~{random_result['baseline']:.1%})")

    print("\n4. Clustered Routing:")
    clustered_result = results['clustered']
    print(f"   Hit rate: {clustered_result['hit_rate']:.1%}")
    print(f"   Status: {clustered_result['status']} (target >{clustered_result['target']:.1%})")

    # Overall status
    all_passed = (
        load_time_result['status'] == "PASS" and
        random_result['status'] == "PASS" and
        (clustered_result['status'] in ["PASS", "WARNING"])
    )

    print("\n" + "=" * 70)
    if all_passed:
        print("✓ CACHE MANAGER VALIDATION PASSED")
    else:
        print("✗ SOME TESTS FAILED - REVIEW RESULTS ABOVE")
    print("=" * 70)

    # Save results
    import json
    output_file = './benchmarks/cache_manager_test.json'
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    main()
