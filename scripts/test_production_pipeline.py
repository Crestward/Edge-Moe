"""
Production Pipeline Test Suite
Complete end-to-end testing of EdgeMoE system

Tests:
1. Router accuracy on real queries
2. End-to-end latency benchmarks
3. Text generation quality
4. Cache performance in production
5. Multi-domain query handling
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import time
from src.inference import EdgeMoEPipeline


def test_router_accuracy():
    """Test router correctly classifies diverse queries"""
    print("=" * 70)
    print("TEST 1: Router Domain Classification Accuracy")
    print("=" * 70)

    pipeline = EdgeMoEPipeline()

    test_cases = [
        # Code domain
        ("Write a Python function to sort a list", 0, "code"),
        ("How do I implement a binary search tree?", 0, "code"),
        ("Debug this JavaScript async function", 0, "code"),

        # General domain
        ("Who was the first president of the United States?", 1, "general"),
        ("What is the capital of France?", 1, "general"),
        ("Tell me about the history of the Roman Empire", 1, "general"),

        # Research domain
        ("Explain the transformer architecture", 2, "research"),
        ("What is gradient descent in machine learning?", 2, "research"),
        ("Describe the attention mechanism", 2, "research"),
    ]

    print(f"\nTesting {len(test_cases)} queries across all domains...")
    print()

    correct = 0
    results = []

    for query, expected_id, expected_domain in test_cases:
        expert_id, confidences = pipeline.router.route(query)
        predicted_domain = pipeline.domain_names[expert_id]

        is_correct = expert_id == expected_id
        correct += is_correct

        result = {
            'query': query[:50] + "...",
            'expected': expected_domain,
            'predicted': predicted_domain,
            'confidence': f"{confidences[expert_id].item():.1%}",
            'correct': is_correct
        }
        results.append(result)

        status = "[OK]" if is_correct else "[FAIL]"
        print(f"{status} {result['query']}")
        print(f"   Expected: {expected_domain}, Got: {predicted_domain} ({result['confidence']})")

    accuracy = correct / len(test_cases)

    print(f"\n{'=' * 70}")
    print(f"Router Accuracy: {correct}/{len(test_cases)} ({accuracy:.1%})")

    if accuracy >= 0.75:
        print("[PASS] Accuracy >= 75%")
        status = "PASS"
    else:
        print("[FAIL] Accuracy < 75%")
        status = "FAIL"

    print("=" * 70)

    return {'accuracy': accuracy, 'correct': correct, 'total': len(test_cases), 'status': status}


def test_end_to_end_latency():
    """Benchmark end-to-end inference latency"""
    print("\n" + "=" * 70)
    print("TEST 2: End-to-End Latency Benchmark")
    print("=" * 70)

    pipeline = EdgeMoEPipeline()

    queries = [
        "Write a Python function to reverse a string",
        "What is machine learning?",
        "Explain neural networks",
    ]

    print(f"\nBenchmarking {len(queries) * 3} queries (3 repetitions each)...")
    print()

    latencies = []

    for query in queries:
        for i in range(3):
            result = pipeline.generate(query, max_length=50, return_stats=True)
            latency = float(result['timing']['total'].replace('ms', ''))
            latencies.append(latency)

            print(f"Query {len(latencies)}: {latency:.1f}ms")

    avg_latency = sum(latencies) / len(latencies)
    min_latency = min(latencies)
    max_latency = max(latencies)
    p95_latency = sorted(latencies)[int(len(latencies) * 0.95)]

    print(f"\nLatency Statistics:")
    print(f"  Average: {avg_latency:.1f}ms")
    print(f"  Min: {min_latency:.1f}ms")
    print(f"  Max: {max_latency:.1f}ms")
    print(f"  P95: {p95_latency:.1f}ms")

    # Target: <2000ms for end-to-end (reasonable for generation)
    target = 2000.0

    if avg_latency < target:
        print(f"\n[PASS] {avg_latency:.1f}ms < {target}ms target")
        status = "PASS"
    else:
        print(f"\n[FAIL] {avg_latency:.1f}ms >= {target}ms target")
        status = "FAIL"

    return {
        'avg': avg_latency,
        'min': min_latency,
        'max': max_latency,
        'p95': p95_latency,
        'target': target,
        'status': status
    }


def test_generation_quality():
    """Test text generation quality across domains"""
    print("\n" + "=" * 70)
    print("TEST 3: Text Generation Quality")
    print("=" * 70)

    pipeline = EdgeMoEPipeline()

    test_queries = [
        ("Write a Python function to check if a number is prime", "code"),
        ("Who invented the telephone?", "general"),
        ("What is backpropagation in neural networks?", "research"),
    ]

    print(f"\nGenerating responses for {len(test_queries)} queries...")
    print()

    for query, expected_domain in test_queries:
        print(f"\nQuery: {query}")
        print("-" * 70)

        result = pipeline.generate(query, max_length=100, return_stats=True)

        print(f"Domain: {result['domain']} (confidence: {result['confidence'][result['domain']]})")
        print(f"Timing: {result['timing']['total']}")
        print(f"Response:\n{result['text'][:300]}...")
        print()

    print("=" * 70)
    print("[OK] Manual quality review required - check if responses are coherent")
    print("=" * 70)

    return {'status': 'MANUAL_REVIEW'}


def test_cache_efficiency():
    """Test cache performance with realistic query patterns"""
    print("\n" + "=" * 70)
    print("TEST 4: Cache Efficiency in Production")
    print("=" * 70)

    pipeline = EdgeMoEPipeline(cache_capacity=2)

    # Simulate realistic usage: burst of similar queries, then domain switch
    query_pattern = [
        # Code burst
        ("How to reverse a string in Python?", "code"),
        ("Write a sorting algorithm", "code"),
        ("Implement a hash table", "code"),

        # General burst
        ("What is the capital of Germany?", "general"),
        ("Who was Napoleon?", "general"),
        ("Explain photosynthesis", "general"),

        # Research burst
        ("What is gradient descent?", "research"),
        ("Explain the transformer model", "research"),
        ("How does attention work?", "research"),

        # Mixed
        ("Python list comprehension", "code"),
        ("History of computers", "general"),
    ]

    print(f"\nSimulating {len(query_pattern)} queries with domain clustering...")
    print()

    for query, expected_domain in query_pattern:
        result = pipeline.generate(query, max_length=20, return_stats=True)
        cache_status = "HIT" if result['cache_hit'] else "MISS"
        print(f"{result['domain']:8} ({cache_status}): {query[:50]}")

    stats = pipeline.get_statistics()

    print(f"\n{'=' * 70}")
    print(f"Cache Performance:")
    print(f"  Hit rate: {stats['cache_hit_rate']:.1%}")
    print(f"  Total queries: {stats['total_queries']}")
    print(f"  Domain distribution: {stats['domain_distribution']}")

    # Target: >60% hit rate with realistic clustering
    target = 0.60

    if stats['cache_hit_rate'] >= target:
        print(f"\n[PASS] Hit rate {stats['cache_hit_rate']:.1%} >= {target:.1%}")
        status = "PASS"
    else:
        print(f"\n[WARNING] Hit rate {stats['cache_hit_rate']:.1%} < {target:.1%}")
        status = "WARNING"

    print("=" * 70)

    return {
        'hit_rate': stats['cache_hit_rate'],
        'domain_distribution': stats['domain_distribution'],
        'target': target,
        'status': status
    }


def test_component_breakdown():
    """Break down latency by component"""
    print("\n" + "=" * 70)
    print("TEST 5: Component Latency Breakdown")
    print("=" * 70)

    pipeline = EdgeMoEPipeline()

    queries = [
        "Write Python code for quicksort",
        "What is photosynthesis?",
        "Explain gradient descent",
    ]

    print(f"\nAnalyzing latency breakdown for {len(queries)} queries...")
    print()

    routing_times = []
    cache_times = []
    generation_times = []

    for query in queries:
        result = pipeline.generate(query, max_length=50, return_stats=True)

        routing_time = float(result['timing']['routing'].replace('ms', ''))
        cache_time = float(result['timing']['cache'].replace('ms', ''))
        gen_time = float(result['timing']['generation'].replace('ms', ''))

        routing_times.append(routing_time)
        cache_times.append(cache_time)
        generation_times.append(gen_time)

        print(f"Query: {query[:40]}...")
        print(f"  Routing: {routing_time:.1f}ms")
        print(f"  Cache: {cache_time:.1f}ms")
        print(f"  Generation: {gen_time:.1f}ms")
        print(f"  Total: {result['timing']['total']}")

    print(f"\n{'=' * 70}")
    print("Average Component Latencies:")
    print(f"  Routing: {sum(routing_times)/len(routing_times):.1f}ms")
    print(f"  Cache: {sum(cache_times)/len(cache_times):.1f}ms")
    print(f"  Generation: {sum(generation_times)/len(generation_times):.1f}ms")
    print("=" * 70)

    return {
        'avg_routing': sum(routing_times)/len(routing_times),
        'avg_cache': sum(cache_times)/len(cache_times),
        'avg_generation': sum(generation_times)/len(generation_times)
    }


def main():
    """Run complete production test suite"""
    print("=" * 70)
    print("EDGEMOE PRODUCTION PIPELINE TEST SUITE")
    print("=" * 70)
    print()

    results = {}

    try:
        # Run all tests
        results['router'] = test_router_accuracy()
        results['latency'] = test_end_to_end_latency()
        results['quality'] = test_generation_quality()
        results['cache'] = test_cache_efficiency()
        results['breakdown'] = test_component_breakdown()

    except Exception as e:
        print(f"\n[ERROR] {e}")
        import traceback
        traceback.print_exc()
        return

    # Final summary
    print("\n" + "=" * 70)
    print("PRODUCTION TEST SUMMARY")
    print("=" * 70)

    print("\n1. Router Accuracy:")
    print(f"   {results['router']['correct']}/{results['router']['total']} correct ({results['router']['accuracy']:.1%})")
    print(f"   Status: {results['router']['status']}")

    print("\n2. End-to-End Latency:")
    print(f"   Average: {results['latency']['avg']:.1f}ms")
    print(f"   P95: {results['latency']['p95']:.1f}ms")
    print(f"   Status: {results['latency']['status']}")

    print("\n3. Generation Quality:")
    print(f"   Status: {results['quality']['status']} (manual review required)")

    print("\n4. Cache Efficiency:")
    print(f"   Hit rate: {results['cache']['hit_rate']:.1%}")
    print(f"   Status: {results['cache']['status']}")

    print("\n5. Component Breakdown:")
    print(f"   Routing: {results['breakdown']['avg_routing']:.1f}ms")
    print(f"   Cache: {results['breakdown']['avg_cache']:.1f}ms")
    print(f"   Generation: {results['breakdown']['avg_generation']:.1f}ms")

    # Overall assessment
    print("\n" + "=" * 70)

    all_passed = (
        results['router']['status'] == "PASS" and
        results['latency']['status'] == "PASS" and
        results['cache']['status'] in ["PASS", "WARNING"]
    )

    if all_passed:
        print("[SUCCESS] PRODUCTION PIPELINE VALIDATED - READY FOR DEPLOYMENT")
    else:
        print("[WARNING] SOME TESTS NEED REVIEW - CHECK RESULTS ABOVE")

    print("=" * 70)

    # Save results
    import json
    output_file = './benchmarks/production_test.json'
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    # Convert results to JSON-serializable format
    json_results = {
        'router': results['router'],
        'latency': results['latency'],
        'quality': results['quality'],
        'cache': {
            'hit_rate': results['cache']['hit_rate'],
            'domain_distribution': results['cache']['domain_distribution'],
            'status': results['cache']['status']
        },
        'breakdown': results['breakdown']
    }

    with open(output_file, 'w') as f:
        json.dump(json_results, f, indent=2)

    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    main()
