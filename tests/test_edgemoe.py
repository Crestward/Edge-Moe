"""
Test EdgeMoE Pipeline with Trained Models
==========================================

Tests the complete system:
- Router routing accuracy
- Expert loading and generation
- Cache performance
- End-to-end latency
"""

import sys
import os

# Ensure src is in path
sys.path.insert(0, os.path.dirname(__file__))

from src.inference.edgemoe_pipeline import EdgeMoEPipeline

def main():
    print("=" * 80)
    print("EDGEMOE SYSTEM TEST")
    print("=" * 80)

    # Initialize pipeline with local checkpoint paths
    # Adjust these paths to where you downloaded your models
    pipeline = EdgeMoEPipeline(
        router_path="./checkpoints/router_balanced",  # or wherever you saved it
        expert_dir="./checkpoints",  # folder containing expert_code, expert_general, expert_research
        base_model_name="LiquidAI/LFM2-1.2B",
        cache_capacity=2,
        device="cuda" if __import__('torch').cuda.is_available() else "cpu"
    )

    # Test queries for each domain
    test_cases = [
        {
            'domain': 'code',
            'query': 'Write a Python function to reverse a string',
            'expected_expert': 0
        },
        {
            'domain': 'general',
            'query': 'Who was Albert Einstein and what did he discover?',
            'expected_expert': 1
        },
        {
            'domain': 'research',
            'query': 'Explain the attention mechanism in transformer neural networks',
            'expected_expert': 2
        },
        {
            'domain': 'code',
            'query': 'Implement a binary search algorithm in Python',
            'expected_expert': 0
        },
        {
            'domain': 'general',
            'query': 'What is the capital of France?',
            'expected_expert': 1
        },
        {
            'domain': 'research',
            'query': 'Describe the process of photosynthesis in plants',
            'expected_expert': 2
        }
    ]

    print("\n" + "=" * 80)
    print("RUNNING TEST QUERIES")
    print("=" * 80)

    correct_routings = 0

    for i, test in enumerate(test_cases, 1):
        print(f"\n{'=' * 80}")
        print(f"TEST {i}/{len(test_cases)}")
        print(f"{'=' * 80}")
        print(f"Expected Domain: {test['domain']}")
        print(f"Query: {test['query']}")
        print("-" * 80)

        # Generate with stats
        result = pipeline.generate(
            test['query'],
            max_length=100,
            temperature=0.7,
            return_stats=True
        )

        # Check if routing is correct
        routing_correct = result['expert_id'] == test['expected_expert']
        if routing_correct:
            correct_routings += 1
            status = "✅ CORRECT"
        else:
            status = "❌ WRONG"

        print(f"\nRouted to: {result['domain']} (Expert {result['expert_id']}) {status}")
        print(f"Confidence scores:")
        for domain, conf in result['confidence'].items():
            marker = "👉" if domain == result['domain'] else "  "
            print(f"  {marker} {domain}: {conf}")

        print(f"\nGenerated Response:")
        print(f"{result['text'][:300]}...")

        print(f"\nPerformance:")
        print(f"  Total time: {result['timing']['total']}")
        print(f"  - Routing: {result['timing']['routing']}")
        print(f"  - Cache load: {result['timing']['cache']}")
        print(f"  - Generation: {result['timing']['generation']}")
        print(f"  Cache hit: {'✅ YES' if result['cache_hit'] else '❌ NO'}")

    # Summary statistics
    print("\n" + "=" * 80)
    print("TEST SUMMARY")
    print("=" * 80)

    routing_accuracy = (correct_routings / len(test_cases)) * 100
    print(f"\nRouting Accuracy: {correct_routings}/{len(test_cases)} ({routing_accuracy:.1f}%)")

    stats = pipeline.get_statistics()
    print(f"\nTotal Queries: {stats['total_queries']}")
    print(f"Domain Distribution:")
    for domain, count in stats['domain_distribution'].items():
        print(f"  - {domain}: {count}")

    print(f"\nAverage Latency: {stats['avg_latency_ms']:.1f}ms")
    print(f"Cache Hit Rate: {stats['cache_hit_rate']:.1%}")

    cache_stats = stats['cache_stats']
    print(f"\nCache Performance:")
    print(f"  Hits: {cache_stats['hits']}")
    print(f"  Misses: {cache_stats['misses']}")
    print(f"  Evictions: {cache_stats['evictions']}")
    print(f"  Hit Rate: {cache_stats['hit_rate']:.1%}")
    print(f"  Avg Load Time: {cache_stats['avg_load_time_ms']:.1f}ms")

    print("\n" + "=" * 80)
    print("✅ TEST COMPLETE!")
    print("=" * 80)

    # Performance evaluation
    print("\n" + "=" * 80)
    print("PERFORMANCE EVALUATION")
    print("=" * 80)

    if routing_accuracy >= 80:
        print(f"✅ Routing: EXCELLENT ({routing_accuracy:.1f}% >= 80%)")
    elif routing_accuracy >= 60:
        print(f"⚠️  Routing: GOOD ({routing_accuracy:.1f}% >= 60%)")
    else:
        print(f"❌ Routing: NEEDS IMPROVEMENT ({routing_accuracy:.1f}% < 60%)")

    if stats['cache_hit_rate'] >= 0.50:
        print(f"✅ Cache: EXCELLENT ({stats['cache_hit_rate']:.1%} >= 50%)")
    elif stats['cache_hit_rate'] >= 0.33:
        print(f"⚠️  Cache: GOOD ({stats['cache_hit_rate']:.1%} >= 33%)")
    else:
        print(f"❌ Cache: NEEDS IMPROVEMENT ({stats['cache_hit_rate']:.1%} < 33%)")

    if stats['avg_latency_ms'] <= 2000:
        print(f"✅ Latency: EXCELLENT ({stats['avg_latency_ms']:.1f}ms <= 2000ms)")
    elif stats['avg_latency_ms'] <= 5000:
        print(f"⚠️  Latency: ACCEPTABLE ({stats['avg_latency_ms']:.1f}ms <= 5000ms)")
    else:
        print(f"❌ Latency: SLOW ({stats['avg_latency_ms']:.1f}ms > 5000ms)")

    print()


if __name__ == "__main__":
    main()
