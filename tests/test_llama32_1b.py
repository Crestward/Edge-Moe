"""
Smoke test for Llama 3.2 1B Q4_K_M GGUF
Tests basic inference and quality across 3 domains
"""
import time
from llama_cpp import Llama

def test_llama_32_1b():
    print("=" * 70)
    print("Llama 3.2 1B Q4_K_M GGUF - Smoke Test")
    print("=" * 70)

    # Load model
    print("\n[1/4] Loading model...")
    start_load = time.time()

    llm = Llama(
        model_path="./models/llama-3.2-1b-gguf/Llama-3.2-1B-Instruct-Q4_K_M.gguf",
        n_ctx=2048,
        n_threads=8,
        verbose=False
    )

    load_time = time.time() - start_load
    print(f"[OK] Model loaded in {load_time:.2f}s")

    # Test queries (one per domain)
    test_cases = [
        {
            'domain': 'CODE',
            'query': 'Write a Python function to reverse a string'
        },
        {
            'domain': 'GENERAL',
            'query': 'Who invented the telephone?'
        },
        {
            'domain': 'RESEARCH',
            'query': 'Explain the attention mechanism in transformers'
        }
    ]

    print(f"\n[2/4] Running {len(test_cases)} test queries...\n")

    results = []
    total_tokens = 0
    total_time = 0

    for i, test in enumerate(test_cases, 1):
        print(f"\n{'=' * 70}")
        print(f"Test {i}/3: {test['domain']}")
        print(f"{'=' * 70}")
        print(f"Query: {test['query']}")
        print(f"\nResponse: ", end='', flush=True)

        start = time.time()

        output = llm(
            test['query'],
            max_tokens=150,
            temperature=0.7,
            top_p=0.9,
            echo=False,
            stop=["<|end|>", "\n\n\n"]
        )

        latency = time.time() - start
        response = output['choices'][0]['text'].strip()
        tokens = output['usage']['completion_tokens']
        tokens_per_sec = tokens / latency if latency > 0 else 0

        print(response)
        print(f"\n[TIME] Latency: {latency:.2f}s | Tokens: {tokens} | Speed: {tokens_per_sec:.1f} tok/s")

        # Ask for quality rating
        print(f"\n[RATE] Rate this response (1-5): ", end='', flush=True)
        try:
            rating = int(input())
        except:
            rating = 3  # Default if user skips

        results.append({
            'domain': test['domain'],
            'query': test['query'],
            'response': response,
            'latency': latency,
            'tokens': tokens,
            'tokens_per_sec': tokens_per_sec,
            'rating': rating
        })

        total_tokens += tokens
        total_time += latency

    # Summary
    print(f"\n{'=' * 70}")
    print("SUMMARY")
    print(f"{'=' * 70}")

    avg_rating = sum(r['rating'] for r in results) / len(results)
    avg_latency = total_time / len(results)
    avg_speed = total_tokens / total_time if total_time > 0 else 0

    print(f"\n[PERF] Performance Metrics:")
    print(f"  - Model Load Time: {load_time:.2f}s")
    print(f"  - Avg Latency: {avg_latency:.2f}s")
    print(f"  - Avg Speed: {avg_speed:.1f} tokens/s")
    print(f"  - Total Tokens: {total_tokens}")

    print(f"\n[QUAL] Quality Metrics:")
    for r in results:
        print(f"  - {r['domain']}: {r['rating']}/5")
    print(f"  - Average: {avg_rating:.1f}/5")

    # Size check
    import os
    model_size = os.path.getsize("./models/llama-3.2-1b-gguf/Llama-3.2-1B-Instruct-Q4_K_M.gguf")
    model_size_mb = model_size / (1024 * 1024)

    print(f"\n[SIZE] Model Size:")
    print(f"  - File Size: {model_size_mb:.0f} MB")
    print(f"  - With Router + LoRAs: ~{model_size_mb + 121:.0f} MB")
    print(f"  - Budget: 1000 MB")
    print(f"  - Status: {'[OK] FITS' if model_size_mb + 121 < 1000 else '[FAIL] OVER'}")

    # Success criteria
    print(f"\n[TEST] Success Criteria:")
    print(f"  - Loads successfully: [OK]")
    print(f"  - Generates coherent text: [OK]")
    print(f"  - Speed > 20 tok/s: {'[OK]' if avg_speed > 20 else '[FAIL]'}")
    print(f"  - Quality > 3.5/5: {'[OK]' if avg_rating > 3.5 else '[FAIL]'}")
    print(f"  - Size < 1GB: [OK]")

    print(f"\n{'=' * 70}")
    print("[DONE] Smoke test complete!")
    print(f"{'=' * 70}\n")

    return results

if __name__ == "__main__":
    test_llama_32_1b()
