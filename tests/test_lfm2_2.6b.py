#!/usr/bin/env python3
"""
Test LFM2-2.6B Base Model Quality

Purpose: Evaluate if LFM2-2.6B can produce GPT-3.5 quality responses
without LoRA fine-tuning, to determine if it's viable for mobile deployment.

Tests:
1. Response quality across 3 domains (code, general, research)
2. Model size analysis (fp32, fp16, int4)
3. Inference speed
4. Comparison with current LoRA experts

Usage:
    python test_lfm2_2.6b.py
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import time
import sys
import os

# Add src to path
sys.path.insert(0, os.path.dirname(__file__))


def calculate_model_size(model):
    """Calculate model size in MB"""
    param_count = sum(p.numel() for p in model.parameters())

    # Size calculations
    fp32_size = param_count * 4 / (1024**2)  # 4 bytes per param
    fp16_size = param_count * 2 / (1024**2)  # 2 bytes per param
    int8_size = param_count * 1 / (1024**2)  # 1 byte per param
    int4_size = param_count * 0.5 / (1024**2) * 1.3  # 0.5 bytes + 30% overhead

    return {
        'params': param_count,
        'fp32_mb': fp32_size,
        'fp16_mb': fp16_size,
        'int8_mb': int8_size,
        'int4_mb': int4_size
    }


def test_base_model():
    """Test LFM2-2.6B base model"""

    print("=" * 70)
    print("TESTING LFM2-2.6B BASE MODEL")
    print("=" * 70)

    # Load model
    print("\n1. Loading LFM2-2.6B model...")
    print("   (This may take 1-2 minutes on first run)")

    # Determine device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"   Using device: {device}")

    try:
        model = AutoModelForCausalLM.from_pretrained(
            "LiquidAI/LFM2-2.6B",
            torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
            device_map={"": device},  # Explicitly map to single device
            trust_remote_code=True,
            low_cpu_mem_usage=True
        )
        model.eval()

        tokenizer = AutoTokenizer.from_pretrained("LiquidAI/LFM2-2.6B")
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        print(f"   ✅ Model loaded successfully on {device}")

    except Exception as e:
        print(f"   ❌ Error loading model: {e}")
        print("\n   Possible fixes:")
        print("   1. Install transformers: pip install transformers>=4.55.0")
        print("   2. Check HuggingFace access: huggingface-cli login")
        return

    # Model size analysis
    print("\n2. Model Size Analysis")
    sizes = calculate_model_size(model)

    print(f"   Parameters: {sizes['params']:,} ({sizes['params']/1e9:.2f}B)")
    print(f"\n   Storage Requirements:")
    print(f"   - FP32 (original):  {sizes['fp32_mb']:,.0f} MB ({sizes['fp32_mb']/1024:.2f} GB)")
    print(f"   - FP16 (current):   {sizes['fp16_mb']:,.0f} MB ({sizes['fp16_mb']/1024:.2f} GB)")
    print(f"   - INT8 (quantized): {sizes['int8_mb']:,.0f} MB ({sizes['int8_mb']/1024:.2f} GB)")
    print(f"   - INT4 (mobile):    {sizes['int4_mb']:,.0f} MB ({sizes['int4_mb']/1024:.2f} GB)")

    # Budget check
    budget_mb = 1000
    if sizes['int4_mb'] <= budget_mb:
        print(f"\n   ✅ FITS BUDGET: {sizes['int4_mb']:.0f}MB < {budget_mb}MB")
        print(f"      Room for router + LoRAs: {budget_mb - sizes['int4_mb']:.0f}MB")
    else:
        print(f"\n   ❌ OVER BUDGET: {sizes['int4_mb']:.0f}MB > {budget_mb}MB")
        print(f"      Need to reduce by: {sizes['int4_mb'] - budget_mb:.0f}MB")

    # Test queries across domains
    print("\n3. Quality Testing (3 domains)")
    print("=" * 70)

    test_cases = [
        {
            'domain': 'code',
            'query': 'Write a Python function to reverse a string',
            'emoji': '💻'
        },
        {
            'domain': 'general',
            'query': 'Who invented the telephone?',
            'emoji': '📚'
        },
        {
            'domain': 'research',
            'query': 'Explain the attention mechanism in transformers',
            'emoji': '🔬'
        }
    ]

    results = []

    for i, test in enumerate(test_cases, 1):
        print(f"\n{test['emoji']} Test {i}/{len(test_cases)}: {test['domain'].upper()}")
        print(f"Query: \"{test['query']}\"")
        print("-" * 70)

        # Generate response
        start_time = time.time()

        inputs = tokenizer(
            test['query'],
            return_tensors='pt',
            truncation=True,
            max_length=256
        ).to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=150,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                repetition_penalty=1.2,
                no_repeat_ngram_size=3,
                pad_token_id=tokenizer.eos_token_id
            )

        response = tokenizer.decode(outputs[0], skip_special_tokens=True)

        # Remove prompt from response
        if response.startswith(test['query']):
            response = response[len(test['query']):].strip()

        latency = time.time() - start_time

        # Display response
        print(f"Response:\n{response}\n")
        print(f"Latency: {latency*1000:.0f}ms ({latency:.2f}s)")

        # Quality assessment prompt
        print("\n📊 Quality Assessment:")
        print("   Rate this response (1-5):")
        print("   1 = Terrible (nonsense, repetitive)")
        print("   2 = Poor (partially relevant)")
        print("   3 = Acceptable (correct but basic)")
        print("   4 = Good (detailed, accurate)")
        print("   5 = Excellent (GPT-3.5 quality)")

        try:
            rating_input = input("\n   Your rating (1-5) or Enter to skip: ").strip()
            if rating_input:
                rating = int(rating_input)
            else:
                rating = None
        except (ValueError, KeyboardInterrupt):
            rating = None
            print()

        results.append({
            'domain': test['domain'],
            'query': test['query'],
            'response': response,
            'latency': latency,
            'rating': rating
        })

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY & RECOMMENDATIONS")
    print("=" * 70)

    # Model specs
    print("\n📏 Model Specifications:")
    print(f"   Model: LFM2-2.6B")
    print(f"   Parameters: {sizes['params']/1e9:.2f}B")
    print(f"   Mobile Size (INT4): {sizes['int4_mb']:.0f}MB")

    # Performance
    avg_latency = sum(r['latency'] for r in results) / len(results)
    print(f"\n⚡ Performance:")
    print(f"   Average Latency: {avg_latency*1000:.0f}ms ({avg_latency:.2f}s)")
    print(f"   Tokens Generated: ~150 per query")
    print(f"   Tokens/Second: ~{150/avg_latency:.1f}")

    # Quality ratings
    ratings = [r['rating'] for r in results if r['rating'] is not None]
    if ratings:
        avg_rating = sum(ratings) / len(ratings)
        print(f"\n⭐ Quality Ratings:")
        for r in results:
            if r['rating']:
                print(f"   {r['domain'].capitalize()}: {r['rating']}/5")
        print(f"   Average: {avg_rating:.1f}/5")

        # Recommendation based on ratings
        print(f"\n💡 Recommendation:")
        if avg_rating >= 4.0:
            print(f"   ✅ EXCELLENT - Use LFM2-2.6B for mobile!")
            print(f"      Quality matches GPT-3.5 level")
            print(f"      Proceed with LoRA training on this base")
        elif avg_rating >= 3.0:
            print(f"   🟡 ACCEPTABLE - LFM2-2.6B is viable")
            print(f"      Quality is decent but not GPT-3.5")
            print(f"      Consider: LoRA training may improve further")
            print(f"      Alternative: Try Gemma 3n 2B for better quality")
        else:
            print(f"   ❌ POOR - Replace LFM2-2.6B")
            print(f"      Quality too low for production")
            print(f"      Recommend: Switch to Gemma 3n 2B or Phi-3 mini")
    else:
        print(f"\n⚠️  No ratings provided - manual assessment needed")

    # Budget analysis
    print(f"\n💰 Mobile Budget Analysis (<1GB target):")

    if sizes['int4_mb'] <= 1000:
        remaining = 1000 - sizes['int4_mb']
        print(f"   Base Model (INT4):  {sizes['int4_mb']:.0f}MB")
        print(f"   Remaining Budget:   {remaining:.0f}MB")
        print(f"   ")
        print(f"   Can fit:")
        print(f"   - Router (DistilBERT): ~250MB")
        print(f"   - 3x LoRA adapters:    ~42MB (rank 64)")
        print(f"   ────────────────────────────────")
        total = sizes['int4_mb'] + 250 + 42
        print(f"   Total:                 ~{total:.0f}MB")

        if total <= 1000:
            print(f"\n   ✅ FITS: {total:.0f}MB < 1000MB ({1000-total:.0f}MB spare)")
        else:
            print(f"\n   ❌ OVER: {total:.0f}MB > 1000MB ({total-1000:.0f}MB over)")
            print(f"      Solutions:")
            print(f"      - Use smaller router (MobileBERT: 100MB)")
            print(f"      - Reduce LoRA rank (64→32: saves 21MB)")

    # Next steps
    print(f"\n🚀 Next Steps:")
    print(f"\n   IF quality is good (avg ≥4.0):")
    print(f"   1. Retrain router on better data → 85-90% accuracy")
    print(f"   2. Train LoRA adapters on LFM2-2.6B base")
    print(f"   3. Quantize to INT4 using MLC LLM")
    print(f"   4. Deploy to Android")
    print(f"   Timeline: 1-2 weeks | Cost: ~$18")
    print(f"\n   IF quality is poor (avg <3.0):")
    print(f"   1. Test Gemma 3n 2B instead (run: test_gemma_3n.py)")
    print(f"   2. Compare quality difference")
    print(f"   3. Choose best model for mobile")
    print(f"   Timeline: +1 day testing | Same cost")

    # Save results
    print(f"\n💾 Saving results to test_lfm2_results.txt...")
    with open('test_lfm2_results.txt', 'w', encoding='utf-8') as f:
        f.write("LFM2-2.6B Base Model Test Results\n")
        f.write("=" * 70 + "\n\n")

        f.write(f"Model Size:\n")
        f.write(f"  Parameters: {sizes['params']:,}\n")
        f.write(f"  INT4 (mobile): {sizes['int4_mb']:.0f}MB\n\n")

        f.write(f"Performance:\n")
        f.write(f"  Avg Latency: {avg_latency*1000:.0f}ms\n")
        f.write(f"  Tokens/sec: ~{150/avg_latency:.1f}\n\n")

        f.write("Test Results:\n")
        for r in results:
            f.write(f"\n{r['domain'].upper()}:\n")
            f.write(f"  Query: {r['query']}\n")
            f.write(f"  Response: {r['response'][:200]}...\n")
            f.write(f"  Latency: {r['latency']*1000:.0f}ms\n")
            if r['rating']:
                f.write(f"  Rating: {r['rating']}/5\n")

        if ratings:
            f.write(f"\nAverage Rating: {sum(ratings)/len(ratings):.1f}/5\n")

    print(f"   ✅ Results saved")

    print("\n" + "=" * 70)
    print("TEST COMPLETE")
    print("=" * 70)


def main():
    """Main entry point"""
    try:
        test_base_model()
    except KeyboardInterrupt:
        print("\n\n⚠️  Test interrupted by user")
    except Exception as e:
        print(f"\n❌ Error during test: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
