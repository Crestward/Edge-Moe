"""
Validate Expert Domain Specialization
Week 5-6 Task: Verify >15% accuracy delta between best/worst domains

Tests each expert on samples from all 3 domains to confirm specialization
"""

import torch
import json
import os
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from tqdm import tqdm
import random

def load_test_samples(data_dir, domain, n_samples=100):
    """Load test samples from a domain"""
    filepath = os.path.join(data_dir, domain, 'test.jsonl')
    samples = []

    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            samples.append(json.loads(line))

    # Random sample
    if len(samples) > n_samples:
        samples = random.sample(samples, n_samples)

    return samples

def compute_perplexity(model, tokenizer, text, device):
    """Compute perplexity for a text sample"""
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(device)

    with torch.no_grad():
        outputs = model(**inputs, labels=inputs["input_ids"])
        loss = outputs.loss

    perplexity = torch.exp(loss).item()
    return perplexity

def evaluate_expert_on_domain(expert_path, base_model_name, domain_samples, tokenizer, device):
    """Evaluate an expert on samples from one domain"""
    print(f"  Loading expert from {expert_path}...")

    # Load base model
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.bfloat16,
        device_map=device,
        trust_remote_code=True
    )

    # Load LoRA adapter
    model = PeftModel.from_pretrained(base_model, expert_path)
    model.eval()

    perplexities = []

    for sample in tqdm(domain_samples, desc=f"  Evaluating", leave=False):
        ppl = compute_perplexity(model, tokenizer, sample['text'], device)
        perplexities.append(ppl)

    avg_ppl = sum(perplexities) / len(perplexities)

    # Clean up
    del model, base_model
    torch.cuda.empty_cache()

    return avg_ppl

def main():
    # Configuration
    data_dir = './data/processed'
    expert_dir = './runpod/experts/experts'
    base_model = "LiquidAI/LFM2-1.2B"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    n_samples = 50  # Test on 50 samples per domain

    print("=" * 70)
    print("EXPERT DOMAIN SPECIALIZATION VALIDATION")
    print("=" * 70)
    print(f"Device: {device}")
    print(f"Samples per domain: {n_samples}")
    print(f"Base model: {base_model}")
    print()

    # Load tokenizer
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load test samples
    print("\nLoading test samples...")
    domains = ['code', 'general', 'research']
    test_data = {}
    for domain in domains:
        test_data[domain] = load_test_samples(data_dir, domain, n_samples)
        print(f"  {domain}: {len(test_data[domain])} samples")

    # Evaluate each expert on all domains
    experts = [
        ('Expert 0 (Code)', os.path.join(expert_dir, 'expert_0_code')),
        ('Expert 1 (General)', os.path.join(expert_dir, 'expert_1_general')),
        ('Expert 2 (Research)', os.path.join(expert_dir, 'expert_2_research'))
    ]

    results = {}

    for expert_name, expert_path in experts:
        print(f"\n{'=' * 70}")
        print(f"Testing {expert_name}")
        print("=" * 70)

        expert_results = {}

        for domain in domains:
            print(f"\nEvaluating on {domain} domain...")
            avg_ppl = evaluate_expert_on_domain(
                expert_path, base_model, test_data[domain], tokenizer, device
            )
            expert_results[domain] = avg_ppl
            print(f"  Average Perplexity: {avg_ppl:.2f}")

        results[expert_name] = expert_results

    # Analyze specialization
    print(f"\n{'=' * 70}")
    print("SPECIALIZATION ANALYSIS")
    print("=" * 70)

    print("\nPerplexity Matrix (Lower = Better):")
    print(f"{'Expert':<20} {'Code':>10} {'General':>10} {'Research':>10} {'Best Domain':<15}")
    print("-" * 70)

    for expert_name, perplexities in results.items():
        best_domain = min(perplexities, key=perplexities.get)
        worst_domain = max(perplexities, key=perplexities.get)

        print(f"{expert_name:<20} {perplexities['code']:>10.2f} {perplexities['general']:>10.2f} "
              f"{perplexities['research']:>10.2f} {best_domain:<15}")

    print("\n" + "=" * 70)
    print("SPECIALIZATION DELTA (% improvement on best vs worst domain)")
    print("=" * 70)

    all_passed = True

    for expert_name, perplexities in results.items():
        best_ppl = min(perplexities.values())
        worst_ppl = max(perplexities.values())

        # Calculate percentage improvement
        delta_pct = ((worst_ppl - best_ppl) / worst_ppl) * 100

        best_domain = min(perplexities, key=perplexities.get)
        worst_domain = max(perplexities, key=perplexities.get)

        passed = delta_pct >= 15.0
        status = "PASS" if passed else "FAIL"

        print(f"\n{expert_name}:")
        print(f"  Best:  {best_domain} (ppl={best_ppl:.2f})")
        print(f"  Worst: {worst_domain} (ppl={worst_ppl:.2f})")
        print(f"  Delta: {delta_pct:.1f}% {'✓' if passed else '✗'} ({status} - target >15%)")

        if not passed:
            all_passed = False

    print("\n" + "=" * 70)
    if all_passed:
        print("✓ ALL EXPERTS SHOW STRONG DOMAIN SPECIALIZATION (>15% delta)")
    else:
        print("✗ Some experts need more training or domain separation")
    print("=" * 70)

    # Save results
    output_file = './benchmarks/expert_specialization.json'
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    with open(output_file, 'w') as f:
        json.dump({
            'perplexities': results,
            'validation': {
                expert: {
                    'delta_pct': ((max(ppls.values()) - min(ppls.values())) / max(ppls.values())) * 100,
                    'passed': ((max(ppls.values()) - min(ppls.values())) / max(ppls.values())) * 100 >= 15.0
                }
                for expert, ppls in results.items()
            }
        }, f, indent=2)

    print(f"\nResults saved to: {output_file}")

if __name__ == "__main__":
    main()
