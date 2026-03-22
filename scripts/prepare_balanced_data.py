"""
Prepare Balanced Training Data
==============================

Takes downloaded raw data and creates balanced train/val/test splits:
- Exactly 200K samples per domain
- 70/15/15 split (140K train, 30K val, 30K test per domain)
- Total: 420K train, 90K val, 90K test
"""

import json
import random
from pathlib import Path
from collections import defaultdict

# Setup
RAW_DIR = Path("./data/balanced")
OUTPUT_DIR = Path("./data/final")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Targets
TARGET_PER_DOMAIN = 200000
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

print("=" * 80)
print("BALANCED DATA PREPARATION")
print("=" * 80)
print(f"Target: {TARGET_PER_DOMAIN:,} per domain")
print(f"Split: {TRAIN_RATIO:.0%} train / {VAL_RATIO:.0%} val / {TEST_RATIO:.0%} test")
print()


def load_domain_samples(domain_file):
    """Load all samples from a domain file"""
    samples = []
    with open(domain_file, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                data = json.loads(line)
                samples.append(data)
            except:
                continue
    return samples


def balance_samples(samples, target):
    """Balance samples to exact target count"""
    if len(samples) >= target:
        # Randomly sample if we have more than target
        return random.sample(samples, target)
    else:
        # Repeat samples if we have less than target
        repeats = target // len(samples)
        remainder = target % len(samples)
        balanced = samples * repeats + random.sample(samples, remainder)
        random.shuffle(balanced)
        return balanced


def split_samples(samples, train_ratio, val_ratio, test_ratio):
    """Split samples into train/val/test"""
    n = len(samples)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)

    return {
        'train': samples[:train_end],
        'val': samples[train_end:val_end],
        'test': samples[val_end:]
    }


def main():
    """Prepare balanced datasets"""

    # Load raw data
    print("=" * 80)
    print("LOADING RAW DATA")
    print("=" * 80)

    domains = {
        'code': RAW_DIR / "code_200k.jsonl",
        'general': RAW_DIR / "general_200k.jsonl",
        'research': RAW_DIR / "research_200k.jsonl"
    }

    domain_samples = {}
    for domain_name, filepath in domains.items():
        if filepath.exists():
            print(f"\n{domain_name.upper()}:")
            samples = load_domain_samples(filepath)
            print(f"  Loaded: {len(samples):,} samples")

            # Balance to target
            balanced = balance_samples(samples, TARGET_PER_DOMAIN)
            print(f"  Balanced: {len(balanced):,} samples")

            domain_samples[domain_name] = balanced
        else:
            print(f"\n{domain_name.upper()}: [MISSING] {filepath}")
            domain_samples[domain_name] = []

    # Create splits
    print("\n" + "=" * 80)
    print("CREATING SPLITS")
    print("=" * 80)

    all_splits = defaultdict(list)

    for domain_name, samples in domain_samples.items():
        if not samples:
            continue

        splits = split_samples(samples, TRAIN_RATIO, VAL_RATIO, TEST_RATIO)

        print(f"\n{domain_name.upper()}:")
        print(f"  Train: {len(splits['train']):,}")
        print(f"  Val:   {len(splits['val']):,}")
        print(f"  Test:  {len(splits['test']):,}")

        # Add to combined splits
        for split_name, split_data in splits.items():
            all_splits[split_name].extend(split_data)

    # Shuffle combined splits
    print("\n" + "=" * 80)
    print("SHUFFLING AND SAVING")
    print("=" * 80)

    for split_name, samples in all_splits.items():
        random.shuffle(samples)

        output_file = OUTPUT_DIR / f"{split_name}_balanced.jsonl"
        print(f"\n{split_name.upper()}: {len(samples):,} samples")
        print(f"  Saving to: {output_file}")

        with open(output_file, 'w', encoding='utf-8') as f:
            for sample in samples:
                f.write(json.dumps(sample) + '\n')

        # Print domain distribution
        from collections import Counter
        dist = Counter(s['domain_id'] for s in samples)
        print(f"  Distribution:")
        for domain_id in sorted(dist.keys()):
            domain_names = {0: 'code', 1: 'general', 2: 'research'}
            print(f"    {domain_names[domain_id]:10} {dist[domain_id]:6,} ({dist[domain_id]/len(samples)*100:.1f}%)")

    # Final summary
    print("\n" + "=" * 80)
    print("PREPARATION COMPLETE")
    print("=" * 80)

    total = sum(len(samples) for samples in all_splits.values())
    print(f"\nTotal samples: {total:,}")
    print(f"  Train: {len(all_splits['train']):,} ({len(all_splits['train'])/total*100:.1f}%)")
    print(f"  Val:   {len(all_splits['val']):,} ({len(all_splits['val'])/total*100:.1f}%)")
    print(f"  Test:  {len(all_splits['test']):,} ({len(all_splits['test'])/total*100:.1f}%)")

    print("\n" + "=" * 80)
    print("NEXT STEPS")
    print("=" * 80)
    print("\n1. Verify data quality: check a few samples from each split")
    print("2. Compress for upload: tar -czf balanced_data.tar.gz data/final/")
    print("3. Upload to RunPod: scp balanced_data.tar.gz runpod:/workspace/")
    print("4. Train router: python train_router_runpod.py --data_dir /workspace/data/final/")
    print()


if __name__ == "__main__":
    # Set random seed for reproducibility
    random.seed(42)
    main()
