"""
Create Train/Val/Test Splits
Week 5-6: Initial Expert Training

Splits each domain dataset into:
- Train: 70%
- Validation: 15%
- Test: 15%
"""

import os
import json
import random
from pathlib import Path


def load_jsonl(filepath):
    """Load JSONL file"""
    samples = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            samples.append(json.loads(line))
    return samples


def save_jsonl(samples, filepath):
    """Save to JSONL file"""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False) + '\n')


def create_splits(input_file, output_dir, domain_name, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=42):
    """
    Create train/val/test splits for a domain.

    Args:
        input_file: Path to input JSONL file
        output_dir: Directory to save splits
        domain_name: Name of domain (code, research, general)
        train_ratio: Ratio for training set (default: 0.7)
        val_ratio: Ratio for validation set (default: 0.15)
        test_ratio: Ratio for test set (default: 0.15)
        seed: Random seed for reproducibility
    """
    print(f"\n{'='*60}")
    print(f"Creating splits for: {domain_name}")
    print(f"{'='*60}")

    # Load data
    print(f"Loading data from: {input_file}")
    samples = load_jsonl(input_file)
    total = len(samples)
    print(f"Total samples: {total:,}")

    # Shuffle with fixed seed
    random.seed(seed)
    random.shuffle(samples)

    # Calculate split sizes
    train_size = int(total * train_ratio)
    val_size = int(total * val_ratio)
    test_size = total - train_size - val_size  # Remaining goes to test

    # Split data
    train_data = samples[:train_size]
    val_data = samples[train_size:train_size + val_size]
    test_data = samples[train_size + val_size:]

    print(f"\nSplit sizes:")
    print(f"  Train: {len(train_data):,} ({len(train_data)/total*100:.1f}%)")
    print(f"  Val:   {len(val_data):,} ({len(val_data)/total*100:.1f}%)")
    print(f"  Test:  {len(test_data):,} ({len(test_data)/total*100:.1f}%)")

    # Save splits
    domain_dir = os.path.join(output_dir, domain_name)

    train_file = os.path.join(domain_dir, 'train.jsonl')
    val_file = os.path.join(domain_dir, 'val.jsonl')
    test_file = os.path.join(domain_dir, 'test.jsonl')

    print(f"\nSaving splits to: {domain_dir}")
    save_jsonl(train_data, train_file)
    save_jsonl(val_data, val_file)
    save_jsonl(test_data, test_file)

    print(f"  ✓ Train: {train_file}")
    print(f"  ✓ Val:   {val_file}")
    print(f"  ✓ Test:  {test_file}")

    # Save metadata
    metadata = {
        'domain': domain_name,
        'total_samples': total,
        'train_samples': len(train_data),
        'val_samples': len(val_data),
        'test_samples': len(test_data),
        'train_ratio': train_ratio,
        'val_ratio': val_ratio,
        'test_ratio': test_ratio,
        'seed': seed,
        'source_file': input_file
    }

    metadata_file = os.path.join(domain_dir, 'metadata.json')
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"  ✓ Metadata: {metadata_file}")

    return metadata


def main():
    """Create splits for all domains"""
    print("\n" + "="*60)
    print("CREATING TRAIN/VAL/TEST SPLITS")
    print("Split ratios: 70% train / 15% val / 15% test")
    print("="*60)

    # Paths
    raw_dir = "./data/raw"
    processed_dir = "./data/processed"

    # Domain configurations
    domains = [
        {
            'name': 'code',
            'input_file': os.path.join(raw_dir, 'python_code.jsonl'),
            'description': 'Python Code (Expert 0)'
        },
        {
            'name': 'general',
            'input_file': os.path.join(raw_dir, 'wikipedia.jsonl'),
            'description': 'General Knowledge (Expert 1)'
        },
        {
            'name': 'research',
            'input_file': os.path.join(raw_dir, 'arxiv_ml_papers.jsonl'),
            'description': 'Research Papers (Expert 2)'
        }
    ]

    # Create splits for each domain
    all_metadata = {}

    for domain in domains:
        print(f"\n[Processing: {domain['description']}]")

        if not os.path.exists(domain['input_file']):
            print(f"  ✗ File not found: {domain['input_file']}")
            continue

        metadata = create_splits(
            input_file=domain['input_file'],
            output_dir=processed_dir,
            domain_name=domain['name'],
            train_ratio=0.7,
            val_ratio=0.15,
            test_ratio=0.15,
            seed=42
        )

        all_metadata[domain['name']] = metadata

    # Summary
    print("\n" + "="*60)
    print("SPLIT SUMMARY")
    print("="*60)

    total_train = sum(m['train_samples'] for m in all_metadata.values())
    total_val = sum(m['val_samples'] for m in all_metadata.values())
    total_test = sum(m['test_samples'] for m in all_metadata.values())
    total_all = total_train + total_val + total_test

    print(f"\nDomain breakdown:")
    for domain_name, metadata in all_metadata.items():
        print(f"\n{domain_name.capitalize()}:")
        print(f"  Train: {metadata['train_samples']:,}")
        print(f"  Val:   {metadata['val_samples']:,}")
        print(f"  Test:  {metadata['test_samples']:,}")
        print(f"  Total: {metadata['total_samples']:,}")

    print(f"\n{'='*60}")
    print(f"Overall totals:")
    print(f"  Train: {total_train:,} samples")
    print(f"  Val:   {total_val:,} samples")
    print(f"  Test:  {total_test:,} samples")
    print(f"  Total: {total_all:,} samples")
    print(f"{'='*60}")

    # Save combined metadata
    combined_metadata_file = os.path.join(processed_dir, 'splits_metadata.json')
    with open(combined_metadata_file, 'w') as f:
        json.dump({
            'domains': all_metadata,
            'totals': {
                'train': total_train,
                'val': total_val,
                'test': total_test,
                'total': total_all
            }
        }, f, indent=2)

    print(f"\nCombined metadata saved to: {combined_metadata_file}")
    print(f"\n✓ All splits created successfully!")
    print(f"Ready for LoRA training!")


if __name__ == "__main__":
    main()
