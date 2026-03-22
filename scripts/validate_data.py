"""
Data Validation Script
Checks data quality and shows random samples from each domain
"""

import json
import os
import random
from collections import defaultdict

def load_jsonl(filepath):
    """Load JSONL file"""
    samples = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            samples.append(json.loads(line))
    return samples

def validate_sample(sample, domain):
    """Validate a single sample"""
    issues = []

    if 'text' not in sample:
        issues.append("Missing 'text' field")
        return issues

    text = sample['text']

    # Check if empty
    if not text or not text.strip():
        issues.append("Empty text")

    # Check minimum length
    if len(text) < 10:
        issues.append(f"Too short ({len(text)} chars)")

    # Check maximum length (flag extremely long)
    if len(text) > 50000:
        issues.append(f"Extremely long ({len(text)} chars)")

    # Domain-specific checks
    if domain == 'code':
        # Should contain some code-like patterns
        if not any(kw in text.lower() for kw in ['def ', 'class ', 'import ', 'function', 'return', '{']):
            issues.append("No code keywords found")

    elif domain == 'research':
        # Should be somewhat technical
        if len(text.split()) < 20:
            issues.append("Too short for research paper")

    return issues

def analyze_domain(domain_name, data_dir):
    """Analyze one domain's data"""
    print("\n" + "=" * 70)
    print(f"DOMAIN: {domain_name.upper()}")
    print("=" * 70)

    stats = {
        'train': 0, 'val': 0, 'test': 0,
        'total': 0,
        'issues': defaultdict(int),
        'lengths': []
    }

    for split in ['train', 'val', 'test']:
        filepath = os.path.join(data_dir, domain_name, f'{split}.jsonl')

        if not os.path.exists(filepath):
            print(f"✗ {split}.jsonl not found!")
            continue

        samples = load_jsonl(filepath)
        stats[split] = len(samples)
        stats['total'] += len(samples)

        # Check for issues
        for sample in samples:
            issues = validate_sample(sample, domain_name)
            for issue in issues:
                stats['issues'][issue] += 1

            if 'text' in sample:
                stats['lengths'].append(len(sample['text']))

    # Print statistics
    print(f"\nStatistics:")
    print(f"  Train:  {stats['train']:,} samples")
    print(f"  Val:    {stats['val']:,} samples")
    print(f"  Test:   {stats['test']:,} samples")
    print(f"  Total:  {stats['total']:,} samples")

    if stats['lengths']:
        avg_len = sum(stats['lengths']) / len(stats['lengths'])
        min_len = min(stats['lengths'])
        max_len = max(stats['lengths'])
        print(f"\nText Length:")
        print(f"  Average: {avg_len:.0f} chars")
        print(f"  Min:     {min_len:,} chars")
        print(f"  Max:     {max_len:,} chars")

    # Print issues
    if stats['issues']:
        print(f"\nIssues Found:")
        for issue, count in sorted(stats['issues'].items(), key=lambda x: -x[1]):
            print(f"  {issue}: {count:,} samples")
    else:
        print(f"\nNo issues found!")

    # Random samples
    print(f"\nRandom Samples (3 examples):")
    train_file = os.path.join(data_dir, domain_name, 'train.jsonl')
    if os.path.exists(train_file):
        all_samples = load_jsonl(train_file)
        samples = random.sample(all_samples, min(3, len(all_samples)))

        for i, sample in enumerate(samples, 1):
            text = sample.get('text', '')
            # Show first 300 chars, remove non-ASCII for Windows console
            preview = text[:300] + ('...' if len(text) > 300 else '')
            # Replace non-ASCII characters
            preview = preview.encode('ascii', errors='replace').decode('ascii')
            print(f"\n  Sample {i} ({len(text)} chars):")
            print(f"  {'-' * 66}")
            # Indent each line
            for line in preview.split('\n')[:10]:  # Max 10 lines
                print(f"  {line}")
            if len(text.split('\n')) > 10:
                print(f"  ... ({len(text.split('\n'))} total lines)")

    return stats

def main():
    data_dir = './data/processed'

    print("=" * 70)
    print("DATA VALIDATION REPORT")
    print("=" * 70)
    print(f"Data directory: {data_dir}")

    if not os.path.exists(data_dir):
        print(f"\n✗ Error: {data_dir} not found!")
        return

    # Analyze each domain
    domains = ['code', 'general', 'research']
    all_stats = {}

    for domain in domains:
        domain_dir = os.path.join(data_dir, domain)
        if os.path.exists(domain_dir):
            all_stats[domain] = analyze_domain(domain, data_dir)
        else:
            print(f"\n✗ {domain} directory not found!")

    # Overall summary
    print("\n" + "=" * 70)
    print("OVERALL SUMMARY")
    print("=" * 70)

    total_samples = sum(stats['total'] for stats in all_stats.values())
    total_train = sum(stats['train'] for stats in all_stats.values())
    total_val = sum(stats['val'] for stats in all_stats.values())
    total_test = sum(stats['test'] for stats in all_stats.values())

    print(f"\nTotal Dataset:")
    print(f"  Train:  {total_train:,} samples ({total_train/total_samples*100:.1f}%)")
    print(f"  Val:    {total_val:,} samples ({total_val/total_samples*100:.1f}%)")
    print(f"  Test:   {total_test:,} samples ({total_test/total_samples*100:.1f}%)")
    print(f"  Total:  {total_samples:,} samples")

    print(f"\nBreakdown by Domain:")
    for domain, stats in all_stats.items():
        pct = stats['total'] / total_samples * 100
        print(f"  {domain.capitalize():10} {stats['total']:6,} samples ({pct:4.1f}%)")

    # Quality check
    total_issues = sum(sum(stats['issues'].values()) for stats in all_stats.values())
    issue_rate = total_issues / total_samples * 100 if total_samples > 0 else 0

    print(f"\nQuality Score:")
    if issue_rate < 1:
        print(f"  Excellent! Only {issue_rate:.2f}% samples with issues")
    elif issue_rate < 5:
        print(f"  Good! {issue_rate:.2f}% samples with minor issues")
    else:
        print(f"  WARNING! {issue_rate:.2f}% samples with issues")

    print("\n" + "=" * 70)
    print("Validation complete!")
    print("=" * 70)

if __name__ == "__main__":
    main()
