"""
Download Balanced Datasets for Router Retraining (V2)
=======================================================

Fixed version using only confirmed working, non-deprecated datasets:
- codeparrot/codeparrot-clean (code)
- allenai/c4 (general text)
- ccdv/arxiv-classification + alternatives (research)

Target: 600K total samples (200K per domain)
"""

import os
import json
from pathlib import Path
from datasets import load_dataset
from tqdm import tqdm
import random

# Setup
DATA_DIR = Path("./data/balanced")
DATA_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 80)
print("BALANCED DATASET DOWNLOAD V2 - 600K SAMPLES")
print("=" * 80)
print(f"Target: 200K per domain (code, general, research)")
print(f"Output: {DATA_DIR.absolute()}")
print()


# =============================================================================
# CODE DOMAIN - 200K samples
# =============================================================================
def download_code_data():
    """Download 200K code samples from codeparrot-clean"""
    print("\n" + "=" * 80)
    print("CODE DOMAIN - Target: 200K samples")
    print("=" * 80)

    code_file = DATA_DIR / "code_200k.jsonl"
    samples = []

    print("\n1. CodeParrot Clean (Python code)...")
    try:
        dataset = load_dataset("codeparrot/codeparrot-clean", split="train", streaming=True)
        count = 0
        target = 200000

        for item in tqdm(dataset, desc="CodeParrot", total=target):
            if count >= target:
                break

            code = item.get('content', '')
            # Filter for reasonable code sizes
            if len(code) > 100 and len(code) < 4000:
                samples.append({
                    "text": code,
                    "source": "codeparrot-clean",
                    "domain": "code",
                    "domain_id": 0
                })
                count += 1

        print(f"   Collected {count} samples")
    except Exception as e:
        print(f"   [FAIL] {e}")

    # Save all code samples
    print(f"\n[SAVE] Writing {len(samples)} code samples...")
    with open(code_file, 'w', encoding='utf-8') as f:
        for sample in samples:
            f.write(json.dumps(sample) + '\n')

    print(f"[OK] Code domain: {len(samples)} samples saved")
    return len(samples)


# =============================================================================
# GENERAL DOMAIN - 200K samples
# =============================================================================
def download_general_data():
    """Download 200K general samples from C4"""
    print("\n" + "=" * 80)
    print("GENERAL DOMAIN - Target: 200K samples")
    print("=" * 80)

    general_file = DATA_DIR / "general_200k.jsonl"
    samples = []

    print("\n1. C4 (Common Crawl)...")
    try:
        dataset = load_dataset("allenai/c4", "en", split="train", streaming=True)
        count = 0
        target = 200000

        for item in tqdm(dataset, desc="C4", total=target):
            if count >= target:
                break

            text = item.get('text', '')
            # Filter for reasonable text lengths
            if len(text) > 200 and len(text) < 3000:
                samples.append({
                    "text": text,
                    "source": "c4",
                    "domain": "general",
                    "domain_id": 1
                })
                count += 1

        print(f"   Collected {count} samples")
    except Exception as e:
        print(f"   [FAIL] {e}")

    # Save all general samples
    print(f"\n[SAVE] Writing {len(samples)} general samples...")
    with open(general_file, 'w', encoding='utf-8') as f:
        for sample in samples:
            f.write(json.dumps(sample) + '\n')

    print(f"[OK] General domain: {len(samples)} samples saved")
    return len(samples)


# =============================================================================
# RESEARCH DOMAIN - 200K samples
# =============================================================================
def download_research_data():
    """Download 200K research samples from multiple sources"""
    print("\n" + "=" * 80)
    print("RESEARCH DOMAIN - Target: 200K samples")
    print("=" * 80)

    research_file = DATA_DIR / "research_200k.jsonl"
    samples = []

    print("\n1. arXiv Classification Dataset (all papers)...")
    try:
        dataset = load_dataset("ccdv/arxiv-classification", split="train")

        for item in tqdm(dataset, desc="arXiv"):
            text = item.get('text', '')
            # Take first 2000 chars as abstract approximation
            if len(text) > 500:
                abstract = text[:2000] if len(text) > 2000 else text
                samples.append({
                    "text": abstract,
                    "source": "arxiv",
                    "domain": "research",
                    "domain_id": 2
                })

        print(f"   Collected {len(samples)} samples")
    except Exception as e:
        print(f"   [FAIL] {e}")

    # Try additional research sources to reach 200K
    if len(samples) < 200000:
        print(f"\n2. Need {200000 - len(samples)} more samples...")
        print("   Trying additional sources...")

        # Try pubmed abstracts
        try:
            print("   2a. PubMed Central (open access)...")
            dataset = load_dataset("pubmed_central", split="train", streaming=True)
            count = 0
            target = min(200000 - len(samples), 100000)

            for item in tqdm(dataset, desc="PubMed", total=target):
                if count >= target:
                    break

                text = item.get('text', '')
                if len(text) > 500 and len(text) < 3000:
                    samples.append({
                        "text": text,
                        "source": "pubmed",
                        "domain": "research",
                        "domain_id": 2
                    })
                    count += 1

            print(f"   Collected {count} more samples")
        except Exception as e:
            print(f"   [FAIL] {e}")

    # If still short, use S2ORC
    if len(samples) < 200000:
        print(f"\n3. Need {200000 - len(samples)} more samples...")
        try:
            print("   3a. S2ORC (Semantic Scholar)...")
            dataset = load_dataset("allenai/s2orc", split="train", streaming=True)
            count = 0
            target = 200000 - len(samples)

            for item in tqdm(dataset, desc="S2ORC", total=target):
                if count >= target:
                    break

                abstract = item.get('abstract', '')
                if len(abstract) > 200:
                    samples.append({
                        "text": abstract,
                        "source": "s2orc",
                        "domain": "research",
                        "domain_id": 2
                    })
                    count += 1

            print(f"   Collected {count} more samples")
        except Exception as e:
            print(f"   [FAIL] {e}")

    # Save all research samples
    print(f"\n[SAVE] Writing {len(samples)} research samples...")
    with open(research_file, 'w', encoding='utf-8') as f:
        for sample in samples:
            f.write(json.dumps(sample) + '\n')

    print(f"[OK] Research domain: {len(samples)} samples saved")
    return len(samples)


# =============================================================================
# MAIN
# =============================================================================
def main():
    """Download all balanced datasets"""

    print("\nStarting balanced dataset download...")
    print("This will take 1-2 hours depending on connection speed.\n")

    counts = {}

    # Download each domain
    counts['code'] = download_code_data()
    counts['general'] = download_general_data()
    counts['research'] = download_research_data()

    # Summary
    print("\n" + "=" * 80)
    print("DOWNLOAD COMPLETE")
    print("=" * 80)

    total = sum(counts.values())
    print(f"\nDomain breakdown:")
    for domain, count in counts.items():
        pct = (count / total * 100) if total > 0 else 0
        target = 200000
        status = "[OK]" if count >= target * 0.8 else "[LOW]"
        print(f"  {domain:10} {count:7,} samples ({pct:5.1f}%) {status}")

    print(f"\nTotal: {total:,} samples")
    print(f"Target: 600,000 samples")

    if total >= 480000:  # 80% of target
        print("\n[OK] Sufficient data collected!")
    else:
        print(f"\n[WARNING] Only {total:,} samples - may need more data")

    print("\n" + "=" * 80)
    print("NEXT STEPS")
    print("=" * 80)
    print("\n1. Run: python scripts/prepare_balanced_data.py")
    print("2. Upload to RunPod: scp data/final/*.jsonl runpod:/workspace/data/")
    print("3. Train router: python runpod/train_router_runpod.py --data_dir /workspace/data/")
    print()


if __name__ == "__main__":
    random.seed(42)
    main()
