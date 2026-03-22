"""
Download Balanced Datasets for Router Retraining
================================================

Target: 600K total samples (200K per domain)
- Code: 200K samples (questions, snippets, instructions)
- General: 200K samples (emails, wikipedia, conversations)
- Research: 200K samples (papers, scientific text)

Uses only non-gated HuggingFace datasets.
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
print("BALANCED DATASET DOWNLOAD - 600K SAMPLES")
print("=" * 80)
print(f"Target: 200K per domain (code, general, research)")
print(f"Output: {DATA_DIR.absolute()}")
print()


# =============================================================================
# CODE DOMAIN - 200K samples
# =============================================================================
def download_code_data():
    """Download 200K code samples from multiple sources"""
    print("\n" + "=" * 80)
    print("CODE DOMAIN - Target: 200K samples")
    print("=" * 80)

    code_file = DATA_DIR / "code_200k.jsonl"
    samples = []

    print("\n1. CodeSearchNet (Python)...")
    try:
        dataset = load_dataset("code_search_net", "python", split="train", streaming=True)
        count = 0
        for item in tqdm(dataset, desc="CodeSearchNet", total=100000):
            if count >= 100000:
                break
            samples.append({
                "text": f"{item['func_documentation_string']}\n\n{item['func_code_string']}",
                "source": "code_search_net",
                "domain": "code",
                "domain_id": 0
            })
            count += 1
        print(f"   Collected {count} samples")
    except Exception as e:
        print(f"   [FAIL] {e}")

    print("\n2. CodeParrot (GitHub code)...")
    try:
        dataset = load_dataset("codeparrot/github-code", "Python", split="train", streaming=True)
        count = 0
        for item in tqdm(dataset, desc="CodeParrot", total=50000):
            if count >= 50000:
                break
            code = item.get('code', '')
            if len(code) > 100 and len(code) < 2000:  # Filter reasonable sizes
                samples.append({
                    "text": code,
                    "source": "codeparrot",
                    "domain": "code",
                    "domain_id": 0
                })
                count += 1
        print(f"   Collected {count} samples")
    except Exception as e:
        print(f"   [FAIL] {e}")

    print("\n3. Stack Overflow (Q&A)...")
    try:
        dataset = load_dataset("pacovaldez/stackoverflow-questions", split="train")
        count = 0
        for item in tqdm(list(dataset)[:50000], desc="StackOverflow"):
            samples.append({
                "text": f"{item.get('title', '')}\n\n{item.get('body', '')}",
                "source": "stackoverflow",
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
    """Download 200K general samples from multiple sources"""
    print("\n" + "=" * 80)
    print("GENERAL DOMAIN - Target: 200K samples")
    print("=" * 80)

    general_file = DATA_DIR / "general_200k.jsonl"
    samples = []

    print("\n1. Enron Emails...")
    try:
        dataset = load_dataset("SetFit/enron_spam", split="train")
        for item in tqdm(dataset, desc="Enron"):
            samples.append({
                "text": item.get('text', ''),
                "source": "enron",
                "domain": "general",
                "domain_id": 1
            })
        print(f"   Collected {len(dataset)} samples")
    except Exception as e:
        print(f"   [FAIL] {e}")

    print("\n2. Wikipedia (sample)...")
    try:
        dataset = load_dataset("wikipedia", "20220301.en", split="train", streaming=True)
        count = 0
        for item in tqdm(dataset, desc="Wikipedia", total=80000):
            if count >= 80000:
                break
            text = item.get('text', '')
            if len(text) > 200 and len(text) < 3000:  # Filter reasonable articles
                samples.append({
                    "text": text,
                    "source": "wikipedia",
                    "domain": "general",
                    "domain_id": 1
                })
                count += 1
        print(f"   Collected {count} samples")
    except Exception as e:
        print(f"   [FAIL] {e}")

    print("\n3. DailyDialog (conversations)...")
    try:
        dataset = load_dataset("daily_dialog", split="train")
        for item in tqdm(dataset, desc="DailyDialog"):
            dialog = " ".join(item.get('dialog', []))
            samples.append({
                "text": dialog,
                "source": "daily_dialog",
                "domain": "general",
                "domain_id": 1
            })
        print(f"   Collected {len(dataset)} samples")
    except Exception as e:
        print(f"   [FAIL] {e}")

    print("\n4. OpenWebText (general text)...")
    try:
        dataset = load_dataset("stas/openwebtext-10k", split="train")
        for item in tqdm(list(dataset)[:50000], desc="OpenWebText"):
            text = item.get('text', '')
            if len(text) > 200 and len(text) < 2000:
                samples.append({
                    "text": text,
                    "source": "openwebtext",
                    "domain": "general",
                    "domain_id": 1
                })
        print(f"   Collected samples")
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

    print("\n1. arXiv (ML papers)...")
    try:
        dataset = load_dataset("ccdv/arxiv-classification", split="train")
        count = 0
        for item in tqdm(dataset, desc="arXiv"):
            categories = item.get('categories', '')
            # Filter for CS/ML categories
            if any(cat in categories for cat in ['cs.LG', 'cs.AI', 'stat.ML', 'cs.CL', 'cs.CV', 'cs.NE']):
                samples.append({
                    "text": f"{item.get('title', '')}\n\n{item.get('abstract', '')}",
                    "source": "arxiv",
                    "domain": "research",
                    "domain_id": 2
                })
                count += 1
                if count >= 100000:
                    break
        print(f"   Collected {count} samples")
    except Exception as e:
        print(f"   [FAIL] {e}")

    print("\n2. PubMed Abstracts...")
    try:
        dataset = load_dataset("pubmed", split="train", streaming=True)
        count = 0
        for item in tqdm(dataset, desc="PubMed", total=50000):
            if count >= 50000:
                break
            abstract = item.get('MedlineCitation', {}).get('Article', {}).get('Abstract', {}).get('AbstractText', [''])
            if abstract and len(abstract) > 0:
                samples.append({
                    "text": " ".join(abstract) if isinstance(abstract, list) else abstract,
                    "source": "pubmed",
                    "domain": "research",
                    "domain_id": 2
                })
                count += 1
        print(f"   Collected {count} samples")
    except Exception as e:
        print(f"   [FAIL] {e}")

    print("\n3. Scientific Papers...")
    try:
        dataset = load_dataset("scientific_papers", "arxiv", split="train", streaming=True)
        count = 0
        for item in tqdm(dataset, desc="Scientific Papers", total=50000):
            if count >= 50000:
                break
            samples.append({
                "text": item.get('abstract', ''),
                "source": "scientific_papers",
                "domain": "research",
                "domain_id": 2
            })
            count += 1
        print(f"   Collected {count} samples")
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
    print("This will take 30-60 minutes depending on connection speed.\n")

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
    print("\n1. Create train/val/test splits")
    print("2. Balance domains to exactly 200K each")
    print("3. Upload to RunPod")
    print("4. Retrain router on balanced data")
    print()


if __name__ == "__main__":
    main()
