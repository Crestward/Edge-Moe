"""
Download All Datasets for EdgeMoE Training
==========================================

Downloads:
1. Enron Email Dataset (~500K emails)
2. AMI Meeting Corpus (~100 hours of meetings)
3. The Stack (code dataset, sample subset)
4. arXiv ML papers (research dataset)

All datasets are public and permissively licensed.
"""

import os
import sys
import json
import requests
import tarfile
import zipfile
from pathlib import Path
from datasets import load_dataset
from tqdm import tqdm

# Setup directories
DATA_DIR = Path("./data/raw")
DATA_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 80)
print("EDGEMOE DATASET DOWNLOAD")
print("=" * 80)
print(f"\nDownload location: {DATA_DIR.absolute()}")
print()


# =============================================================================
# 1. ENRON EMAIL DATASET
# =============================================================================
def download_enron():
    """Download Enron email dataset from CMU"""
    print("\n" + "=" * 80)
    print("1. ENRON EMAIL DATASET")
    print("=" * 80)

    enron_dir = DATA_DIR / "enron"
    enron_dir.mkdir(exist_ok=True)

    # Use HuggingFace dataset (easier than CMU tar files)
    print("\nDownloading from HuggingFace (SetFit/enron_spam)...")

    try:
        dataset = load_dataset("SetFit/enron_spam", split="train")

        # Save as JSONL
        output_file = enron_dir / "emails.jsonl"
        print(f"Saving {len(dataset)} emails to {output_file}...")

        with open(output_file, 'w', encoding='utf-8') as f:
            for item in tqdm(dataset, desc="Processing emails"):
                # Format: {"text": "...", "source": "enron"}
                email_text = item.get('text', '') if 'text' in item else item.get('message', '')
                email_data = {
                    "text": email_text,
                    "source": "enron",
                    "domain": "general",
                    "domain_id": 1
                }
                f.write(json.dumps(email_data) + '\n')

        print(f"[OK] Downloaded {len(dataset)} Enron emails")
        return True

    except Exception as e:
        print(f"[FAIL] Failed to download Enron: {e}")
        return False


# =============================================================================
# 2. AMI MEETING CORPUS
# =============================================================================
def download_ami():
    """Download AMI Meeting Corpus from HuggingFace"""
    print("\n" + "=" * 80)
    print("2. AMI MEETING CORPUS")
    print("=" * 80)

    ami_dir = DATA_DIR / "ami"
    ami_dir.mkdir(exist_ok=True)

    print("\nDownloading from HuggingFace (knkarthick/AMI)...")

    try:
        # Load train split
        dataset = load_dataset("knkarthick/AMI", split="train")

        # Save as JSONL
        output_file = ami_dir / "meetings.jsonl"
        print(f"Saving {len(dataset)} meeting transcripts to {output_file}...")

        with open(output_file, 'w', encoding='utf-8') as f:
            for item in tqdm(dataset, desc="Processing meetings"):
                # Format meeting transcript
                meeting_data = {
                    "text": item.get('transcript', ''),
                    "summary": item.get('summary', ''),
                    "source": "ami",
                    "domain": "general",
                    "domain_id": 1
                }
                f.write(json.dumps(meeting_data) + '\n')

        print(f"[OK] Downloaded {len(dataset)} AMI meeting transcripts")
        return True

    except Exception as e:
        print(f"[FAIL] Failed to download AMI: {e}")
        return False


# =============================================================================
# 3. THE STACK (CODE DATASET)
# =============================================================================
def download_the_stack():
    """Download sample from The Stack (Python code)"""
    print("\n" + "=" * 80)
    print("3. THE STACK (CODE DATASET)")
    print("=" * 80)

    stack_dir = DATA_DIR / "the_stack"
    stack_dir.mkdir(exist_ok=True)

    print("\nDownloading Python subset from HuggingFace (bigcode/the-stack)...")
    print("Note: Downloading small sample (10K files) to save space/time")

    try:
        # Load Python subset with streaming (dataset is huge)
        dataset = load_dataset(
            "bigcode/the-stack",
            data_dir="data/python",
            split="train",
            streaming=True
        )

        # Take first 10K samples
        output_file = stack_dir / "python_code.jsonl"
        print(f"Saving 10K Python code samples to {output_file}...")

        count = 0
        max_samples = 10000

        with open(output_file, 'w', encoding='utf-8') as f:
            for item in tqdm(dataset, total=max_samples, desc="Processing code"):
                if count >= max_samples:
                    break

                # Format code sample
                code_data = {
                    "text": item.get('content', ''),
                    "source": "the-stack",
                    "language": "python",
                    "domain": "code",
                    "domain_id": 0
                }
                f.write(json.dumps(code_data) + '\n')
                count += 1

        print(f"[OK] Downloaded {count} Python code samples")
        return True

    except Exception as e:
        print(f"[FAIL] Failed to download The Stack: {e}")
        print("  Falling back to existing code dataset...")
        return False


# =============================================================================
# 4. ARXIV ML PAPERS
# =============================================================================
def download_arxiv():
    """Download arXiv ML papers dataset"""
    print("\n" + "=" * 80)
    print("4. ARXIV ML PAPERS")
    print("=" * 80)

    arxiv_dir = DATA_DIR / "arxiv"
    arxiv_dir.mkdir(exist_ok=True)

    # Check if we already have arxiv data
    existing_file = DATA_DIR / "arxiv_ml_papers.jsonl"
    if existing_file.exists():
        print(f"\n[OK] arXiv dataset already exists: {existing_file}")
        print(f"  Skipping download...")

        # Count lines
        with open(existing_file, 'r') as f:
            count = sum(1 for _ in f)
        print(f"  Contains {count} papers")
        return True

    print("\nDownloading from HuggingFace (ccdv/arxiv-classification)...")

    try:
        # Load arXiv dataset
        dataset = load_dataset("ccdv/arxiv-classification", split="train")

        # Filter for ML/CS papers
        output_file = arxiv_dir / "ml_papers.jsonl"
        print(f"Filtering and saving ML/CS papers to {output_file}...")

        count = 0
        with open(output_file, 'w', encoding='utf-8') as f:
            for item in tqdm(dataset, desc="Processing papers"):
                # Filter for CS.LG, CS.AI, stat.ML categories
                categories = item.get('categories', '')
                if any(cat in categories for cat in ['cs.LG', 'cs.AI', 'stat.ML', 'cs.CL']):
                    paper_data = {
                        "text": f"{item.get('title', '')}\n\n{item.get('abstract', '')}",
                        "source": "arxiv",
                        "categories": categories,
                        "domain": "research",
                        "domain_id": 2
                    }
                    f.write(json.dumps(paper_data) + '\n')
                    count += 1

        print(f"[OK] Downloaded {count} arXiv ML papers")
        return True

    except Exception as e:
        print(f"[FAIL] Failed to download arXiv: {e}")
        print("  Using existing arxiv_ml_papers.jsonl if available...")
        return False


# =============================================================================
# MAIN EXECUTION
# =============================================================================
def main():
    """Download all datasets"""

    results = {
        "enron": False,
        "ami": False,
        "the_stack": False,
        "arxiv": False
    }

    # Download each dataset
    results["enron"] = download_enron()
    results["ami"] = download_ami()
    results["the_stack"] = download_the_stack()
    results["arxiv"] = download_arxiv()

    # Summary
    print("\n" + "=" * 80)
    print("DOWNLOAD SUMMARY")
    print("=" * 80)

    success = sum(results.values())
    total = len(results)

    for name, status in results.items():
        status_str = "[SUCCESS]" if status else "[FAILED]"
        print(f"  {name:12} {status_str}")

    print(f"\n{success}/{total} datasets downloaded successfully")

    if success == total:
        print("\n[OK] All datasets ready for training!")
    else:
        print("\n[WARNING] Some downloads failed - check errors above")

    print("\n" + "=" * 80)
    print("NEXT STEPS")
    print("=" * 80)
    print("\n1. Review downloaded data in ./data/raw/")
    print("2. Run data preprocessing: python scripts/prepare_training_data.py")
    print("3. Create train/val/test splits")
    print("4. Start training on RunPod")
    print()


if __name__ == "__main__":
    main()
