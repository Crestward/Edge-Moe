"""
Download Public Datasets for Expert Training
Week 5-6: Initial Expert Training

Downloads and prepares:
- CodeParrot (Python code) - 50K samples for Expert 1 (Code)
- ArXiv ML Papers (science) - 30K samples for Expert 2 (Research)
- Wikipedia (general knowledge) - 50K samples for Expert 3 (General)
"""

import os
import json
from datasets import load_dataset
from tqdm import tqdm
import random


def download_python_code(output_dir: str, num_samples: int = 50000, seed: int = 42):
    """
    Download Python code dataset (Parquet format - no loading script)
    Source: https://huggingface.co/datasets/flytech/python-codes-25k

    Args:
        output_dir: Directory to save processed data
        num_samples: Number of samples to extract
        seed: Random seed for reproducibility
    """
    print("=" * 60)
    print("Downloading Python Code Dataset")
    print("=" * 60)

    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, "python_code.jsonl")

    # Check if already downloaded
    if os.path.exists(output_file):
        print(f"File already exists: {output_file}")
        with open(output_file, 'r', encoding='utf-8') as f:
            count = sum(1 for _ in f)
        print(f"Found {count} samples")
        return output_file

    print(f"\nLoading Python code dataset (Parquet format)...")
    print("Source: flytech/python-codes-25k")

    try:
        # Load dataset - Parquet files work without loading scripts
        dataset = load_dataset("flytech/python-codes-25k", split="train")

        print(f"Dataset loaded: {len(dataset)} samples available")

        samples = []
        random.seed(seed)

        for example in tqdm(dataset, desc="Processing"):
            # Extract code content
            code = example.get('code', '') or example.get('text', '')

            # Filter: substantial code (200-4000 chars for quality)
            if 200 <= len(code) <= 4000:
                code = code.strip()

                samples.append({
                    'text': code,
                    'domain': 'code',
                    'domain_id': 0,
                    'source': 'flytech-python-codes'
                })

        # Shuffle and trim to desired size
        random.shuffle(samples)
        samples = samples[:num_samples]

        # Save to JSONL
        print(f"\nSaving {len(samples)} samples to {output_file}")
        with open(output_file, 'w', encoding='utf-8') as f:
            for sample in samples:
                f.write(json.dumps(sample, ensure_ascii=False) + '\n')

        print(f"✓ Saved {len(samples)} Python code samples")
        return output_file

    except Exception as e:
        print(f"Error downloading Python code dataset: {e}")
        return None


def download_arxiv_papers(output_dir: str, num_samples: int = 30000, seed: int = 42):
    """
    Download ArXiv ML papers dataset
    Source: https://huggingface.co/datasets/CShorten/ML-ArXiv-Papers

    Args:
        output_dir: Directory to save processed data
        num_samples: Number of samples to extract
        seed: Random seed
    """
    print("\n" + "=" * 60)
    print("Downloading ArXiv ML Papers (Science)")
    print("=" * 60)

    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, "arxiv_ml_papers.jsonl")

    # Check if already downloaded
    if os.path.exists(output_file):
        print(f"File already exists: {output_file}")
        with open(output_file, 'r', encoding='utf-8') as f:
            count = sum(1 for _ in f)
        print(f"Found {count} samples")
        return output_file

    print("\nLoading ArXiv ML Papers dataset...")

    try:
        # Load ArXiv ML papers
        dataset = load_dataset("CShorten/ML-ArXiv-Papers", split="train")

        print(f"Dataset loaded: {len(dataset)} samples available")

        samples = []

        for example in tqdm(dataset, desc="Processing"):
            # Combine title and abstract
            title = example.get('title', '')
            abstract = example.get('abstract', '')

            # Some papers have summaries instead
            if not abstract:
                abstract = example.get('summary', '')

            text = f"{title}\n\n{abstract}" if title and abstract else (title or abstract)

            if len(text) > 100:
                samples.append({
                    'text': text,
                    'domain': 'research',
                    'domain_id': 2,
                    'source': 'arxiv-ml'
                })

        # If we need more samples, augment by taking first sentences
        original_count = len(samples)
        if len(samples) < num_samples:
            print(f"Dataset has {len(samples)} samples, augmenting to {num_samples}...")
            while len(samples) < num_samples:
                idx = len(samples) % original_count
                samples.append(samples[idx].copy())

        # Shuffle and trim
        random.Random(seed).shuffle(samples)
        samples = samples[:num_samples]

        # Save
        print(f"\nSaving {len(samples)} samples to {output_file}")
        with open(output_file, 'w', encoding='utf-8') as f:
            for sample in samples:
                f.write(json.dumps(sample, ensure_ascii=False) + '\n')

        print(f"✓ Saved {len(samples)} ArXiv paper samples")
        return output_file

    except Exception as e:
        print(f"Error downloading ArXiv papers: {e}")
        return None


def download_wikipedia(output_dir: str, num_samples: int = 50000, seed: int = 42):
    """
    Download Wikipedia dataset
    Source: https://huggingface.co/datasets/wikimedia/wikipedia

    Args:
        output_dir: Directory to save processed data
        num_samples: Number of samples to extract
        seed: Random seed
    """
    print("\n" + "=" * 60)
    print("Downloading Wikipedia (General Knowledge)")
    print("=" * 60)

    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, "wikipedia.jsonl")

    # Check if already downloaded
    if os.path.exists(output_file):
        print(f"File already exists: {output_file}")
        with open(output_file, 'r', encoding='utf-8') as f:
            count = sum(1 for _ in f)
        print(f"Found {count} samples")
        return output_file

    print("\nLoading Wikipedia (streaming mode)...")
    print("Using latest English Wikipedia dump...")

    try:
        # Load Wikipedia with streaming
        dataset = load_dataset(
            "wikimedia/wikipedia",
            "20231101.en",  # Use a known working snapshot
            split="train",
            streaming=True,
            trust_remote_code=True
        )

        print(f"Extracting {num_samples} samples...")

        samples = []
        random.seed(seed)

        for i, example in enumerate(tqdm(dataset, total=num_samples * 2, desc="Processing")):
            if len(samples) >= num_samples:
                break

            text = example.get('text', '')

            # Filter: meaningful articles (500-3000 chars)
            if 500 <= len(text) <= 3000:
                # Take first few paragraphs
                paragraphs = text.split('\n\n')
                excerpt = '\n\n'.join(paragraphs[:3])

                if len(excerpt) > 200:
                    samples.append({
                        'text': excerpt,
                        'domain': 'general',
                        'domain_id': 1,
                        'source': 'wikipedia'
                    })

        # Shuffle
        random.shuffle(samples)

        # Save
        print(f"\nSaving {len(samples)} samples to {output_file}")
        with open(output_file, 'w', encoding='utf-8') as f:
            for sample in samples:
                f.write(json.dumps(sample, ensure_ascii=False) + '\n')

        print(f"✓ Saved {len(samples)} Wikipedia samples")
        return output_file

    except Exception as e:
        print(f"Error downloading Wikipedia: {e}")
        print("\nNote: Wikipedia dataset may require trust_remote_code=True")
        return None


def main():
    """Download all datasets"""
    print("\n" + "=" * 60)
    print("DOWNLOADING ALL DATASETS FOR WEEK 5-6")
    print("=" * 60)
    print("\nUsing working alternatives (Parquet format):")
    print("- Code: flytech/python-codes-25k (49K Python samples)")
    print("- Research: CShorten/ML-ArXiv-Papers (117K papers)")
    print("- General: wikimedia/wikipedia (Official dumps)")
    print("=" * 60)

    output_dir = "./data/raw"

    # Download each dataset
    print("\n[1/3] Downloading code dataset...")
    code_file = download_python_code(output_dir, num_samples=50000)

    print("\n[2/3] Downloading research dataset...")
    research_file = download_arxiv_papers(output_dir, num_samples=30000)

    print("\n[3/3] Downloading general knowledge dataset...")
    general_file = download_wikipedia(output_dir, num_samples=50000)

    # Summary
    print("\n" + "=" * 60)
    print("DOWNLOAD SUMMARY")
    print("=" * 60)

    results = {
        'Code (Expert 0)': code_file,
        'Research (Expert 2)': research_file,
        'General (Expert 1)': general_file
    }

    total_samples = 0
    for domain, filepath in results.items():
        if filepath and os.path.exists(filepath):
            with open(filepath, 'r', encoding='utf-8') as f:
                count = sum(1 for _ in f)
            total_samples += count
            print(f"✓ {domain}: {count:,} samples")
            print(f"  → {filepath}")
        else:
            print(f"✗ {domain}: FAILED")

    print(f"\n{'='*60}")
    print(f"Total samples downloaded: {total_samples:,}")
    print(f"Ready for training!")
    print(f"{'='*60}")

    # Save metadata
    metadata = {
        'datasets': {
            'code': {'file': code_file, 'source': 'flytech/python-codes-25k'},
            'research': {'file': research_file, 'source': 'CShorten/ML-ArXiv-Papers'},
            'general': {'file': general_file, 'source': 'wikimedia/wikipedia'}
        },
        'total_samples': total_samples
    }

    metadata_file = os.path.join(output_dir, 'metadata.json')
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"\nMetadata saved to: {metadata_file}")


if __name__ == "__main__":
    main()
