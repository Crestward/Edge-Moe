"""
Supplement Research Domain with Scientific C4 Samples
======================================================

Uses C4 with keyword filtering to get research-style text.
Target: 172K more samples to reach 200K total research samples.
"""

import json
from pathlib import Path
from datasets import load_dataset
from tqdm import tqdm

# Setup
DATA_DIR = Path("./data/balanced")
RESEARCH_FILE = DATA_DIR / "research_200k.jsonl"

# Scientific keywords to filter for research-style content
SCIENTIFIC_KEYWORDS = [
    'research', 'study', 'analysis', 'experiment', 'hypothesis', 'theory',
    'evidence', 'results', 'findings', 'methodology', 'data', 'conclusion',
    'abstract', 'publication', 'journal', 'scientific', 'academic', 'university',
    'professor', 'laboratory', 'observation', 'investigation', 'discovery',
    'particle', 'molecule', 'equation', 'theorem', 'algorithm', 'model',
    'statistical', 'empirical', 'correlation', 'variable', 'parameter'
]

def is_research_style(text):
    """Check if text has research/scientific characteristics"""
    text_lower = text.lower()

    # Count keyword matches
    keyword_count = sum(1 for kw in SCIENTIFIC_KEYWORDS if kw in text_lower)

    # Require at least 2 keywords for research classification
    if keyword_count >= 2:
        return True

    # Also check for academic patterns
    academic_patterns = [
        'according to',
        'suggested that',
        'demonstrated that',
        'proposed that',
        'concluded that',
        'indicated that',
        'showed that',
        'found that',
        'et al',
        'fig.',
        'table ',
        'ref.'
    ]

    pattern_count = sum(1 for p in academic_patterns if p in text_lower)
    return pattern_count >= 1

def main():
    print("=" * 80)
    print("SUPPLEMENTING RESEARCH DOMAIN FROM C4")
    print("=" * 80)

    # Load existing research samples count
    existing_count = 0
    if RESEARCH_FILE.exists():
        with open(RESEARCH_FILE, 'r', encoding='utf-8') as f:
            existing_count = sum(1 for _ in f)

    print(f"\nExisting research samples: {existing_count:,}")

    target = 200000
    needed = target - existing_count
    print(f"Target: {target:,}")
    print(f"Need: {needed:,} more samples")

    if needed <= 0:
        print("\n[OK] Already have enough research samples!")
        return

    # Stream C4 and filter for research-style content
    print("\nFiltering C4 for scientific/research content...")
    print("(This will take a while - checking ~2-3M samples)")

    dataset = load_dataset("allenai/c4", "en", split="train", streaming=True)

    new_samples = []
    checked = 0
    max_check = 3000000  # Check up to 3M samples

    for item in tqdm(dataset, desc="Filtering C4", total=max_check):
        if len(new_samples) >= needed:
            break
        if checked >= max_check:
            break

        text = item.get('text', '')

        # Filter for reasonable length
        if len(text) > 500 and len(text) < 3000:
            # Check if research-style
            if is_research_style(text):
                new_samples.append({
                    "text": text,
                    "source": "c4_scientific",
                    "domain": "research",
                    "domain_id": 2
                })

        checked += 1

    print(f"\nFound {len(new_samples):,} research-style samples from {checked:,} checked")

    if len(new_samples) > 0:
        # Append to existing research file
        print(f"\nAppending {len(new_samples):,} samples to {RESEARCH_FILE}...")
        with open(RESEARCH_FILE, 'a', encoding='utf-8') as f:
            for sample in new_samples:
                f.write(json.dumps(sample) + '\n')

        new_total = existing_count + len(new_samples)
        print(f"[OK] Research domain now has {new_total:,} samples")

        if new_total >= target * 0.8:
            print("[OK] Sufficient research data!")
        else:
            print(f"[WARNING] Still short of target ({new_total:,} vs {target:,})")
    else:
        print("\n[WARNING] No research-style samples found")
        print("Will proceed with existing data - router training may be imbalanced")

if __name__ == "__main__":
    main()
