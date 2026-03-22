"""
Consolidate Multi-line JSON Objects
===================================

The files currently have JSON objects split across multiple lines.
This script consolidates them back into proper JSONL format (one object per line).
"""

import json
from pathlib import Path
from tqdm import tqdm

DATA_DIR = Path("./data/balanced")

files_to_fix = [
    "code_200k.jsonl",
    "general_200k.jsonl",
    "research_200k.jsonl"
]

print("=" * 80)
print("CONSOLIDATING MULTI-LINE JSON TO JSONL")
print("=" * 80)

for filename in files_to_fix:
    filepath = DATA_DIR / filename
    if not filepath.exists():
        print(f"\n[SKIP] {filename} - does not exist")
        continue

    print(f"\n[FIX] {filename}")

    # Read and consolidate
    print(f"  Reading and parsing...")
    objects = []
    current_lines = []
    brace_count = 0

    with open(filepath, 'r', encoding='utf-8') as f:
        for line in tqdm(f, desc="  Reading", unit=" lines"):
            current_lines.append(line.rstrip('\n\r'))

            # Count braces to determine if we have a complete object
            for char in line:
                if char == '{':
                    brace_count += 1
                elif char == '}':
                    brace_count -= 1

            # Complete object when brace count returns to 0
            if brace_count == 0 and current_lines:
                # Try to parse the accumulated lines as JSON
                json_str = ''.join(current_lines)
                try:
                    obj = json.loads(json_str)
                    objects.append(obj)
                    current_lines = []
                except json.JSONDecodeError:
                    # Not a complete object yet, keep accumulating
                    pass

    print(f"  Parsed {len(objects):,} objects")

    if len(objects) == 0:
        print(f"  [ERROR] No objects found!")
        continue

    # Write as proper JSONL
    print(f"  Writing JSONL...")
    temp_file = filepath.with_suffix('.jsonl.tmp')
    with open(temp_file, 'w', encoding='utf-8') as f:
        for obj in tqdm(objects, desc="  Writing", unit=" obj"):
            f.write(json.dumps(obj) + '\n')

    # Replace original
    import shutil
    shutil.move(str(temp_file), str(filepath))

    print(f"  [OK] {len(objects):,} objects written")

print("\n" + "=" * 80)
print("DONE")
print("=" * 80)
