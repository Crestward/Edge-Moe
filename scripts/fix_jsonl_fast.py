"""
Fast JSONL Fix
==============

Much faster approach using string split on the literal \\n pattern.
"""

import json
from pathlib import Path

DATA_DIR = Path("./data/balanced")

files_to_fix = [
    "code_200k.jsonl",
    "general_200k.jsonl",
    "research_200k.jsonl"
]

print("=" * 80)
print("FAST JSONL FIX")
print("=" * 80)

for filename in files_to_fix:
    filepath = DATA_DIR / filename
    if not filepath.exists():
        print(f"\n[SKIP] {filename} - does not exist")
        continue

    print(f"\n[FIX] {filename}")

    # Read file
    print(f"  Reading...")
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()

    print(f"  Size: {len(content):,} bytes")

    # Split on }\\n{ pattern (literal backslash-n)
    # The file has: }\\n{  where \\n is literally backslash followed by 'n'
    # In Python string: this is the 2-char sequence '\\n' (len=2)
    print(f"  Splitting on record boundaries...")

    # Split approach: find all occurrences of }\\n{ and split there
    # But we need to preserve the } and { characters
    parts = content.split('}\\n{')

    print(f"  Found {len(parts):,} parts")

    if len(parts) <= 1:
        print(f"  [ERROR] No splits found - checking alternative patterns")
        # Try other patterns
        if '}\\r\\n{' in content:
            parts = content.split('}\\r\\n{')
            print(f"  Found {len(parts):,} parts with \\r\\n pattern")
        else:
            print(f"  [ERROR] No recognizable pattern found")
            continue

    # Reconstruct JSON objects
    objects = []
    for i, part in enumerate(parts):
        # Add back the braces (except for first and last)
        if i == 0:
            json_str = part + '}'
        elif i == len(parts) - 1:
            json_str = '{' + part
        else:
            json_str = '{' + part + '}'

        # Try to parse
        try:
            obj = json.loads(json_str)
            objects.append(obj)
        except json.JSONDecodeError as e:
            print(f"  [WARNING] Failed to parse object {i}: {e}")
            # Try to see what went wrong
            if len(json_str) < 200:
                print(f"    Content: {json_str[:200]}")

    print(f"  Parsed {len(objects):,} JSON objects")

    if len(objects) == 0:
        print(f"  [ERROR] No objects parsed!")
        continue

    # Write as proper JSONL
    output_file = filepath
    print(f"  Writing to {output_file}...")
    with open(output_file, 'w', encoding='utf-8') as f:
        for obj in objects:
            f.write(json.dumps(obj) + '\n')

    # Verify
    print(f"  Verifying...")
    with open(output_file, 'r', encoding='utf-8') as f:
        line_count = sum(1 for _ in f)

    print(f"  [OK] {line_count:,} lines written")

print("\n" + "=" * 80)
print("DONE")
print("=" * 80)
