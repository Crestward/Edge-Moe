"""
Properly Fix JSONL Files
========================

The files are single-line JSON arrays instead of JSONL.
This script properly parses and rewrites as JSONL (one JSON object per line).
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
print("FIXING JSONL FILES")
print("=" * 80)

for filename in files_to_fix:
    filepath = DATA_DIR / filename
    if not filepath.exists():
        print(f"\n[SKIP] {filename} - does not exist")
        continue

    print(f"\n[FIX] {filename}")

    # Read and parse JSON objects
    print(f"  Reading file...")
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()

    print(f"  File size: {len(content):,} bytes")

    # Try to find JSON objects
    # The format is: {"..."}\\n{"..."}\\n...
    # We need to split on }\\n{ pattern
    print(f"  Splitting into JSON objects...")

    # Split by the literal \\n (backslash-n) that appears between records
    # First, we need to be careful - \\n might appear in text content too
    # Better approach: parse character by character to find complete JSON objects

    objects = []
    current_obj = ""
    brace_count = 0
    in_string = False
    escape_next = False

    for char in tqdm(content, desc="  Parsing", unit="char"):
        current_obj += char

        if escape_next:
            escape_next = False
            continue

        if char == '\\':
            escape_next = True
            continue

        if char == '"' and not escape_next:
            in_string = not in_string

        if not in_string:
            if char == '{':
                brace_count += 1
            elif char == '}':
                brace_count -= 1

                # Complete object found
                if brace_count == 0 and current_obj.strip():
                    try:
                        obj = json.loads(current_obj.strip())
                        objects.append(obj)
                        current_obj = ""
                    except json.JSONDecodeError:
                        # Keep accumulating
                        pass

    print(f"  Found {len(objects):,} JSON objects")

    if len(objects) == 0:
        print(f"  [ERROR] No objects found!")
        continue

    # Write as proper JSONL
    temp_file = filepath.with_suffix('.fixed2')
    print(f"  Writing to {temp_file.name}...")
    with open(temp_file, 'w', encoding='utf-8') as f:
        for obj in tqdm(objects, desc="  Writing", unit="obj"):
            f.write(json.dumps(obj) + '\n')

    # Verify
    with open(temp_file, 'r', encoding='utf-8') as f:
        line_count = sum(1 for _ in f)

    print(f"  Verification: {line_count:,} lines")

    if line_count == len(objects):
        import shutil
        shutil.move(str(temp_file), str(filepath))
        print(f"  [OK] Fixed! Now has {line_count:,} lines")
    else:
        print(f"  [ERROR] Line count mismatch")
        temp_file.unlink()

print("\n" + "=" * 80)
print("DONE")
print("=" * 80)
