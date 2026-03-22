"""
Fix Newlines in Downloaded Data Files
=====================================

The download scripts wrote literal \\n instead of actual newlines.
This script fixes the files by replacing literal \\n with actual newlines.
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
print("FIXING NEWLINES IN DATA FILES")
print("=" * 80)

for filename in files_to_fix:
    filepath = DATA_DIR / filename
    if not filepath.exists():
        print(f"\n[SKIP] {filename} - does not exist")
        continue

    print(f"\n[FIX] {filename}")
    print(f"  Reading file...")

    # Read the entire file as one line
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()

    print(f"  Original size: {len(content):,} chars")

    # Replace literal \n with actual newlines
    # The file has: }\\n{  (literal backslash-n)
    # We want: }\n{  (actual newline)
    fixed_content = content.replace('\\n', '\n')

    print(f"  Fixed size: {len(fixed_content):,} chars")

    # Write back with actual newlines
    temp_file = filepath.with_suffix('.fixed')
    print(f"  Writing to temp file...")
    with open(temp_file, 'w', encoding='utf-8') as f:
        f.write(fixed_content)

    # Verify the fix by counting lines
    with open(temp_file, 'r', encoding='utf-8') as f:
        line_count = sum(1 for _ in f)

    print(f"  Verification: {line_count:,} lines")

    if line_count > 0:
        # Replace original with fixed
        import shutil
        shutil.move(str(temp_file), str(filepath))
        print(f"  [OK] Fixed!")
    else:
        print(f"  [ERROR] Fix failed - 0 lines")
        temp_file.unlink()

print("\n" + "=" * 80)
print("DONE")
print("=" * 80)
