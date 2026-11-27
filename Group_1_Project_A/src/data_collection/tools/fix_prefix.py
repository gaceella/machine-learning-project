"""
Fix a wrong member number in audio file names, e.g. S13_1_R01.wav -> S11_1_R01.wav

Usage (dry run, changes nothing):
    python fix_prefix.py "path/to/Member11/recordings" S13 S11
Apply:
    python fix_prefix.py "path/to/Member11/recordings" S13 S11 --apply

BACK UP THE FOLDER FIRST.
"""
import sys
from pathlib import Path

args = [a for a in sys.argv[1:] if not a.startswith("--")]
if len(args) != 3:
    sys.exit(__doc__)
folder, old, new = Path(args[0]), args[1].upper(), args[2].upper()
apply = "--apply" in sys.argv

files = [f for f in sorted(folder.iterdir()) if f.is_file() and f.name.upper().startswith(old + "_")]
print(f"{len(files)} files start with {old}_\n")
for f in files:
    target = f.with_name(new + f.name[len(old):])
    if target.exists():
        print(f"SKIP (target exists): {f.name} -> {target.name}")
        continue
    print(f"{f.name} -> {target.name}")
    if apply:
        f.rename(target)
print("\nDone." if apply else "\nDRY RUN only. Add --apply to rename.")
