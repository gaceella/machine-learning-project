"""
Fix audio file names to the standard format S##_#_R##.ext

Examples it understands:
    S_2_1_R03.wav   -> S02_1_R03.wav
    S2_1_R3.wav     -> S02_1_R03.wav
    s_02_1_r_03.m4a -> S02_1_R03.m4a

Usage (dry run, changes nothing):
    python fix_names.py                       (all Member folders next to this script)
    python fix_names.py "path/to/Member02"    (one member folder)
Apply the renaming:
    python fix_names.py --apply
    python fix_names.py "path/to/Member02" --apply

Files already in the standard format are left alone. Anything it cannot understand
is listed, never touched. BACK UP YOUR FOLDERS FIRST.
"""
import re
import sys
from pathlib import Path

AUDIO_EXT = {".wav", ".m4a", ".mp3", ".aac", ".ogg", ".flac"}
PATTERN = re.compile(r"^S_?0*(\d+)_0*(\d)_R_?0*(\d+)$", re.IGNORECASE)


def process_folder(folder, apply):
    mnum = int(re.search(r"\d+", folder.name).group()) if re.search(r"\d+", folder.name) else None
    files = [f for f in sorted(folder.rglob("*"))
             if f.is_file() and f.suffix.lower() in AUDIO_EXT
             and "rejected" not in [p.lower() for p in f.parts]]
    plan, unmatched, already = [], [], 0
    for f in files:
        m = PATTERN.match(f.stem.strip())
        if not m:
            unmatched.append(f)
            continue
        mem, spk, prm = int(m.group(1)), int(m.group(2)), int(m.group(3))
        new = f.with_name(f"S{mem:02d}_{spk}_R{prm:02d}{f.suffix.lower()}")
        if new.name == f.name:
            already += 1
        else:
            plan.append((f, new))

    print(f"\n{folder.name}: {len(files)} audio files, {already} already correct, "
          f"{len(plan)} to rename, {len(unmatched)} not understood")
    targets = [n.name.lower() for _, n in plan]
    for f, new in plan:
        flag = ""
        if targets.count(new.name.lower()) > 1:
            flag = "   <-- CLASH: two files map to this name"
        elif new.exists() and new != f:
            flag = "   <-- CLASH: target already exists"
        print(f"   {f.name:35s} -> {new.name}{flag}")
    for f in unmatched:
        print(f"   NOT UNDERSTOOD (left alone): {f.name}")
    # member number in the name should match the folder
    for f in files:
        m = PATTERN.match(f.stem.strip())
        if m and mnum is not None and int(m.group(1)) != mnum:
            print(f"   WARNING: {f.name} has member number {int(m.group(1))}, "
                  f"folder is Member{mnum:02d} (use fix_prefix.py if wrong)")

    if apply:
        safe = [(f, n) for f, n in plan
                if targets.count(n.name.lower()) == 1 and not (n.exists() and n != f)]
        tmp = []
        for f, n in safe:                     # two-step rename avoids overwrites
            t = f.with_name("__tmp__" + f.name)
            f.rename(t)
            tmp.append((t, n))
        for t, n in tmp:
            t.rename(n)
        print(f"   renamed {len(safe)} files" +
              (f", skipped {len(plan) - len(safe)} clashes" if len(plan) != len(safe) else ""))


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    apply = "--apply" in sys.argv
    target = Path(args[0]) if args else Path(__file__).resolve().parent
    members = sorted(d for d in target.iterdir()
                     if d.is_dir() and re.match(r"member\d+$", d.name, re.I))
    for d in (members or [target]):
        process_folder(d, apply)
    if not apply:
        print("\nDRY RUN only. If it looks right, run again with --apply.")


if __name__ == "__main__":
    main()
