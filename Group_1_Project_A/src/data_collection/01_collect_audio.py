"""
Step 1: copy all the recordings from the member folders into one folder
and check that every clip has a row in the metadata file (and the other way round).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # so "from config import ..." finds src/config.py
import shutil
import pandas as pd
from config import RAW_DIR, RECORDINGS, METADATA_FINAL

AUDIO_TYPES = {".wav", ".m4a", ".mp3", ".ogg", ".aac", ".flac"}

RECORDINGS.mkdir(parents=True, exist_ok=True)

copied = 0
for member_folder in sorted(RAW_DIR.glob("Member*")):
    for file in member_folder.rglob("*"):
        if file.suffix.lower() not in AUDIO_TYPES:
            continue
        # clips we rejected while collecting are kept in a "rejected" folder
        folders_inside = [p.lower() for p in file.relative_to(member_folder).parts[:-1]]
        if "rejected" in folders_inside:
            continue
        target = RECORDINGS / file.name
        if target.exists():
            print("Same file name already copied, skipped:", file.name, "from", member_folder.name)
            continue
        shutil.copy2(file, target)
        copied += 1

print("Files copied:", copied)

# compare file names with the metadata (ignoring .wav / .m4a etc.)
meta = pd.read_csv(METADATA_FINAL, encoding="utf-8-sig")
in_metadata = set(meta["filename"].str.rsplit(".", n=1).str[0].str.lower())
in_folder = {f.stem.lower() for f in RECORDINGS.iterdir() if f.is_file()}

print("In metadata but no audio file:", sorted(in_metadata - in_folder) or "none")
print("Audio file but not in metadata:", sorted(in_folder - in_metadata) or "none")
