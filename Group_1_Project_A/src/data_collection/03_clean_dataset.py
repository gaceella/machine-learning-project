"""
Step 3: build the final dataset.

We remove:
  - clips that could not be converted (empty or broken files)
  - clips listed in metadata/exclude_clips.txt (copied/duplicate or silent clips
    that we decided to throw away after listening to them)

Results:
  dataset/interim/audio_clean/           the clips we keep
  dataset/metadata/metadata_clean.csv    labels of the clips we keep
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  
import shutil
import pandas as pd
from pathlib import Path
from config import *
 

meta = pd.read_csv(META_PREPARED, dtype=str, encoding="utf-8-sig")
meta["name"] = meta["filename"].str.rsplit(".", n=1).str[0].str.lower()

# read the exclude list (one file name per line, # starts a comment)
excluded = set()
if EXCLUDE_FILE.exists():
    for line in EXCLUDE_FILE.read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if line:
            excluded.add(Path(line).stem.lower())
    for name in excluded - set(meta["name"]):
        print("Warning: in exclude list but not in metadata:", name)

converted = {f.stem.lower() for f in AUDIO_16K.glob("*.wav")}

is_excluded = meta["name"].isin(excluded)
not_converted = ~meta["name"].isin(converted)
keep = meta[~is_excluded & ~not_converted].copy()

print("Clips before        :", len(meta))
print("Removed (excluded)  :", int(is_excluded.sum()))
print("Removed (no audio)  :", int((not_converted & ~is_excluded).sum()))
print("Clips kept          :", len(keep))

# copy the kept clips into the clean folder
if AUDIO_CLEAN.exists():
    shutil.rmtree(AUDIO_CLEAN)
AUDIO_CLEAN.mkdir(parents=True)
for name in keep["filename"]:
    stem = Path(name).stem
    shutil.copy2(AUDIO_16K / (stem + ".wav"), AUDIO_CLEAN / (stem + ".wav"))

keep["filename"] = keep["filename"].str.rsplit(".", n=1).str[0] + ".wav"
keep.drop(columns=["name"]).to_csv(META_CLEAN, index=False, encoding="utf-8-sig")

# warn if clips with identical audio are still in the final dataset
if AUDIO_REPORT.exists():
    report = pd.read_csv(AUDIO_REPORT, dtype=str)
    hashes = dict(zip(report["filename"].str.lower(), report["audio_hash"]))
    check = keep.assign(audio_hash=keep["filename"].str.lower().map(hashes)).dropna(subset=["audio_hash"])
    same = check[check.duplicated("audio_hash", keep=False)]
    groups = same.groupby("audio_hash")["filename"].apply(list)
    if len(groups):
        print("\nWARNING:", len(groups), "groups of identical audio are still in the dataset.")
        print("Add the copies to metadata/exclude_clips.txt and run this step again.")
        for names in groups:
            print("   ", ", ".join(names))

# ---------- how balanced is the final dataset? ----------
speakers = keep.drop_duplicates("speaker_id")
print("\nSpeakers kept:", len(speakers))
print("\nSpeakers per gender and age group:")
print(pd.crosstab(speakers["gender"], speakers["age_group"], margins=True))
print("\nClips per gender and age group:")
print(pd.crosstab(keep["gender"], keep["age_group"], margins=True))

clips_per_speaker = keep.groupby("speaker_id").size()
few = clips_per_speaker[clips_per_speaker < 4]
if len(few):
    print("\nSpeakers with fewer than 4 clips left:", few.to_dict())
