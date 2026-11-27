"""
Step 2: convert every clip to mono, 16 kHz wav and check its quality.

Why: the phones saved clips in different formats (wav, m4a, ogg ...), at different
sample rates (16, 44.1, 48 kHz) and some were stereo. To compare voices fairly,
every clip must have the same format.

Checks done on every clip:
  - clipping (the sound is too loud and gets cut off)
  - too quiet
  - too short
  - mostly silence
  - identical audio in two different files (a copied recording)

Results:
  dataset/interim/audio_16k/             the converted clips
  dataset/interim/audio_report.csv       one row per clip with the measurements
  dataset/metadata/metadata_prepared.csv the metadata with the real (measured) duration
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # so "from config import ..." finds src/config.py

import hashlib
import subprocess
import numpy as np
import pandas as pd
import librosa
import soundfile as sf
import imageio_ffmpeg
from config import *

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
AUDIO_TYPES = {".wav", ".m4a", ".mp3", ".ogg", ".aac", ".flac"}

# limits used for the quality checks
CLIP_LEVEL = 0.98        # a sample this loud is "at the limit"
CLIP_SHARE = 0.002       # clipping if more than 0.2 % of samples are at the limit
QUIET_RMS = 0.005        # below this the clip is very quiet
MIN_SECONDS = 1.0
SILENT_SHARE = 0.60      # more than 60 % silence is suspicious


def convert(source, target):
    """Let ffmpeg write a mono 16 kHz 16-bit wav file."""
    command = [FFMPEG, "-v", "error", "-y", "-i", str(source),
               "-ac", "1", "-ar", str(SAMPLE_RATE), "-acodec", "pcm_s16le", str(target)]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(" ".join(result.stderr.split())[-80:] or "ffmpeg failed")


def measure(y):
    """Duration and quality numbers of one clip."""
    rms = float(np.sqrt(np.mean(y ** 2)))
    clip_share = float(np.mean(np.abs(y) >= CLIP_LEVEL))
    # share of frames that are far quieter than the loudest part
    frames = librosa.feature.rms(y=y, frame_length=1024, hop_length=512)[0]
    db = 20 * np.log10(frames / (frames.max() + 1e-12) + 1e-12)
    silent_share = float(np.mean(db < -35))
    return len(y) / SAMPLE_RATE, rms, clip_share, silent_share


AUDIO_16K.mkdir(parents=True, exist_ok=True)
files = sorted(f for f in RECORDINGS.iterdir() if f.suffix.lower() in AUDIO_TYPES)
print("Clips to convert:", len(files))

rows = []
for number, file in enumerate(files, start=1):
    row = {"filename": file.stem + ".wav", "problems": ""}
    try:
        target = AUDIO_16K / (file.stem + ".wav")
        convert(file, target)
        y, _ = sf.read(target, dtype="float32")
        if len(y) == 0:
            raise RuntimeError("empty audio")
        seconds, rms, clip_share, silent_share = measure(y)
        problems = []
        if clip_share > CLIP_SHARE:
            problems.append("clipping")
        if rms < QUIET_RMS:
            problems.append("too_quiet")
        if seconds < MIN_SECONDS:
            problems.append("too_short")
        if silent_share > SILENT_SHARE:
            problems.append("mostly_silent")
        row.update(duration_sec=round(seconds, 2), rms=round(rms, 4),
                   clip_share=round(clip_share, 4), silent_share=round(silent_share, 2),
                   audio_hash=hashlib.md5((y * 32767).astype(np.int16).tobytes()).hexdigest(),
                   problems=" ".join(problems))
    except Exception as error:
        if target.exists():
            target.unlink()          # do not keep a half converted file
        row["problems"] = "cannot_convert: " + str(error)
    rows.append(row)
    if number % 50 == 0:
        print("  done", number, "of", len(files))

report = pd.DataFrame(rows)
report.to_csv(AUDIO_REPORT, index=False)

# ---------- what we found ----------
print("\nConverted:", report["audio_hash"].notna().sum(), "of", len(report))

bad = report[report["problems"] != ""]
print("\nClips with problems:", len(bad))
for _, r in bad.iterrows():
    print("  ", r["filename"], "-", r["problems"])

same = report[report["audio_hash"].notna() & report.duplicated("audio_hash", keep=False)]
groups = same.groupby("audio_hash")["filename"].apply(list)
print("\nGroups of identical audio:", len(groups))
for names in groups:
    print("  ", ", ".join(names))

# ---------- metadata with the measured duration ----------
meta = pd.read_csv(METADATA_FINAL, dtype=str, encoding="utf-8-sig")
measured = dict(zip(report["filename"].str.lower(), report["duration_sec"]))
meta["duration_sec"] = [measured.get(name.lower(), np.nan) if pd.notna(measured.get(name.lower(), np.nan))
                        else old for name, old in zip(meta["filename"], meta["duration_sec"])]
meta.to_csv(META_PREPARED, index=False, encoding="utf-8-sig")
print("\nSaved", AUDIO_REPORT.name, "and", META_PREPARED.name)
