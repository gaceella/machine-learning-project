"""
Step 4: turn every clean clip into a row of numbers (features).

Before measuring, we cut the silence at the start and end of the clip and scale the
clip so its loudest point is 1. This way the numbers describe the voice, not how
loud the phone recorded or how long the person waited before speaking.

Result: dataset/processed/features.csv  (one row per clip: labels + 46 features)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # so "from config import ..." finds src/config.py
import numpy as np
import pandas as pd
import librosa
from config import *


LABELS = ["filename", "speaker_id", "gender", "age", "age_group", "prompt_id", "collected_by"]


def get_features(path):
    y, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    f = {"duration_sec": len(y) / SAMPLE_RATE}

    y, _ = librosa.effects.trim(y, top_db=30)     # cut silence at the start and end
    y = y / (np.max(np.abs(y)) + 1e-9)            # loudest point becomes 1

    # --- pitch: how high or low the voice is (in Hz) ---
    pitch, voiced, _ = librosa.pyin(y, fmin=60, fmax=600, sr=SAMPLE_RATE,
                                    frame_length=1024, hop_length=256)
    p = pitch[~np.isnan(pitch)]
    f["voiced_fraction"] = float(np.mean(voiced))   # share of the clip with a clear pitch
    if len(p) >= 5:
        low, high = np.percentile(p, [5, 95])       # 5% / 95% ignore rare pitch mistakes
        f["f0_mean"] = p.mean()
        f["f0_median"] = np.median(p)
        f["f0_std"] = p.std()
        f["f0_p5"] = low
        f["f0_p95"] = high
        f["f0_range"] = high - low
    else:
        for name in ["f0_mean", "f0_median", "f0_std", "f0_p5", "f0_p95", "f0_range"]:
            f[name] = np.nan

    # --- energy: how strong the signal is, in decibels ---
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
    db = 20 * np.log10(rms + 1e-6)
    f["rms_db_mean"] = db.mean()
    f["rms_db_std"] = db.std()
    f["rms_db_max"] = db.max()

    # --- zero crossing rate: how often the wave crosses zero (noisy / high sounds) ---
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=1024, hop_length=256)[0]
    f["zcr_mean"] = zcr.mean()
    f["zcr_std"] = zcr.std()

    # --- spectrum: how the energy is spread over low and high frequencies ---
    spec = np.abs(librosa.stft(y, n_fft=1024, hop_length=256))
    centroid = librosa.feature.spectral_centroid(S=spec, sr=SAMPLE_RATE)[0]   # "brightness"
    bandwidth = librosa.feature.spectral_bandwidth(S=spec, sr=SAMPLE_RATE)[0]  # spread
    rolloff = librosa.feature.spectral_rolloff(S=spec, sr=SAMPLE_RATE)[0]      # high end
    flatness = librosa.feature.spectral_flatness(S=spec)[0]                    # noise-like or tonal
    f["centroid_mean"], f["centroid_std"] = centroid.mean(), centroid.std()
    f["bandwidth_mean"], f["bandwidth_std"] = bandwidth.mean(), bandwidth.std()
    f["rolloff_mean"], f["rolloff_std"] = rolloff.mean(), rolloff.std()
    f["flatness_mean"] = flatness.mean()

    # --- MFCC: a short description of the voice colour (shape of the vocal tract) ---
    mfcc = librosa.feature.mfcc(y=y, sr=SAMPLE_RATE, n_mfcc=13, n_fft=1024, hop_length=256)
    for i in range(13):
        f[f"mfcc{i + 1}_mean"] = mfcc[i].mean()
        f[f"mfcc{i + 1}_std"] = mfcc[i].std()
    return f


FEATURE_DIR.mkdir(parents=True, exist_ok=True)
meta = pd.read_csv(META_CLEAN, dtype=str, encoding="utf-8-sig")
print("Clips:", len(meta))

rows, failed = [], []
for number, (_, r) in enumerate(meta.iterrows(), start=1):
    try:
        row = {c: r[c] for c in LABELS}
        row.update(get_features(AUDIO_CLEAN / r["filename"]))
        rows.append(row)
    except Exception as error:
        failed.append((r["filename"], str(error)))
    if number % 25 == 0:
        print("  done", number, "of", len(meta))

data = pd.DataFrame(rows)
data.to_csv(FEATURES_CSV, index=False)

n_features = len(data.columns) - len(LABELS)
print(f"\nSaved {FEATURES_CSV.name}: {len(data)} clips, {n_features} features")
if failed:
    print("Failed clips:", failed)

missing_pitch = data[data["f0_mean"].isna()]["filename"].tolist()
if missing_pitch:
    print("Clips where no pitch was found:", missing_pitch)

print("\nMean pitch by gender (Hz) - a quick check that the labels make sense:")
print(data.groupby("gender")["f0_mean"].agg(["count", "mean", "min", "max"]).round(1))
