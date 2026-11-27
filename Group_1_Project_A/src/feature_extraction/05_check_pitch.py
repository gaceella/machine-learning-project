"""
Step 5 (optional check): find voices whose pitch does not fit their gender label.

Reads dataset/processed/features.csv and prints
  1. speakers whose typical pitch looks unusual for their gender label
  2. single clips whose pitch is very different from the same speaker's other clips
     (often a pitch tracking mistake: the program picked half or double the real pitch)

This does not change any file. Listen to the clips it lists, then decide.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # so "from config import ..." finds src/config.py
import pandas as pd
from config import FEATURES_CSV

data = pd.read_csv(FEATURES_CSV)

# 1. typical pitch of each speaker (median over all their clips)
speakers = (data.groupby(["speaker_id", "gender", "age_group"])["f0_median"]
            .median().round(0).reset_index())
low_female = speakers[(speakers["gender"] == "Female") & (speakers["f0_median"] < 140)]
high_male = speakers[(speakers["gender"] == "Male") & (speakers["f0_median"] > 200)]

print("Female speakers with a typical pitch below 140 Hz:")
print(low_female.to_string(index=False) if len(low_female) else "  none")
print("\nMale speakers with a typical pitch above 200 Hz (teenagers can be higher):")
print(high_male.to_string(index=False) if len(high_male) else "  none")

# 2. single clips far from the speaker's usual pitch
data["speaker_median"] = data.groupby("speaker_id")["f0_median"].transform("median")
ratio = data["f0_median"] / data["speaker_median"]
odd = data[(ratio < 0.7) | (ratio > 1.4)]
print("\nClips whose pitch is far from the same speaker's other clips:", len(odd))
print(odd[["filename", "f0_median", "speaker_median"]].round(0).to_string(index=False))
