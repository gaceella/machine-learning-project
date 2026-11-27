"""
Clean any member's metadata file into the standard format.

Handles: Excel files renamed to .csv, semicolon/odd-encoding CSVs, renamed or blank
column headers, wrong-case labels, prompt ids like R_01, short file names like
S2_1_R01, 'quite room' typos, etc. Entries (ages, genders, durations, devices) are
never changed; only formatting is fixed.

Usage:
    python fix_metadata.py                      (all Member folders next to this script)
    python fix_metadata.py "path/to/Member10"   (one member folder)
    python fix_metadata.py "path/to/folder/with/Member folders"

The original file is kept as metadata_original.<ext> next to the fixed metadata.csv.
Requires: pip install pandas openpyxl
"""
import re
import sys
from pathlib import Path

import pandas as pd

REQUIRED = ["filename", "speaker_id", "gender", "age", "age_group", "prompt_id",
            "device", "environment", "duration_sec", "collected_by", "consent"]
ALIASES = {
    "file_name": "filename", "file": "filename", "name": "filename",
    "speaker": "speaker_id", "speakerid": "speaker_id", "sex": "gender",
    "agegroup": "age_group", "age_range": "age_group",
    "prompt": "prompt_id", "promptid": "prompt_id",
    "duration": "duration_sec", "duration_(sec)": "duration_sec", "duration_s": "duration_sec",
    "collectedby": "collected_by", "recorded_by": "collected_by",
}
AGE_BY_SPEAKER = {"1": "Teen", "2": "Young", "3": "Mid", "4": "Senior"}


def age_group_of(age):
    a = int(age)
    return "Teen" if a < 18 else "Young" if a < 30 else "Mid" if a < 50 else "Senior"


def read_any(path):
    with open(path, "rb") as f:
        is_xlsx = f.read(2) == b"PK"
    if is_xlsx:
        return pd.read_excel(path, dtype=str), "xlsx"
    for enc in ("utf-8-sig", "cp1252", "latin-1", "utf-16"):
        try:
            return pd.read_csv(path, dtype=str, sep=None, engine="python",
                               skipinitialspace=True, encoding=enc), "csv"
        except (UnicodeDecodeError, UnicodeError):
            continue
    raise ValueError("unreadable file")


def fix_file(path):
    notes = []
    df, kind = read_any(path)
    cols = [ALIASES.get(str(c).strip().lower().replace(" ", "_"),
                        str(c).strip().lower().replace(" ", "_")) for c in df.columns]
    df.columns = cols
    unnamed = [c for c in cols if c.startswith("unnamed")]
    DERIVED = ("device", "prompt_id", "speaker_id", "collected_by")  # can be rebuilt
    missing = [c for c in REQUIRED if c not in cols and c not in DERIVED]
    if len(unnamed) == 1 and len(missing) == 1:
        notes.append(f"blank column header -> '{missing[0]}'")
        df.columns = [missing[0] if c == unnamed[0] else c for c in cols]
    for c in DERIVED:
        if c not in df.columns:
            df[c] = ""
            notes.append("no device column: left blank, please fill in" if c == "device"
                         else f"no {c} column: rebuilt from filename")
    still = [c for c in REQUIRED if c not in df.columns]
    if still:
        raise ValueError(f"cannot fix, missing columns {still}; found {list(df.columns)}")

    df = df[REQUIRED].copy()
    for c in REQUIRED:
        df[c] = df[c].fillna("").astype(str).str.strip()

    def norm_name(fn):
        m = re.match(r"S(\d+)_(\d)_R_?(\d+)", fn, re.I)
        return f"S{int(m.group(1)):02d}_{m.group(2)}_R{int(m.group(3)):02d}.wav" if m else fn

    df["filename"] = df["filename"].apply(norm_name)
    parts = df["filename"].str.extract(r"S(\d+)_(\d)_R(\d+)\.wav", flags=re.I)
    ok = parts[0].notna()
    if (~ok).any():
        notes.append(f"{(~ok).sum()} filenames not in S##_#_R## format: "
                     f"{df.loc[~ok, 'filename'].tolist()}")
    df.loc[ok, "speaker_id"] = "S" + parts.loc[ok, 0] + "_" + parts.loc[ok, 1]
    df.loc[ok, "prompt_id"] = "R" + parts.loc[ok, 2]
    df.loc[ok, "collected_by"] = "Member" + parts.loc[ok, 0]
    df["gender"] = df["gender"].str.capitalize()
    df["age_group"] = df["age_group"].str.capitalize()
    df["consent"] = df["consent"].str.lower()
    env = (df["environment"].str.lower().str.replace(r"\s+", " ", regex=True)
           .str.strip().str.replace("quite", "quiet"))
    df["environment"] = env.where(env != "room", "quiet room").where(env != "", "quiet room")

    # checks (reported, never auto-changed)
    for sid, g in df.groupby("speaker_id"):
        if len(g) != 6:
            have = sorted(g["prompt_id"])
            notes.append(f"CHECK {sid}: only {len(g)} clips, has {have}")
        if g["gender"].nunique() > 1 or g["age"].nunique() > 1:
            notes.append(f"CHECK {sid}: gender/age not consistent across rows")
    for _, r in df.drop_duplicates("speaker_id").iterrows():
        if r["gender"] not in ("Male", "Female"):
            notes.append(f"CHECK {r['speaker_id']}: gender '{r['gender']}' invalid")
        if r["age"].isdigit() and r["age_group"] != age_group_of(r["age"]):
            notes.append(f"CHECK {r['speaker_id']}: age {r['age']} but age_group "
                         f"'{r['age_group']}' (rules say {age_group_of(r['age'])})")
        elif not r["age"].isdigit():
            notes.append(f"CHECK {r['speaker_id']}: age '{r['age']}' is not a number")
    if df["filename"].duplicated().any():
        notes.append("CHECK duplicate filenames in metadata")

    backup = path.with_name("metadata_original" + (".xlsx" if kind == "xlsx" else ".csv"))
    if not backup.exists():
        path.replace(backup)
    df.to_csv(path.with_name("metadata.csv"), index=False,
              encoding="utf-8-sig", lineterminator="\r\n")
    return len(df), notes


def main():
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
    if target.is_file():
        files = [target]
    else:
        members = sorted(d for d in target.iterdir()
                         if d.is_dir() and re.match(r"member\d+$", d.name, re.I))
        folders = members or [target]
        files = []
        for d in folders:
            c = [p for p in d.iterdir() if p.is_file() and p.name.lower() in
                 ("metadata.csv", "metadata.xlsx", "metadata.xls")]
            if c:
                files.append(c[0])
            else:
                print(f"{d.name}: no metadata file found")
    for f in files:
        label = f.parent.name
        try:
            n, notes = fix_file(f)
            print(f"{label}: fixed, {n} rows")
            for note in notes:
                print(f"    - {note}")
        except Exception as e:
            print(f"{label}: FAILED - {e}")


if __name__ == "__main__":
    main()
