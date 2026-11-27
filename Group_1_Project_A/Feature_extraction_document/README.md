# Documentation: Audio Feature Extraction

This directory contains documentation for the audio-preparation and feature
extraction workflow in the **Voice-Based Gender and Age-Group Classification**
project. It is part of the repository's documentation, not a Python package or
an executable pipeline. The processing code lives in `src/data_collection/`
and `src/feature_extraction/`; data and generated files live under `dataset/`.

## Contents

| File | Purpose |
| --- | --- |
| `README.md` | This directory-specific reference to the current implementation, actual paths, requirements, and commands. |

Use this README and the scripts themselves as the authoritative documentation
for the current project layout and commands.

## Place in the Project

The feature-extraction workflow transforms contributor-organized recordings
into the labeled numeric rows consumed by the modeling notebook and Voice
Studio dashboard:

```text
dataset/raw/ + dataset/metadata/metadata_final.csv
    -> dataset/interim/recordings/
    -> dataset/interim/audio_16k/ + dataset/interim/audio_report.csv
    -> dataset/interim/audio_clean/ + dataset/metadata/metadata_clean.csv
    -> dataset/processed/features.csv
    -> notebook, saved models, and Voice Studio
```

`src/config.py` defines the repository-relative paths used by the scripts and
sets the common sample rate to 16,000 Hz. The feature table contains the
metadata labels and 46 audio-derived numeric features. The notebook and
dashboard use these features as model inputs; the dashboard also reuses the
saved feature-column schema under `src/models/preprocessing/`.

## Processing Scripts

Run the numbered scripts in order from the **repository root**. The first
three prepare the audio and metadata; the fourth computes features. The fifth
script is an optional read-only check.

| Order | Script | Input | Main outputs and behavior |
| ---: | --- | --- | --- |
| 1 | `src/data_collection/01_collect_audio.py` | `dataset/raw/Member*/` audio and `dataset/metadata/metadata_final.csv` | Copies supported audio files into `dataset/interim/recordings/`, skipping files beneath a `rejected` directory. Prints filename differences between the recordings and metadata. |
| 2 | `src/data_collection/02_prepare_audio.py` | Consolidated recordings in `dataset/interim/recordings/`; `dataset/metadata/metadata_final.csv` | Converts readable clips to mono 16-kHz, 16-bit WAV in `dataset/interim/audio_16k/`; writes `dataset/interim/audio_report.csv`; updates measured durations in `dataset/metadata/metadata_prepared.csv`. |
| 3 | `src/data_collection/03_clean_dataset.py` | `dataset/metadata/metadata_prepared.csv`, `dataset/metadata/exclude_clips.txt`, and converted clips in `dataset/interim/audio_16k/` | Copies retained clips to `dataset/interim/audio_clean/` and writes `dataset/metadata/metadata_clean.csv`. It excludes listed clips and recordings without a converted WAV. |
| 4 | `src/feature_extraction/04_extract_features.py` | Clean metadata and matching WAV files in `dataset/interim/audio_clean/` | Writes `dataset/processed/features.csv`, with metadata labels and 46 numeric features for each successfully processed clip. Reports extraction failures and clips with missing pitch estimates. |
| 5 (optional) | `src/feature_extraction/05_check_pitch.py` | `dataset/processed/features.csv` | Prints speaker-level and clip-level pitch outliers for review. It does not modify the feature file. |

The helper scripts in `src/data_collection/tools/` are not required steps in
the numbered processing sequence:

| Helper | Role |
| --- | --- |
| `fix_metadata.py` | Normalizes a member's metadata file into the expected column format, reports validation issues, and preserves the original metadata file. Supports CSV and Excel input; its usage text lists `pandas` and `openpyxl` as requirements. |
| `fix_names.py` | Finds audio filenames that do not match the project's `S##_#_R##` convention. It defaults to a dry run and only renames files when explicitly run with `--apply`. |
| `fix_prefix.py` | Replaces a specified filename prefix in a folder. It defaults to a dry run and applies changes only with `--apply`. |

Review each helper's usage text before running it, especially before applying
filename changes.

## Run the Workflow

### Requirements

Run commands from the repository root, not from this `documentation/`
directory. The main processing scripts import NumPy, Pandas, and librosa;
audio preparation also imports SoundFile and `imageio-ffmpeg`. The project's
dashboard requirements provide `librosa` and `imageio-ffmpeg`, while the root
requirements provide the project's general analysis and modeling packages.
Install both requirement files into the same environment:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -r application/dashboard-requirements.txt
```

Python 3.13 is the version named in the project's application setup
documentation. On Windows PowerShell, activate the environment with
`.venv\Scripts\Activate.ps1`. If the Python 3.13 executable has a different
name on your system, use that executable when creating the environment.

### Execute the numbered steps

```bash
python src/data_collection/01_collect_audio.py
python src/data_collection/02_prepare_audio.py
python src/data_collection/03_clean_dataset.py
python src/feature_extraction/04_extract_features.py
```

Then, if desired, run the pitch review:

```bash
python src/feature_extraction/05_check_pitch.py
```

The paths above are verified against the current repository layout. The
pipeline uses `src/config.py` to locate the repository data directories, so
these scripts can be launched from the root without manually changing paths.

## Feature Extraction Details

`04_extract_features.py` reads each clean WAV as mono audio at the configured
16-kHz sample rate. It records duration before trimming, trims leading and
trailing silence at a 30-dB threshold, and peak-normalizes the remaining
waveform. Its 46 numeric features are:

| Feature family | Count | Measurements |
| --- | ---: | --- |
| Duration | 1 | Duration in seconds, before trimming |
| Pitch | 7 | Voiced fraction and mean, median, standard deviation, 5th percentile, 95th percentile, and range of `F0` |
| Energy | 3 | Mean, standard deviation, and maximum RMS level in dB |
| Zero-crossing rate | 2 | Mean and standard deviation |
| Spectral | 7 | Mean and standard deviation of centroid, bandwidth, and roll-off; mean spectral flatness |
| MFCC | 26 | Mean and standard deviation of each of 13 MFCC coefficients |

Pitch is estimated with `librosa.pyin` over 60–600 Hz, using a 1,024-sample
frame and 256-sample hop. When fewer than five voiced pitch values are found,
the six pitch summary fields are set to missing values; the script lists those
clips after writing the output.

The first seven columns of the output are `filename`, `speaker_id`, `gender`,
`age`, `age_group`, `prompt_id`, and `collected_by`. The remaining columns are
the 46 numeric features. The gender and age-group values come from the
metadata; feature extraction does not infer or change labels.

## Inputs, Outputs, and Important Assumptions

- The raw collection is organized in folders named `Member*`, with audio in
  their subdirectories and metadata consolidated in
  `dataset/metadata/metadata_final.csv`.
- Collection accepts common source formats including WAV, M4A, MP3, OGG, AAC,
  and FLAC. The preparation step uses the `imageio-ffmpeg` package to provide
  FFmpeg.
- The metadata filename must correspond to the recording's basename for
  collection and subsequent metadata/audio matching to work.
- The preparation report records quality measurements and conversion issues.
  The cleaning script removes files listed in `exclude_clips.txt` and files
  that did not convert; it does not automatically exclude every quality-flagged
  recording.
- `03_clean_dataset.py` removes and recreates `dataset/interim/audio_clean/`
  before copying the retained audio. `02_prepare_audio.py` and
  `04_extract_features.py` also write or replace generated outputs at their
  configured paths. Back up any generated data that must be preserved before
  rerunning the pipeline.
- `04_extract_features.py` processes files one by one. A feature-extraction
  failure is reported and omitted from that run's output table; inspect the
  printed failures before using the CSV for modeling.
- `05_check_pitch.py` uses simple pitch thresholds to flag recordings for
  human review. A flag is not proof of an incorrect gender label or a bad
  recording.

## Directory Tree

```text
documentation/
└── README.md
```

The supporting implementation and generated artifacts are outside this
directory:

```text
src/
├── config.py
├── data_collection/
│   ├── 01_collect_audio.py
│   ├── 02_prepare_audio.py
│   ├── 03_clean_dataset.py
│   └── tools/
└── feature_extraction/
    ├── 04_extract_features.py
    └── 05_check_pitch.py

dataset/
├── raw/
├── interim/
├── metadata/
└── processed/
    └── features.csv
```
