# Voice-Based Gender and Age-Group Classification

**Course:** Machine Learning
## Project Team Members

This project was completed collaboratively by the following 13 students of BS Artificial Intelligence at FAST-NUCES, Peshawar.

| No. | Roll Number | Student Name |
|:---:|:---:|---|
| 1 | 22P-9013 | Abdullah Hussain |
| 2 | 24P-0007 | Warda Shahid |
| 3 | 24P-0009 | Inamullah |
| 4 | 24P-0011 | Wasiq Ahmed Khan |
| 5 | 24P-0013 | Afrasiyab Khan |
| 6 | 24P-0015 | Rabeesha Ijaz |
| 7 | 24P-0016 | Musadiq Zeb |
| 8 | 24P-0018 | Inayatullah |
| 9 | 24P-0019 | Khansa Malik |
| 10 | 24P-0021 | Zafar Ullah Khan |
| 11 | 24P-0030 | Tooba Ali Asghar |
| 12 | 24P-0041 | Muhammad Abdullah |
| 13 | 24P-3109 | Eimaan Zahra |

**Institution:** National University of Computer and Emerging Sciences (FAST-NUCES)  
**Campus:** Peshawar  
**Program:** BS Artificial Intelligence  
**Course:** Machine Learning

This project extracts acoustic features from short voice recordings and uses
machine-learning classifiers to predict a speaker's labeled gender category and
age group. It includes a locally collected dataset, audio preparation and
feature-extraction scripts, a modelling notebook with saved models and results,
and a Streamlit application called **Voice Studio**.

## Project Overview

The project explores whether measurable properties of speech—such as pitch,
energy, spectral shape, and Mel-frequency cepstral coefficients (MFCCs)—can be
used to classify recordings by their provided speaker labels. It treats gender
and age group as two separate classification tasks.

The objectives are to:

- assemble and clean a speaker-labelled collection of voice recordings;
- standardize audio and extract numerical features suitable for classification;
- compare supervised classification algorithms using a speaker-independent
  evaluation split;
- explore the feature space with dimensionality reduction and clustering; and
- demonstrate predictions and dataset/model evaluation through Voice Studio.

This is a course project and an exploratory experiment, not a validated identity
or age-estimation system.

## Features

- **Audio preparation:** consolidate recordings, convert them to a common audio
  format, and record quality checks.
- **Feature extraction:** create a 46-feature row for each retained recording.
- **Model comparison:** train separate classifiers for gender and age group and
  assess them on held-out speakers.
- **Exploratory analysis:** inspect dataset distributions and features; use PCA
  and K-Means to explore structure in the data.
- **Voice Studio dashboard:** record or upload audio for predictions, browse
  feature datasets, compare held-out performance, and train temporary models
  from a compatible labeled CSV.

## Dataset

### Organization and size

The raw collection is organized by contributor folder (`Member01` through
`Member13`). Each folder contains metadata and a `recordings/` directory. The
final feature dataset contains **299 clips from 51 speakers**. The project
report describes an initial target of 312 clips; 311 were converted to
standardized audio before cleaning and review.

| Location | Contents |
| --- | --- |
| `dataset/raw/` | Contributor-organized original recordings and metadata |
| `dataset/interim/recordings/` | Consolidated source recordings |
| `dataset/interim/audio_16k/` | Converted mono, 16-kHz WAV recordings |
| `dataset/interim/audio_clean/` | Retained recordings used for feature extraction |
| `dataset/interim/audio_report.csv` | Conversion, duration, and audio-quality measurements |
| `dataset/metadata/` | Final, prepared, and cleaned metadata plus the exclusion list |
| `dataset/processed/features.csv` | Final labeled feature table used by the models |
| `dataset/samples/` | Sample audio files used in the project |
| `application/assets/sample.wav` | Sample recording available in Voice Studio |

### Labels

The implementation uses the following label values:

- **Gender:** `Female` and `Male`.
- **Age group:** `Teen`, `Young`, `Mid`, and `Senior`.

The project defines the age bands as **Teen** (under 18), **Young** (18–29),
**Mid** (30–49), and **Senior** (50 and above). These are the dataset labels,
not independent estimates of a speaker's identity or biological age.

In the final 299-row feature table, the labels are distributed as follows:

| Label | Clips |
| --- | ---: |
| Female | 147 |
| Male | 152 |
| Teen | 77 |
| Young | 76 |
| Mid | 75 |
| Senior | 71 |

Each speaker was recorded reading or speaking six short prompts in the
collection design, including a sustained vowel, familiar sequences, a fixed
sentence, and short spontaneous responses. Retained speakers may have fewer
than six usable clips.

### Audio preprocessing

The preparation scripts perform the following steps:

1. Collect supported audio files from the contributor folders, skipping files
   under a `rejected` directory, and compare filenames with metadata.
2. Convert audio to **mono, 16-kHz, 16-bit PCM WAV** using FFmpeg.
3. Measure duration, RMS level, clipping share, and long-silence share; compute
   hashes to help identify duplicate audio. Quality flags are recorded for
   review.
4. Exclude files listed in `dataset/metadata/exclude_clips.txt` and recordings
   that could not be converted, then copy retained audio into `audio_clean/`.
5. During feature extraction, trim leading and trailing silence using a 30-dB
   threshold and peak-normalize the trimmed waveform. Duration is measured
   before trimming.

The preparation script accepts WAV, M4A, MP3, OGG, AAC, and FLAC source files.
The cleaning and exclusion decisions are reflected in the retained metadata
and feature table.

### Extracted audio features

The project extracts **46 numeric acoustic features** for each clip:

| Feature family | Count | Features |
| --- | ---: | --- |
| Duration | 1 | Duration in seconds, measured before trimming |
| Pitch | 7 | Voiced fraction; mean, median, standard deviation, 5th percentile, 95th percentile, and range of fundamental frequency (`F0`) |
| Energy | 3 | Mean, standard deviation, and maximum RMS level in dB |
| Zero-crossing rate | 2 | Mean and standard deviation |
| Spectral | 7 | Mean and standard deviation of spectral centroid, bandwidth, and roll-off; mean spectral flatness |
| MFCC | 26 | Mean and standard deviation for each of 13 MFCC coefficients |

Pitch is estimated using `librosa.pyin` with a 60–600 Hz search range. The
project's feature schema is stored in
`src/models/preprocessing/feature_columns.json` and is also used by Voice
Studio.

## Models

The notebook trains a separate gender classifier and age-group classifier for
each of these five supervised algorithms:

1. **Logistic Regression** — a scaled scikit-learn pipeline, with its
   regularization and class weighting selected using grouped cross-validation.
2. **Support Vector Machine (SVM)** — a manually implemented linear
   hinge-loss classifier; age group is handled with one-versus-rest classifiers.
3. **Decision Tree** — a Gini-criterion tree whose maximum depth is selected
   using grouped cross-validation.
4. **Random Forest** — an ensemble of decision trees, with settings selected
   using grouped cross-validation.
5. **XGBoost** — a gradient-boosted tree classifier using fixed project
   settings.

The notebook also explores **Principal Component Analysis (PCA)** and
**K-Means clustering**. They are exploratory unsupervised analyses, not
additional supervised label classifiers. The fitted scaler, PCA, K-Means
estimator, and model files are stored under `src/models/`.

Voice Studio offers the same five algorithm choices for its upload-based
training tool. That dashboard tool uses simplified, fixed settings (including
scikit-learn's `SVC`) and keeps newly trained models in the current browser
session; these are distinct from the notebook's reported experiments.

## Training and Evaluation

The modeling workflow in the notebook is:

1. Load and inspect the labeled feature table.
2. Use a **speaker-level split** so that clips from one person cannot appear in
   both training and test sets. The saved split contains 40 training speakers
   (237 clips) and 11 held-out speakers (62 clips).
3. Fit the gender and age-group models separately. Group-aware cross-validation
   is used for model selection where implemented.
4. Evaluate held-out predictions using accuracy, macro precision, macro recall,
   macro F1-score, classification reports, and confusion matrices.

The speaker-independent split is important because multiple clips from the same
speaker share voice characteristics. It makes the test more representative of
performance on speakers not used during training.

### Reported results

The following results are reported in `research_paper/main.tex` for the
62-clip held-out test set. Values are percentages and rounded to whole
percentage points.

| Model | Gender accuracy | Gender macro F1 | Age-group accuracy | Age-group macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression | 69% | 69% | 24% | 25% |
| SVM | 66% | 66% | 32% | 32% |
| Decision Tree | 71% | 71% | 23% | 20% |
| Random Forest | 71% | 71% | 31% | 28% |
| XGBoost | 71% | 71% | 32% | 31% |

These are modest results on a small, locally collected dataset. In particular,
age-group performance is limited, and the report cautions that the small number
of held-out speakers makes the estimates uncertain.

## Voice Studio Dashboard

`application/voice_studio.py` implements the Streamlit dashboard. It has five
pages:

- **Overview:** dataset and speaker counts, available models, held-out clip
  count, and links to the other pages.
- **Audio studio:** record through the browser microphone, upload an audio
  file, or use the bundled sample. View a waveform preview, select a model, and
  display predicted gender and age group.
- **Datasets:** inspect the full feature table or its training and held-out
  splits, upload a feature CSV, run batch predictions, and download the results.
- **Model performance:** compare accuracy and macro F1 and view a confusion
  matrix for a selected model and target on the held-out speakers.
- **Train:** upload a labeled feature CSV, choose one of the five algorithms,
  and train/evaluate gender and age-group models on a speaker-grouped split.
  Models trained here persist only for the current browser session.

For audio predictions, the dashboard supports WAV, MP3, M4A, FLAC, OGG, and
WebM uploads, as well as microphone recordings. The recording workflow accepts
one speaker and limits input to 45 seconds. Audio is converted to mono 16-kHz
PCM and processed using the project's 46-feature schema. For batch prediction,
the dashboard accepts **feature data**, not raw audio.

The Train page expects the 46 acoustic feature columns plus `speaker_id`,
`gender`, and `age_group`. It validates labels and speaker consistency and
keeps the fitted models in session state rather than saving them to disk.

## Installation

The dashboard requirements specify current Python package versions; the
project's documentation recommends Python 3.13. From the project root, create
and activate a virtual environment, then install both the project and
dashboard dependencies:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -r application/dashboard-requirements.txt
```

On systems where the Python 3.13 executable is named `python3` or `python`,
substitute that executable in the virtual-environment command. On Windows,
activate the environment with `.venv\Scripts\activate` in PowerShell.

## Run the Application

From the project root, with the virtual environment activated:

```bash
python -m streamlit run application/voice_studio.py
```

Open the local URL printed by Streamlit. Allow microphone access if prompted.
To stop the server, return to the terminal and press `Ctrl+C`.

## Use the Application

### Analyze a voice recording

1. Open **Audio studio**.
2. Choose **Upload**, **Microphone**, or **Sample** as the audio source.
3. Provide a clear recording of one speaker, no longer than 45 seconds.
4. Select a model and choose **Analyze recording**.
5. Read the predicted gender and age group in the prediction panel.

### Run predictions on a feature CSV

1. Open **Datasets** and choose **Upload a feature CSV**.
2. Include all 46 acoustic feature columns. Use the dashboard's feature template
   to check the required column names.
3. Select a model and choose **Run predictions**.
4. Review the output and download the prediction CSV if needed.

### Train a session model

1. Open **Train** and upload a CSV with the 46 feature columns and the required
   `speaker_id`, `gender`, and `age_group` labels.
2. Select a training algorithm and choose **Train models**.
3. Review the held-out results. The trained model becomes selectable on the
   Audio studio and Datasets pages for the duration of the session.

## Run the Notebook and Data Scripts

To open the project notebook from the root directory:

```bash
python -m jupyter notebook src/complete_notebook/project_notebook_final.ipynb
```

The notebook documents feature exploration, classifier training, PCA,
K-Means, model comparison, and prediction examples. It uses the project data
and saved model artifacts; it is the main location for the full modeling
workflow.

The data-preparation scripts can be run in order from the project root:

```bash
python src/data_collection/01_collect_audio.py
python src/data_collection/02_prepare_audio.py
python src/data_collection/03_clean_dataset.py
python src/feature_extraction/04_extract_features.py
```

The optional pitch review script reads the generated feature table and prints
potentially unusual pitch values without changing files:

```bash
python src/feature_extraction/05_check_pitch.py
```

The cleaning script recreates `dataset/interim/audio_clean/`; preparation and
feature-extraction commands write generated files under `dataset/` as described
in the scripts. Keep a copy of any data you do not want those steps to replace.

## Project Directory

The tree below shows the project layout. Repeated audio clips are represented
with `*.wav` rather than expanded into every recording filename; the
`Member01`–`Member13` contributor folders are listed as a range.

```text
.
├── README.md
├── requirements.txt
├── application/
│   ├── assets/
│   │   └── sample.wav
│   ├── dashboard-requirements.txt
│   └── voice_studio.py
├── dataset/
│   ├── interim/
│   │   ├── audio_16k/                 # 311 standardized WAV files
│   │   ├── audio_clean/               # 299 retained WAV files
│   │   ├── recordings/                # consolidated source WAV files
│   │   └── audio_report.csv
│   ├── metadata/
│   │   ├── exclude_clips.txt
│   │   ├── metadata_clean.csv
│   │   ├── metadata_final.csv
│   │   └── metadata_prepared.csv
│   ├── processed/
│   │   ├── features.csv
│   ├── raw/
│   │   ├── Member01/ ... Member13/
│   │   │   ├── metadata.csv
│   │   │   └── recordings/
│   │   │       └── *.wav
│   │   ├── Member02/recordings/fix_names.py
│   │   └── Member06/rejected/*.wav
│   └── samples/
│       ├── new_voice.wav
│       └── sample.wav
├── documentation/
│   └── README.md
├── research_paper/
│   ├── figures/                        # 18 PNG figures
│   ├── main.pdf
│   └── main.tex
├── results/
│   ├── confusion_matrices/             # 8 PNG figures
│   ├── metrics/
│   │   ├── logistic_regression_classification_reports.txt
│   │   ├── logistic_regression_metrics.csv
│   │   ├── logistic_regression_results.json
│   │   ├── logistic_regression_split_info.csv
│   │   ├── logistic_regression_test_predictions.csv
│   │   ├── model_comparison_long.csv
│   │   ├── model_comparison_matrix.csv
│   │   ├── results_decision_tree.csv
│   │   ├── results_svm.csv
│   │   └── split_info.csv
│   ├── predictions/
│   │   └── new_voice_predictions.csv
│   └── visualizations/                 # 7 PNG figures
└── src/
    ├── config.py
    ├── complete_notebook/
    │   └── project_notebook_final.ipynb
    ├── data_collection/
    │   ├── 01_collect_audio.py
    │   ├── 02_prepare_audio.py
    │   ├── 03_clean_dataset.py
    │   └── tools/
    │       ├── fix_metadata.py
    │       ├── fix_names.py
    │       └── fix_prefix.py
    ├── feature_extraction/
    │   ├── 04_extract_features.py
    │   └── 05_check_pitch.py
    └── models/
        ├── decision_tree/
        │   ├── decision_tree_age.joblib
        │   └── decision_tree_gender.joblib
        ├── logistic_regression/
        │   ├── feature_columns.json
        │   ├── logistic_regression_age_group.joblib
        │   └── logistic_regression_gender.joblib
        ├── preprocessing/
        │   ├── feature_columns.json
        │   ├── kmeans.joblib
        │   ├── pca_95.joblib
        │   └── scaler.joblib
        ├── random_forest/
        │   ├── random_forest_age.joblib
        │   └── random_forest_gender.joblib
        ├── svm/
        │   ├── svm_age.joblib
        │   └── svm_gender.joblib
        └── xgboost/
            ├── xgboost_age.joblib
            └── xgboost_gender.joblib
```

## Technologies and Libraries

- **Python** for data preparation, feature extraction, modeling, and the app.
- **librosa**, **FFmpeg**, and `imageio-ffmpeg` for audio loading, conversion,
  and feature extraction.
- **NumPy**, **Pandas**, and **SciPy** for numerical and tabular data work.
- **scikit-learn** and **XGBoost** for classification and evaluation.
- **joblib** for saved model and preprocessing artifacts.
- **Streamlit** for the Voice Studio user interface.
- **Matplotlib** and **Seaborn** for plots and evaluation visualizations.
- **Jupyter** and **ipykernel** for notebook-based experiments.

## Limitations and Future Improvements

- The final dataset has 299 clips from 51 speakers, and the held-out evaluation
  has only 11 speakers. Results therefore have substantial uncertainty and may
  not generalize to other speakers, recording devices, environments, languages,
  or speech styles.
- Age-group classification is weak in the reported evaluation. The report notes
  that neighboring age groups can have overlapping voice characteristics and
  that the small test set limits conclusions.
- Recording conditions and speaking prompts vary. A larger, more diverse and
  consistently collected dataset would make evaluation more informative.
- The generated comparison CSVs are not fully consistent with the consolidated
  results in the research paper. The result artifacts should be reconciled and
  the experiments rerun from a documented, reproducible configuration before
  making definitive model-selection claims.
- Future work could expand and balance the speaker collection, improve
  speaker-independent validation with more participants, investigate robust
  feature/model choices for age groups, and standardize saved evaluation
  outputs.

Predictions should be interpreted as experimental outputs based on the
project's labels, not as authoritative determinations about a person.

## References

The project report includes a broader bibliography in
`research_paper/main.tex`. Selected references related to the implementation
and methods include:

- S. B. Davis and P. Mermelstein, “Comparison of parametric representations
  for monosyllabic word recognition in continuously spoken sentences,” *IEEE
  Transactions on Acoustics, Speech, and Signal Processing*, vol. 28, no. 4,
  pp. 357–366, 1980. doi: [10.1109/TASSP.1980.1163420](https://doi.org/10.1109/TASSP.1980.1163420).
- M. Li, K. J. Han, and S. Narayanan, “Automatic speaker age and gender
  recognition using acoustic and prosodic level information fusion,” *Computer
  Speech & Language*, vol. 27, no. 1, pp. 151–167, 2013. doi:
  [10.1016/j.csl.2012.01.008](https://doi.org/10.1016/j.csl.2012.01.008).
- M. Mauch and S. Dixon, “pYIN: A fundamental frequency estimator using
  probabilistic threshold distributions,” *Proceedings of ICASSP*, 2014,
  pp. 659–663. doi:
  [10.1109/ICASSP.2014.6853678](https://doi.org/10.1109/ICASSP.2014.6853678).
- B. McFee et al., “librosa: Audio and music signal analysis in Python,”
  *Proceedings of the 14th Python in Science Conference*, 2015, pp. 18–25.
  doi: [10.25080/Majora-7b98e3ed-003](https://doi.org/10.25080/Majora-7b98e3ed-003).
- FFmpeg Developers, [FFmpeg](https://ffmpeg.org/).
- Streamlit Inc., [Streamlit documentation](https://docs.streamlit.io/).
