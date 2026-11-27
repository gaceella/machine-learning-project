"""Voice Studio dashboard. Run with: python -m streamlit run voice_studio.py."""

from base64 import b64decode
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import re
import subprocess

import imageio_ffmpeg
import joblib
import librosa
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier


# Styles
STUDIO_CSS = r'''
:root {
    --studio-paper: #f4f5ef;
    --studio-panel: #fdfdf9;
    --studio-line: #d9dfd4;
    --studio-ink: #202921;
    --studio-metal: #526158;
    --studio-wave: #173b32;
}

[data-testid="stHeader"] { background: var(--studio-paper); }
[data-testid="stDeployButton"] { display: none; }
.stApp {
    background: var(--studio-paper);
    font-family: "Instrument Sans", "Segoe UI", sans-serif;
}

[data-testid="stBaseButton-primary"] {
    background: #245743;
    border-color: #245743;
    color: #fff;
}

[data-testid="stBaseButton-primary"]:hover { background: #1b4735; }
[data-testid="stMainBlockContainer"] {
    max-width: 1280px;
    padding-top: 3.6rem;
    padding-bottom: 1.5rem;
}

.st-key-studio-masthead {
    border-bottom: 1px solid var(--studio-line);
    padding: 0 0 1.1rem;
    margin-bottom: .7rem;
}

.st-key-studio-masthead h1 {
    color: var(--studio-ink);
    font-size: 1.48rem;
    font-weight: 670;
    letter-spacing: -.05em;
    margin: 0;
    padding-block: .2rem;
}

.st-key-studio-navigation a {
    min-height: 44px;
    padding: .55rem .85rem;
    border-radius: 7px;
}

.st-key-studio-navigation a[aria-current="page"] {
    background: #e2eae0;
    color: #245743;
    font-weight: 650;
}

.st-key-studio-welcome {
    background-color: var(--studio-wave);
    background-image: linear-gradient(90deg, #33584a 1px, transparent 1px),
                      linear-gradient(#33584a 1px, transparent 1px);
    background-size: 34px 34px;
    border: 1px solid #31574d;
    border-radius: 13px;
    padding: clamp(1.1rem, 4vw, 3.3rem);
}

.st-key-studio-welcome h2 {
    color: #f8faf3;
    font-size: clamp(2.1rem, 5vw, 4rem);
    letter-spacing: -.06em;
    line-height: 1.06;
}

.st-key-studio-welcome p { color: #e5ede2; }

.st-key-studio-welcome a {
    display: inline-flex;
    width: fit-content;
    min-height: 44px;
    padding: .55rem .9rem;
    margin-top: .6rem;
    background: #daeac7;
    color: #183b31;
    border-radius: 7px;
}

.st-key-studio-welcome a p { color: #183b31; }
.st-key-studio-welcome a:hover { background: #edf5e2; }

.st-key-overview-datasets, .st-key-overview-performance,
.st-key-dataset-source, .st-key-dataset-preview,
.st-key-performance-filters, .st-key-performance-scores, .st-key-performance-matrix,
.st-key-training-source, .st-key-training-evaluation {
    background: var(--studio-panel);
    border-color: var(--studio-line);
    border-radius: 10px;
}

.st-key-studio-intro { padding: 1.15rem 0 .75rem; }
.st-key-studio-intro h2 {
    font-size: clamp(2.25rem, 5.2vw, 4.25rem);
    line-height: 1.05;
    font-weight: 630;
    letter-spacing: -.065em;
    color: var(--studio-ink);
}

.st-key-recording-panel,
.st-key-prediction-panel {
    background: var(--studio-panel);
    border-radius: 10px;
    border-color: var(--studio-line);
}

.st-key-recording-panel h3,
.st-key-prediction-panel h3 {
    font-size: 1.14rem;
    letter-spacing: -.025em;
    padding: .1rem 0;
}

.st-key-recording-panel [data-testid="stFileUploaderDropzone"] {
    background: #edf1e8;
    padding: .75rem;
    border: 1px dashed #c5d1c5;
    border-radius: 8px;
}

.voice-wave {
    height: clamp(150px, 22vw, 235px);
    overflow: hidden;
    position: relative;
    border: 1px solid #31574d;
    border-radius: 7px;
    background-color: var(--studio-wave);
    background-image: linear-gradient(#30564a 1px, transparent 1px),
                      linear-gradient(90deg, #30564a 1px, transparent 1px);
    background-position: center;
    background-size: 28px 28px;
}

.voice-wave::after {
    content: "";
    position: absolute;
    width: 100%;
    top: 50%;
    border-top: 1px solid #577c6b;
}

.voice-wave-bars {
    position: absolute;
    z-index: 1;
    inset: 11% 2.5%;
    display: flex;
    align-items: center;
    gap: clamp(1px, .11vw, 2px);
}

.voice-wave-bars span {
    flex: 1;
    min-width: 0;
    height: var(--peak);
    background: #a0c6ab;
    border-radius: 2px;
}

.voice-wave-empty {
    position: absolute;
    z-index: 1;
    inset: 0;
    margin: auto;
    width: fit-content;
    height: fit-content;
    padding: .55rem .8rem;
    border-radius: 5px;
    color: #e7efe5;
    background: var(--studio-wave);
    font-size: .9rem;
    text-align: center;
}

.st-key-prediction-panel [data-testid="stMetric"] {
    border-bottom: 1px solid var(--studio-line);
    padding: .2rem 0 .95rem;
}

.st-key-prediction-panel [data-testid="stMetricValue"] {
    font-size: clamp(1.85rem, 4vw, 2.75rem);
    letter-spacing: -.05em;
}

.st-key-studio-footer {
    border-top: 1px solid var(--studio-line);
    margin-top: 1rem;
    padding-top: .7rem;
    color: var(--studio-metal);
}

@media (max-width: 740px) {
    [data-testid="stMainBlockContainer"] { padding: 2.75rem 1.1rem 1.5rem; }
    .st-key-studio-masthead [data-testid="stHorizontalBlock"] { flex-wrap: wrap; }
    .st-key-studio-masthead [data-testid="stColumn"] { flex: 1 1 100%; min-width: 0; }
    .st-key-studio-navigation [data-testid="stHorizontalBlock"] { justify-content: flex-start; }
    .st-key-studio-navigation a { padding-inline: .55rem; }
    [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] :is(
        .st-key-recording-panel, .st-key-dataset-source, .st-key-performance-scores, .st-key-training-source)) { flex-wrap: wrap; }
    [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] :is(
        .st-key-recording-panel, .st-key-dataset-source, .st-key-performance-scores, .st-key-training-source)) > [data-testid="stColumn"] {
        flex: 1 1 100%;
        min-width: 0;
    }
    .st-key-studio-intro { padding-top: .45rem; }
}

/* Dashboard box text visibility */
.st-key-overview-datasets,
.st-key-overview-performance,
.st-key-dataset-source,
.st-key-dataset-preview,
.st-key-performance-filters,
.st-key-performance-scores,
.st-key-performance-matrix,
.st-key-training-source,
.st-key-training-evaluation,
.st-key-recording-panel,
.st-key-prediction-panel {
    color: #202921 !important;
}

/* Text and headings inside dashboard boxes */
.st-key-overview-datasets p,
.st-key-overview-performance p,
.st-key-dataset-source p,
.st-key-dataset-preview p,
.st-key-performance-filters p,
.st-key-performance-scores p,
.st-key-performance-matrix p,
.st-key-training-source p,
.st-key-training-evaluation p,
.st-key-recording-panel p,
.st-key-prediction-panel p,
.st-key-recording-panel h3,
.st-key-prediction-panel h3 {
    color: #202921 !important;
}

/* Widget labels and captions */
.stApp [data-testid="stWidgetLabel"],
.stApp [data-testid="stCaptionContainer"],
.stApp [data-testid="stMetricLabel"],
.stApp [data-testid="stMetricValue"] {
    color: #202921 !important;
}

/* Text input fields */
.stApp input,
.stApp textarea {
    color: #202921 !important;
    background-color: #fdfdf9 !important;
}

/* Unselected and secondary buttons */
.stApp button[kind="secondary"] {
    color: #202921 !important;
    background-color: #fdfdf9 !important;
    border: 1px solid #c5d1c5 !important;
}

/* Button text */
.stApp button[kind="secondary"] p,
.stApp button[kind="secondary"] span {
    color: #202921 !important;
}

/* Secondary button hover */
.stApp button[kind="secondary"]:hover {
    background-color: #e2eae0 !important;
    border-color: #aabbaa !important;
}

/* Preserve primary button appearance */
.stApp button[kind="primary"] {
    background-color: #245743 !important;
    border-color: #245743 !important;
    color: #ffffff !important;
}

.stApp button[kind="primary"] p,
.stApp button[kind="primary"] span {
    color: #ffffff !important;
}

/* Dropdown control */
.stApp [data-baseweb="select"] > div {
    background-color: #fdfdf9 !important;
    border-color: #c5d1c5 !important;
}

/* Dropdown selected value and placeholder */
.stApp [data-baseweb="select"] [role="combobox"],
.stApp [data-baseweb="select"] [role="combobox"] *,
.stApp [data-baseweb="select"] input {
    color: #202921 !important;
}

/* Dropdown menu options */
[data-baseweb="popover"] [role="option"] {
    background-color: #fdfdf9 !important;
    color: #202921 !important;
}

/* Dropdown option hover and selection */
[data-baseweb="popover"] [role="option"]:hover,
[data-baseweb="popover"] [aria-selected="true"] {
    background-color: #e2eae0 !important;
    color: #202921 !important;
}

/* File uploader */
.stApp [data-testid="stFileUploaderDropzone"] {
    background-color: #edf1e8 !important;
    color: #202921 !important;
}

.stApp [data-testid="stFileUploaderDropzone"] * {
    color: #202921 !important;
}

/* Segmented controls */
.stApp [data-testid="stSegmentedControl"] button {
    color: #202921 !important;
}

.stApp [data-testid="stSegmentedControl"] button[aria-pressed="false"] {
    background-color: #fdfdf9 !important;
    color: #202921 !important;
}

.stApp [data-testid="stSegmentedControl"] button[aria-pressed="true"] {
    background-color: #e2eae0 !important;
    color: #245743 !important;
}
/* Header text: darker */
[data-testid="stHeader"],
[data-testid="stHeader"] *,
.st-key-studio-masthead,
.st-key-studio-masthead h1,
.st-key-studio-masthead p,
.st-key-studio-masthead span {
    color: #0f1711 !important;
}

.st-key-studio-navigation a,
.st-key-studio-navigation a p,
.st-key-studio-navigation a span {
    color: #0f1711 !important;
}

/* Keep the active nav link's green */
.st-key-studio-navigation a[aria-current="page"],
.st-key-studio-navigation a[aria-current="page"] p,
.st-key-studio-navigation a[aria-current="page"] span {
    color: #245743 !important;
}

/* Unselected buttons in select menus (segmented controls): lighter */
.stApp [data-testid="stSegmentedControl"] button:not([aria-pressed="true"]),
.stApp [data-testid="stBaseButton-segmented_control"] {
    background-color: #fdfdf9 !important;
    border-color: #c5d1c5 !important;
    color: #202921 !important;
}

.stApp [data-testid="stSegmentedControl"] button:not([aria-pressed="true"]) *,
.stApp [data-testid="stBaseButton-segmented_control"] * {
    color: #202921 !important;
}

.stApp [data-testid="stBaseButton-segmented_control"]:hover {
    background-color: #eef3ea !important;
}

/* Selected segmented button keeps its existing look */
.stApp [data-testid="stBaseButton-segmented_controlActive"] {
    background-color: #e2eae0 !important;
    color: #245743 !important;
}

.stApp [data-testid="stBaseButton-segmented_controlActive"] * {
    color: #245743 !important;
}

/* Unselected dropdown options: lighter */
[data-baseweb="popover"] [role="option"][aria-selected="false"] {
    background-color: #fdfdf9 !important;
    color: #202921 !important;
}
/* Segmented control: unselected buttons light with dark text */
.stApp [data-testid="stButtonGroup"],
.stApp [data-testid="stSegmentedControl"] {
    background-color: transparent !important;
}

.stApp [data-testid="stButtonGroup"] button:not([data-testid="stBaseButton-segmented_controlActive"]),
.stApp [data-testid="stSegmentedControl"] button:not([data-testid="stBaseButton-segmented_controlActive"]),
.stApp button[kind="segmented_control"] {
    background-color: #fdfdf9 !important;
    background-image: none !important;
    border-color: #c5d1c5 !important;
    color: #202921 !important;
}

.stApp [data-testid="stButtonGroup"] button:not([data-testid="stBaseButton-segmented_controlActive"]) *,
.stApp [data-testid="stSegmentedControl"] button:not([data-testid="stBaseButton-segmented_controlActive"]) *,
.stApp button[kind="segmented_control"] * {
    color: #202921 !important;
}

.stApp [data-testid="stButtonGroup"] button:not([data-testid="stBaseButton-segmented_controlActive"]):hover,
.stApp button[kind="segmented_control"]:hover {
    background-color: #e2eae0 !important;
}

/* Header navigation links: add a background */
.st-key-studio-navigation a:not([aria-current="page"]) {
    background-color: #fdfdf9 !important;
    border: 1px solid #c5d1c5;
}

.st-key-studio-navigation a:not([aria-current="page"]):hover {
    background-color: #e2eae0 !important;
}
/* Selected segmented button: restore highlight (covers different Streamlit versions) */
.stApp.stApp [data-testid="stButtonGroup"] button[aria-checked="true"],
.stApp.stApp [data-testid="stButtonGroup"] button[aria-pressed="true"],
.stApp.stApp [data-testid="stButtonGroup"] button[aria-selected="true"],
.stApp.stApp [data-testid="stButtonGroup"] button[kind="segmented_controlActive"],
.stApp.stApp [data-testid="stButtonGroup"] button[data-testid="stBaseButton-segmented_controlActive"],
.stApp.stApp [data-testid="stSegmentedControl"] button[aria-checked="true"],
.stApp.stApp [data-testid="stSegmentedControl"] button[aria-pressed="true"],
.stApp.stApp [data-testid="stSegmentedControl"] button[kind="segmented_controlActive"],
.stApp.stApp button[kind="segmented_controlActive"],
.stApp.stApp button[data-testid="stBaseButton-segmented_controlActive"] {
    background-color: #e2eae0 !important;
    background-image: none !important;
    border-color: #245743 !important;
    color: #245743 !important;
}

.stApp.stApp [data-testid="stButtonGroup"] button[aria-checked="true"] *,
.stApp.stApp [data-testid="stButtonGroup"] button[aria-pressed="true"] *,
.stApp.stApp [data-testid="stButtonGroup"] button[aria-selected="true"] *,
.stApp.stApp [data-testid="stButtonGroup"] button[kind="segmented_controlActive"] *,
.stApp.stApp [data-testid="stSegmentedControl"] button[aria-checked="true"] *,
.stApp.stApp [data-testid="stSegmentedControl"] button[aria-pressed="true"] *,
.stApp.stApp [data-testid="stSegmentedControl"] button[kind="segmented_controlActive"] *,
.stApp.stApp button[kind="segmented_controlActive"] *,
.stApp.stApp button[data-testid="stBaseButton-segmented_controlActive"] * {
    color: #245743 !important;
}
'''


# Project files, prediction, and evaluation
# Project files, prediction, and evaluation
APP_DIR = Path(__file__).resolve().parent      # .../application
ROOT = APP_DIR.parent                          # .../Group_1_Project_A
MODELS = ROOT / 'src' / 'models'
FEATURES_CSV = ROOT / 'dataset' / 'processed' / 'features.csv'
SPLIT_CSV = ROOT / 'results' / 'metrics' / 'split_info.csv'
NOTEBOOK = ROOT / 'src' / 'complete_notebook' / 'project_notebook_final.ipynb'
SAMPLE_WAV = APP_DIR / 'assets' / 'sample.wav'

LABELS = {'Gender': ('Female', 'Male'), 'Age group': ('Teen', 'Young', 'Mid', 'Senior')}
TARGETS = {'Gender': 'gender', 'Age group': 'age_group'}
FILES = {
    'Logistic Regression': (MODELS / 'logistic_regression' / 'logistic_regression_gender.joblib',
                            MODELS / 'logistic_regression' / 'logistic_regression_age_group.joblib'),
    'SVM': (MODELS / 'svm' / 'svm_gender.joblib', MODELS / 'svm' / 'svm_age.joblib'),
    'Decision Tree': (MODELS / 'decision_tree' / 'decision_tree_gender.joblib',
                      MODELS / 'decision_tree' / 'decision_tree_age.joblib'),
    'Random Forest': (MODELS / 'random_forest' / 'random_forest_gender.joblib',
                      MODELS / 'random_forest' / 'random_forest_age.joblib'),
    'XGBoost': (MODELS / 'xgboost' / 'xgboost_gender.joblib', MODELS / 'xgboost' / 'xgboost_age.joblib'),
}


def read_feature_columns():
    return json.loads((MODELS / 'preprocessing' / 'feature_columns.json').read_text(encoding='utf-8'))

def available(model):
    return all((filename).is_file() for filename in FILES[model])


def load_predictors(model):
    return tuple(joblib.load(filename) for filename in FILES[model])


def feature_frame(data, columns):
    missing = [name for name in columns if name not in data.columns]
    if missing:
        raise ValueError(f'Missing feature columns: {", ".join(missing[:5])}. The CSV needs all {len(columns)} acoustic features.')
    frame = data.loc[:, columns].apply(pd.to_numeric, errors='coerce')
    if frame.empty or not np.isfinite(frame.to_numpy()).all():
        raise ValueError('Use at least one row with finite numeric values in every acoustic feature column.')
    return frame


def predict_codes(model, predictors, raw, scaler):
    gender, age = predictors
    inputs = raw if model == 'Logistic Regression' else pd.DataFrame(
        scaler.transform(raw), index=raw.index, columns=raw.columns)
    if model == 'SVM':
        inputs = inputs.to_numpy()
        gender_scores = inputs @ gender['w'] + gender['b']
        age_scores = inputs @ age['W'].T + age['b']
        return {'Gender': (gender_scores >= 0).astype(int), 'Age group': age_scores.argmax(axis=1)}
    return {'Gender': gender.predict(inputs).astype(int), 'Age group': age.predict(inputs).astype(int)}


def decode(codes):
    return {target: [LABELS[target][value] for value in values] for target, values in codes.items()}


def evaluate(test, codes):
    result = {}
    for target, values in codes.items():
        labels = list(range(len(LABELS[target])))
        actual = test[TARGETS[target]].map({name: i for i, name in enumerate(LABELS[target])})
        result[target] = {
            'accuracy': accuracy_score(actual, values),
            'macro_f1': f1_score(actual, values, average='macro', labels=labels, zero_division=0),
            'matrix': confusion_matrix(actual, values, labels=labels),
        }
    return result


def saved_forest_evaluation():
    notebook = json.loads(NOTEBOOK.read_text(encoding='utf-8'))    
    result = {}
    for target, suffix in [('Gender', 'gender'), ('Age group', 'age')]:
        score_text = ''
        matrix_image = None
        for cell in notebook['cells']:
            for output in cell.get('outputs', []):
                printed = ''.join(output.get('text', ''))
                if f'Random Forest - {target} (test set)' in printed:
                    score_text += printed
                source = ''.join(cell.get('source', []))
                if f'ConfusionMatrixDisplay.from_predictions(y_test_{suffix}, rf_{suffix}_pred' in source:
                    image = output.get('data', {}).get('image/png')
                    if image:
                        matrix_image = b64decode(''.join(image))
        accuracy = re.search(r'Accuracy\s*:\s*(\d+\.\d+)', score_text)
        macro_f1 = re.search(r'F1-score\s*:\s*(\d+\.\d+)', score_text)
        if accuracy and macro_f1:
            result[target] = {'accuracy': float(accuracy[1]), 'macro_f1': float(macro_f1[1]),
                              'image': matrix_image}
    return result


# Audio conversion, waveform, and acoustic features
SAMPLE_RATE = 16000
MAX_DURATION = 45


def waveform_envelope(contents):
    rate = 4000
    command = [imageio_ffmpeg.get_ffmpeg_exe(), '-nostdin', '-v', 'error',
               '-protocol_whitelist', 'pipe', '-i', 'pipe:0', '-map', '0:a:0',
               '-ac', '1', '-ar', str(rate), '-t', str(MAX_DURATION), '-f', 's16le', 'pipe:1']
    try:
        response = subprocess.run(command, input=contents, capture_output=True, timeout=15)
    except subprocess.TimeoutExpired:
        return [], 0
    if response.returncode != 0 or not response.stdout:
        return [], 0
    samples = np.frombuffer(response.stdout, dtype='<i2').astype(float)
    groups = np.array_split(samples, min(len(samples), 136))
    peaks = [float(np.max(np.abs(group))) for group in groups]
    maximum = max(max(peaks), 1)
    return [peak / maximum for peak in peaks], len(samples) / rate


def get_features(path):
    y, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    if not y.size:
        raise ValueError('The recording is empty.')
    f = {"duration_sec": len(y) / SAMPLE_RATE}

    y, _ = librosa.effects.trim(y, top_db=30)
    y = y / (np.max(np.abs(y)) + 1e-9)


    pitch, voiced, _ = librosa.pyin(y, fmin=60, fmax=600, sr=SAMPLE_RATE,
                                    frame_length=1024, hop_length=256)
    p = pitch[~np.isnan(pitch)]
    f["voiced_fraction"] = float(np.mean(voiced))
    if len(p) >= 5:
        low, high = np.percentile(p, [5, 95])
        f["f0_mean"] = p.mean()
        f["f0_median"] = np.median(p)
        f["f0_std"] = p.std()
        f["f0_p5"] = low
        f["f0_p95"] = high
        f["f0_range"] = high - low
    else:
        for name in ["f0_mean", "f0_median", "f0_std", "f0_p5", "f0_p95", "f0_range"]:
            f[name] = np.nan


    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
    db = 20 * np.log10(rms + 1e-6)
    f["rms_db_mean"] = db.mean()
    f["rms_db_std"] = db.std()
    f["rms_db_max"] = db.max()


    zcr = librosa.feature.zero_crossing_rate(y, frame_length=1024, hop_length=256)[0]
    f["zcr_mean"] = zcr.mean()
    f["zcr_std"] = zcr.std()


    spec = np.abs(librosa.stft(y, n_fft=1024, hop_length=256))
    centroid = librosa.feature.spectral_centroid(S=spec, sr=SAMPLE_RATE)[0]
    bandwidth = librosa.feature.spectral_bandwidth(S=spec, sr=SAMPLE_RATE)[0]
    rolloff = librosa.feature.spectral_rolloff(S=spec, sr=SAMPLE_RATE)[0]
    flatness = librosa.feature.spectral_flatness(S=spec)[0]
    f["centroid_mean"], f["centroid_std"] = centroid.mean(), centroid.std()
    f["bandwidth_mean"], f["bandwidth_std"] = bandwidth.mean(), bandwidth.std()
    f["rolloff_mean"], f["rolloff_std"] = rolloff.mean(), rolloff.std()
    f["flatness_mean"] = flatness.mean()


    mfcc = librosa.feature.mfcc(y=y, sr=SAMPLE_RATE, n_mfcc=13, n_fft=1024, hop_length=256)
    for i in range(13):
        f[f"mfcc{i + 1}_mean"] = mfcc[i].mean()
        f[f"mfcc{i + 1}_std"] = mfcc[i].std()
    return f


def recording_features(contents, suffix, columns):
    with TemporaryDirectory(prefix='voice_dashboard_') as folder:
        source = Path(folder) / ('recording' + suffix)
        target = Path(folder) / 'mono.wav'
        source.write_bytes(contents)
        command = [
            imageio_ffmpeg.get_ffmpeg_exe(), '-nostdin', '-v', 'error',
            '-protocol_whitelist', 'file,pipe', '-i', str(source), '-map', '0:a:0',
            '-ac', '1', '-ar', str(SAMPLE_RATE), '-c:a', 'pcm_s16le',
            '-t', str(MAX_DURATION + 1), str(target),
        ]
        try:
            status = subprocess.run(command, capture_output=True, timeout=30)
        except subprocess.TimeoutExpired as error:
            raise ValueError('Audio conversion timed out. Try a shorter WAV or MP3.') from error
        if status.returncode != 0 or not target.is_file():
            raise ValueError('The recording could not be decoded. Try a WAV or MP3.')
        if target.stat().st_size > MAX_DURATION * SAMPLE_RATE * 2 + 256:
            raise ValueError(f'Trim the recording to {MAX_DURATION} seconds or less.')
        values = get_features(target)

    if set(values) != set(columns):
        raise ValueError('The recording features do not match the saved feature schema.')
    row = pd.DataFrame([values], columns=columns)
    if not np.isfinite(row.to_numpy()).all():
        raise ValueError('The recording needs a few seconds of clear voiced speech.')
    return row


# Training on an uploaded dataset
TRAINING_COLUMNS = ['speaker_id', *TARGETS.values()]


def prepare_training(data, columns):
    for column in TRAINING_COLUMNS:
        if column not in data:
            raise ValueError(f'Training CSVs need a {column} column.')
    features = feature_frame(data, columns)
    metadata = data[TRAINING_COLUMNS].astype('string').apply(lambda values: values.str.strip())
    if metadata.isna().any().any() or metadata.eq('').any().any():
        raise ValueError('Every row needs a speaker ID, gender label, and age group.')
    targets = {}
    for target, column in TARGETS.items():
        names = {name.casefold(): name for name in LABELS[target]}
        metadata[column] = metadata[column].str.casefold().map(names)
        if metadata[column].isna().any():
            raise ValueError(f'{column} must use these labels: {", ".join(LABELS[target])}.')
        inconsistent = metadata.groupby('speaker_id')[column].nunique().gt(1)
        if inconsistent.any():
            raise ValueError(f'Each speaker ID must have a consistent {column} label.')
        counts = metadata.groupby(column)['speaker_id'].nunique()
        if (counts.reindex(LABELS[target], fill_value=0) < 2).any():
            raise ValueError(f'Supply at least two distinct speakers for each {target.lower()} label.')
        targets[target] = metadata[column].map({label: i for i, label in enumerate(LABELS[target])})
    return features, metadata, targets


def train_on_upload(data, columns, model):
    features, metadata, targets = prepare_training(data, columns)
    splitter = GroupShuffleSplit(n_splits=80, test_size=.25, random_state=42)
    for train, test in splitter.split(features, groups=metadata['speaker_id']):
        if all(y.iloc[train].nunique() == y.iloc[test].nunique() == len(LABELS[target])
               for target, y in targets.items()):
            break
    else:
        raise ValueError('Add more speakers so each label can appear in both speaker groups.')

    constructors = {
        'Logistic Regression': lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        'SVM': lambda: make_pipeline(StandardScaler(), SVC()),
        'Decision Tree': lambda: DecisionTreeClassifier(max_depth=6, random_state=42),
        'Random Forest': lambda: RandomForestClassifier(n_estimators=120, random_state=42, n_jobs=2),
        'XGBoost': lambda: XGBClassifier(n_estimators=120, max_depth=4, random_state=42, n_jobs=2),
    }
    fitted, codes = {}, {}
    for target, y in targets.items():
        estimator = constructors[model]()
        estimator.fit(features.iloc[train], y.iloc[train])
        fitted[target] = estimator
        codes[target] = estimator.predict(features.iloc[test]).astype(int)
    return {
        'model': model,
        'predictors': fitted,
        'metrics': evaluate(metadata.iloc[test], codes),
        'training_clips': len(train),
        'held_out_clips': len(test),
        'training_speakers': metadata.iloc[train]['speaker_id'].nunique(),
        'held_out_speakers': metadata.iloc[test]['speaker_id'].nunique(),
    }


# Streamlit pages and navigation
st.set_page_config(page_title='Voice Studio', layout='wide')
st.html(f'<style>{STUDIO_CSS}</style>')


@st.cache_data
def project_data():
    dataset = pd.read_csv(FEATURES_CSV)
    split = pd.read_csv(SPLIT_CSV)
    held_out = split.loc[split['set'] == 'test', 'speaker_id']
    return dataset, dataset.loc[dataset['speaker_id'].isin(held_out)]


@st.cache_resource
def scaler():
    return joblib.load(MODELS / 'preprocessing' / 'scaler.joblib')

@st.cache_resource
def predictors(model):
    return load_predictors(model)


@st.cache_data
def held_out_evaluation(model, test, columns):
    if model == 'Random Forest' and not available(model):
        return saved_forest_evaluation()
    inputs = feature_frame(test, columns)
    return evaluate(test, predict_codes(model, predictors(model), inputs, scaler()))


def output_labels(model, inputs):
    trained = st.session_state.get('trained_model')
    if trained and model == session_model_name(trained):
        codes = {name: estimator.predict(inputs).astype(int)
                 for name, estimator in trained['predictors'].items()}
        return decode(codes)
    return decode(predict_codes(model, predictors(model), inputs, scaler()))


@st.cache_data(max_entries=8, ttl=600, show_spinner=False)
def waveform(content):
    return waveform_envelope(content)


def recording_display(content):
    peaks, duration = [], 0
    if content:
        try:
            peaks, duration = waveform(content)
        except (OSError, TimeoutError, RuntimeError):
            pass
    if peaks:
        bars = ''.join(f'<span style="--peak:{max(2, peak ** .67 * 100):.1f}%"></span>' for peak in peaks)
        layer = f'<div class="voice-wave-bars" aria-hidden="true">{bars}</div>'
        label = f'Waveform for the first {duration:.1f} seconds'
    else:
        label = 'Waveform unavailable for this file' if content else 'Add a recording to see its waveform'
        layer = f'<div class="voice-wave-empty">{label}</div>'
    st.html(f'<div class="voice-wave" role="img" aria-label="{label}">{layer}</div>')


def page_heading(title, description):
    with st.container(key='studio-intro'):
        st.header(title)
        st.caption(description)


def session_model_name(trained):
    return f'{trained["model"]} · Uploaded dataset'


def prediction_available(model):
    trained = st.session_state.get('trained_model')
    if trained and model == session_model_name(trained):
        return True
    return available(model)


def choose_model(project_only=False):
    options = list(FILES)
    trained = st.session_state.get('trained_model')
    if trained and not project_only:
        options.append(session_model_name(trained))
    label = 'Project model' if project_only else 'Model'
    return st.selectbox(label, options)


def overview_page():
    dataset, test = project_data()
    with st.container(key='studio-welcome', border=True):
        st.header('Analyze a voice recording')
        st.write('Upload a recording, choose a model, and see its gender and age-group predictions.')
        st.page_link(analyze, label='Open audio studio', icon=':material/arrow_outward:')

    clips, speakers, models, held_out = st.columns(4, gap='small')
    for panel, label, value in [
        (clips, 'Project clips', len(dataset)),
        (speakers, 'Project speakers', dataset['speaker_id'].nunique()),
        (models, 'Models for prediction', sum(available(name) for name in FILES)),
        (held_out, 'Held-out clips', len(test)),
    ]:
        with panel.container(border=True):
            st.metric(label, value)

    data_card, performance_card = st.columns(2, gap='medium')
    with data_card.container(key='overview-datasets', border=True):
        st.subheader('Datasets')
        st.write('Browse the project splits, run predictions on a feature CSV, or train a session model from labeled data.')
        st.page_link(datasets, label='Open datasets', icon=':material/arrow_forward:')
    with performance_card.container(key='overview-performance', border=True):
        st.subheader('Model performance')
        st.write('Compare accuracy, macro F1 and confusion matrices on the project’s held-out speakers.')
        st.page_link(performance, label='View performance', icon=':material/arrow_forward:')


def analyze_page(columns):
    page_heading('Audio studio', 'Record with your microphone or upload a clip to try a model.')
    studio, prediction = st.columns([2.15, 1], gap='medium')
    result, inputs = None, None
    with studio.container(key='recording-panel', border=True):
        st.subheader('Recording')
        sample = SAMPLE_WAV
        sources = ['Upload', 'Microphone']
        if sample.is_file():
            sources.append('Sample')
        source = st.segmented_control('Audio source', sources, default='Upload') or 'Upload'
        content, suffix, media_type = b'', '', ''
        if source == 'Microphone':
            recording = st.audio_input('Record your voice', sample_rate=SAMPLE_RATE)
            if recording:
                content, suffix = recording.getvalue(), '.wav'
        elif source == 'Sample':
            content = sample.read_bytes()
            suffix, media_type = '.wav', 'audio/wav'
            st.caption('Sample recording · Synthesized speech')
        else:
            recording = st.file_uploader('Choose recording', type=['wav', 'mp3', 'm4a', 'flac', 'ogg', 'webm'])
            if recording:
                content = recording.getvalue()
                suffix = Path(recording.name).suffix.lower()
                media_type = recording.type
        recording_display(content)
        if content and media_type:
            st.audio(content, format=media_type)
        model = choose_model()
        if st.button('Analyze recording', type='primary', disabled=not content or not prediction_available(model)):
            try:
                with st.spinner('Extracting features and running the fitted models…'):
                    inputs = recording_features(content, suffix, columns)
                    result = output_labels(model, inputs)
            except (ValueError, OSError, RuntimeError) as error:
                st.error(str(error))
        st.caption('One speaker · up to 45 seconds')

    with prediction.container(key='prediction-panel', border=True):
        st.subheader('Prediction')
        st.metric('Predicted gender', result['Gender'][0] if result else '—')
        st.metric('Predicted age group', result['Age group'][0] if result else '—')
        if result:
            st.caption(f'{model} · {inputs.iloc[0]["duration_sec"]:.1f}-second recording')
        elif not prediction_available(model):
            st.caption('Live Random Forest predictions require the two fitted model files.')
        else:
            st.caption('Analyze a recording to see both results.')


def dataset_page(dataset, test, columns):
    page_heading('Datasets', 'Inspect the project data or run a model on your own acoustic features.')
    source, preview = st.columns([1, 2.1], gap='medium')
    with source.container(key='dataset-source', border=True):
        st.subheader('Data source')
        selected = st.selectbox('Dataset', ['Project dataset', 'Project training split', 'Project held-out split',
                                            'Upload a feature CSV'])
        if selected == 'Upload a feature CSV':
            uploaded = st.file_uploader('Feature CSV', type=['csv'])
            st.download_button('Download feature template', pd.DataFrame(columns=columns).to_csv(index=False),
                               file_name='voice_feature_template.csv', mime='text/csv', on_click='ignore')
            if uploaded is None:
                st.caption(f'Include all {len(columns)} acoustic feature columns.')
                return
            try:
                data = pd.read_csv(BytesIO(uploaded.getvalue()))
            except (ValueError, UnicodeError) as error:
                st.error(f'The CSV could not be read: {error}')
                return
        else:
            data = {'Project dataset': dataset, 'Project training split': dataset.drop(test.index),
                    'Project held-out split': test}[selected]
        try:
            inputs = feature_frame(data, columns)
        except ValueError as error:
            st.error(str(error))
            return
        model = choose_model()
        run = st.button('Run predictions', type='primary', disabled=not prediction_available(model))
        if not prediction_available(model):
            st.caption('Live Random Forest predictions require the two fitted model files.')

    with preview.container(key='dataset-preview', border=True):
        st.subheader('Feature preview')
        st.caption(f'{len(data):,} clips · showing the first 12 rows')
        st.dataframe(data.head(12), hide_index=True)
        if run:
            try:
                result = pd.DataFrame(output_labels(model, inputs))
            except (ValueError, OSError, RuntimeError) as error:
                st.error(str(error))
                return
            result.index = pd.RangeIndex(1, len(result) + 1, name='Clip')
            st.subheader('Predictions')
            st.dataframe(result)
            st.download_button('Download predictions', result.to_csv().encode('utf-8'),
                               file_name='voice_predictions.csv', mime='text/csv', on_click='ignore')


def performance_page(test, columns):
    page_heading('Model performance', f'Compare models on {len(test)} clips from '
                 f'{test["speaker_id"].nunique()} held-out speakers.')
    with st.container(key='performance-filters', border=True):
        task, model_picker = st.columns(2, gap='medium')
        target = task.selectbox('Prediction target', list(LABELS))
        with model_picker:
            model = choose_model(project_only=True)
    rows, selected = [], None
    for name in FILES:
        try:
            stats = held_out_evaluation(name, test, columns).get(target)
        except (FileNotFoundError, ValueError, OSError, RuntimeError) as error:
            st.warning(f'{name}: {error}')
            continue
        if stats is None:
            continue
        rows.append({'Model': name, 'Accuracy': stats['accuracy'], 'Macro F1': stats['macro_f1']})
        if name == model:
            selected = stats

    scores, confusion = st.columns([1.4, 1], gap='medium')
    with scores.container(key='performance-scores', border=True):
        st.subheader('Held-out scores')
        if rows:
            comparison = pd.DataFrame(rows)
            st.bar_chart(comparison, x='Model', y=['Accuracy', 'Macro F1'], stack=False,
                         horizontal=True, color=['#285946', '#80A492'])
            st.dataframe(comparison.style.format({'Accuracy': '{:.1%}', 'Macro F1': '{:.1%}'}), hide_index=True)

    with confusion.container(key='performance-matrix', border=True):
        st.subheader('Confusion matrix')
        st.caption(f'{model} · {target}')
        if selected is None:
            st.info('No saved evaluation is available for this model.')
        elif 'matrix' in selected:
            display_matrix(selected['matrix'], target)
        elif selected['image']:
            st.image(selected['image'], caption='Saved evaluation from the original notebook')


def display_matrix(matrix, target):
    fig, axis = plt.subplots(figsize=(5, 3.6), layout='constrained')
    ConfusionMatrixDisplay(matrix, display_labels=LABELS[target]).plot(ax=axis, colorbar=False, cmap='Greens')
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


def training_page():
    page_heading('Train on a dataset', 'Fit gender and age-group classifiers from a labeled feature CSV.')
    columns = read_feature_columns()
    controls, evaluation = st.columns([1, 1.65], gap='medium')
    with controls.container(key='training-source', border=True):
        st.subheader('Training setup')
        uploaded = st.file_uploader('Labeled training CSV', type=['csv'])
        st.caption('Include the 46 acoustic features plus speaker_id, gender, and age_group.')
        st.download_button('Download training template', pd.DataFrame(columns=TRAINING_COLUMNS + columns).to_csv(index=False),
                           file_name='voice_training_template.csv', mime='text/csv', on_click='ignore')
        model = st.selectbox('Training algorithm', list(FILES))
        if st.button('Train models', type='primary', disabled=uploaded is None):
            try:
                data = pd.read_csv(BytesIO(uploaded.getvalue()), dtype={'speaker_id': 'string'})
                with st.spinner('Training two classifiers and evaluating on held-out speakers…'):
                    trained = train_on_upload(data, columns, model)
                trained['dataset'] = uploaded.name
                st.session_state.trained_model = trained
            except (ValueError, OSError, RuntimeError) as error:
                st.error(str(error))

    with evaluation.container(key='training-evaluation', border=True):
        st.subheader('Training results')
        trained = st.session_state.get('trained_model')
        if not trained:
            st.caption('Upload a labeled dataset and choose an algorithm to get started.')
            return
        st.write(f'{trained["model"]} · {trained["dataset"]}')
        st.caption(f'{trained["training_clips"]} training clips / {trained["training_speakers"]} speakers · '
                   f'{trained["held_out_clips"]} held-out clips / {trained["held_out_speakers"]} speakers')
        target = st.selectbox('Training evaluation target', list(LABELS))
        result = trained['metrics'][target]
        accuracy, f1 = st.columns(2)
        accuracy.metric('Accuracy', f'{result["accuracy"]:.1%}')
        f1.metric('Macro F1', f'{result["macro_f1"]:.1%}')
        display_matrix(result['matrix'], target)
        st.caption('Select the uploaded-dataset model in Audio studio or Datasets to use it during this session.')


def audio_workspace():
    analyze_page(read_feature_columns())


def dataset_workspace():
    dataset, test = project_data()
    dataset_page(dataset, test, read_feature_columns())


def performance_workspace():
    _, test = project_data()
    performance_page(test, read_feature_columns())


overview = st.Page(overview_page, title='Overview', default=True)
analyze = st.Page(audio_workspace, title='Audio studio', url_path='analyze')
datasets = st.Page(dataset_workspace, title='Datasets', url_path='datasets')
performance = st.Page(performance_workspace, title='Model performance', url_path='performance')
training = st.Page(training_page, title='Train', url_path='train')
pages = [overview, analyze, datasets, performance, training]
active_page = st.navigation(pages, position='hidden')

with st.container(key='studio-masthead'):
    brand, menu = st.columns([1, 2.6], gap='medium', vertical_alignment='center')
    brand.title('Voice Studio')
    with menu.container(key='studio-navigation', horizontal=True, horizontal_alignment='right'):
        for item in pages:
            st.page_link(item, label=item.title, width='content')

active_page.run()
