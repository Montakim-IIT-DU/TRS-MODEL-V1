"""
Run: python generate_full_colab.py
Outputs: TRS_Full_Colab.ipynb
Uses actual project source code (import-based, not inlined).
All 8 pipeline stages + CTGAN + Optuna + Rule Engine + Live Widget.
"""
import json

def md(source):
    lines = source.split('\n')
    return {
        "cell_type": "markdown", "metadata": {},
        "source": [l + '\n' for l in lines[:-1]] + ([lines[-1]] if lines[-1] else [])
    }

def code(source):
    lines = source.split('\n')
    return {
        "cell_type": "code", "execution_count": None,
        "metadata": {}, "outputs": [],
        "source": [l + '\n' for l in lines[:-1]] + ([lines[-1]] if lines[-1] else [])
    }

cells = []

# ─────────────────────────────────────────────────────────────────────────────
# CELL 1 — Title
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md(r"""# 🏦 TRS — Full Pipeline on Google Colab
## Production-grade AML Transaction Risk Scoring · All 8 Stages · Real Source Code

| Stage | Module | Description |
|---|---|---|
| **0** | `csv_adapter.py` | Dataset.csv → internal Parquet |
| **1** | `data/loader.py` | Load & validate data |
| **2** | `data/splitter.py` | Temporal 70/15/15 split + StandardScaler |
| **3** | `data/synthetic.py` | CTGAN synthetic augmentation *(optional)* |
| **4** | `features/engineer.py` | Build 41 AML features |
| **5** | `models/xgboost_model.py` | XGBoost + Optuna *(optional)* |
| **6** | `models/autoencoder.py` | PyTorch unsupervised anomaly detector |
| **7** | `ensemble/scorer.py` | scipy weight calibration |
| **🎯** | `serving/score_transaction.py` | Interactive live scoring widget |

> **Before running**: zip your `TRS MODEL` folder → upload to Google Drive as `TRS_MODEL.zip`"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 2 — Drive + Unzip
# ─────────────────────────────────────────────────────────────────────────────
cells.append(code(r"""# @title 🗂️ Step 1 — Mount Google Drive & Unzip Project
# ─── How to prepare ──────────────────────────────────────────────────────────
# 1. On Windows: right-click your "TRS MODEL" folder
#    → "Send to" → "Compressed (zipped) folder"  → rename to TRS_MODEL.zip
# 2. Upload TRS_MODEL.zip to Google Drive (My Drive root)
# 3. Run this cell
# ─────────────────────────────────────────────────────────────────────────────

from google.colab import drive
drive.mount('/content/drive')

import zipfile, os, sys, glob

ZIP_PATH   = '/content/drive/MyDrive/TRS_MODEL.zip'   # ← update if different
EXTRACT_TO = '/content/trs'

# Extract only once per session
if not glob.glob(f'{EXTRACT_TO}/**/src', recursive=True):
    print(f'Extracting {ZIP_PATH} ...')
    with zipfile.ZipFile(ZIP_PATH, 'r') as z:
        z.extractall(EXTRACT_TO)
    print('Extraction complete.')
else:
    print('Already extracted — skipping.')

# Find project root (handles single nested folder created by Windows zip)
src_dirs = glob.glob(f'{EXTRACT_TO}/**/src', recursive=True)
PROJECT_ROOT = os.path.dirname(src_dirs[0]) if src_dirs else EXTRACT_TO

os.chdir(PROJECT_ROOT)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

print(f'\nProject root : {PROJECT_ROOT}')
print(f'Contents     : {sorted(os.listdir(PROJECT_ROOT))}')"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 3 — Install dependencies
# ─────────────────────────────────────────────────────────────────────────────
cells.append(code(r"""# @title 📦 Step 2 — Install Dependencies  (~2 min base, ~12 min with SDV)
# Set INSTALL_SDV=True only if you want to run Stage 3 (CTGAN)
INSTALL_SDV = False   # @param {type:"boolean"}

import subprocess, sys

print('Installing base packages...')
base = [
    'xgboost', 'optuna', 'scikit-learn', 'torch', 'shap',
    'plotly', 'ipywidgets', 'mlflow', 'loguru', 'joblib',
    'pyarrow', 'scipy', 'fastapi', 'uvicorn', 'pydantic',
]
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q'] + base, check=True)

if INSTALL_SDV:
    print('Installing sdv (CTGAN) — this takes ~10 minutes...')
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'sdv'], check=True)

from IPython.display import HTML
display(HTML('<h3 style="color:#388E3C">✅ All dependencies installed</h3>'))"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 4 — Import project modules + load config
# ─────────────────────────────────────────────────────────────────────────────
cells.append(code(r"""# @title ⚙️ Step 3 — Import Project Modules & Configure Paths
import os, yaml, mlflow
import numpy as np
import pandas as pd
from pathlib import Path
from loguru import logger

# ── Load config ───────────────────────────────────────────────────────────────
with open('config.yaml') as f:
    cfg = yaml.safe_load(f)

# Patch relative paths → absolute (config.yaml uses relative paths)
ROOT = Path(os.getcwd())
cfg['paths']['raw_data']      = str(ROOT / cfg['paths']['raw_data'])
cfg['paths']['processed_dir'] = str(ROOT / cfg['paths']['processed_dir'])
cfg['paths']['models_dir']    = str(ROOT / cfg['paths']['models_dir'])
cfg['paths']['synthetic_dir'] = str(ROOT / cfg['paths']['synthetic_dir'])
cfg['paths']['logs_dir']      = str(ROOT / cfg['paths']['logs_dir'])

# MLflow — SQLite backend (stored in project root)
MLF_URI = f'sqlite:///{ROOT}/mlruns.db'
cfg['paths']['mlruns_dir'] = MLF_URI
mlflow.set_tracking_uri(MLF_URI)

# Create output directories
Path(cfg['paths']['raw_data']).parent.mkdir(parents=True, exist_ok=True)
for key in ['processed_dir', 'models_dir', 'synthetic_dir', 'logs_dir']:
    Path(cfg['paths'][key]).mkdir(parents=True, exist_ok=True)

# ── Import every project module ───────────────────────────────────────────────
from src.data.csv_adapter     import save_as_parquet, load_and_adapt
from src.data.loader          import DataLoader
from src.data.splitter        import TemporalSplitter, FEATURE_COLS, CONTINUOUS_COLS
from src.features.engineer    import FeatureEngineer, get_feature_matrix, FEATURE_COLS_ORDERED
from src.models.xgboost_model import XGBoostTRSModel
from src.models.autoencoder   import AutoencoderAnomalyDetector
from src.ensemble.scorer      import EnsembleScorer
from src.rules.engine         import RuleEngine

print('All project modules imported successfully.')
print(f'  raw_data     : {cfg["paths"]["raw_data"]}')
print(f'  models_dir   : {cfg["paths"]["models_dir"]}')
print(f'  processed_dir: {cfg["paths"]["processed_dir"]}')
print(f'  MLflow URI   : {MLF_URI}')
print(f'  Feature cols : {len(FEATURE_COLS)} features')"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 5 — Upload CSV
# ─────────────────────────────────────────────────────────────────────────────
cells.append(code(r"""# @title 📂 Step 4 — Provide Dataset.csv Path
# Option A: already uploaded to Drive alongside the ZIP
CSV_PATH = '/content/drive/MyDrive/Dataset.csv'   # ← update if stored elsewhere

# Option B: upload manually right now (uncomment the 3 lines below)
# from google.colab import files as colab_files
# uploaded = colab_files.upload()
# CSV_PATH = list(uploaded.keys())[0]

import os
if not os.path.exists(CSV_PATH):
    raise FileNotFoundError(f'Dataset.csv not found at: {CSV_PATH}\n'
                            'Update CSV_PATH above or use Option B to upload manually.')

size_mb = os.path.getsize(CSV_PATH) / 1e6
print(f'Dataset.csv found: {CSV_PATH}  ({size_mb:.1f} MB)')"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 6 — Stage 0
# ─────────────────────────────────────────────────────────────────────────────
cells.append(code(r"""# @title 🔄 Stage 0 — CSV → Parquet Conversion
# csv_adapter.py handles: timestamp parsing (MM/DD/YYYY), column mapping,
# country risk scores, payment type normalization, label extraction.

PARQUET_OUT = cfg['paths']['raw_data']
print(f'Input  : {CSV_PATH}')
print(f'Output : {PARQUET_OUT}')
print()

# End any leftover active run (safe to re-run this cell)
if mlflow.active_run():
    mlflow.end_run()

mlflow.start_run(run_name='trs_full_colab')
RUN_ID = mlflow.active_run().info.run_id
try: mlflow.log_param('csv_source', CSV_PATH)
except Exception: pass

save_as_parquet(CSV_PATH, PARQUET_OUT)
print(f'\nMLflow run ID: {RUN_ID}')"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 7 — Stage 1
# ─────────────────────────────────────────────────────────────────────────────
cells.append(code(r"""# @title 📊 Stage 1 — Load & Validate Data
loader  = DataLoader(cfg)
df_raw  = loader.load(PARQUET_OUT)

n_total   = len(df_raw)
n_sus     = (df_raw['label'] == 1).sum()
n_normal  = n_total - n_sus

print('=' * 55)
print(f'  Total rows       : {n_total:>12,}')
print(f'  Suspicious (1)   : {n_sus:>12,}  ({n_sus/n_total:.4%})')
print(f'  Normal     (0)   : {n_normal:>12,}  ({n_normal/n_total:.4%})')
print(f'  Columns          : {df_raw.shape[1]:>12}')
print(f'  Date range       : {df_raw["timestamp"].min().date()} → {df_raw["timestamp"].max().date()}')
print('=' * 55)

try: mlflow.log_param('n_rows',       n_total)
except Exception: pass
try: mlflow.log_param('n_suspicious', int(n_sus))
except Exception: pass

df_raw[['transaction_id','customer_id','txn_amount','txn_type',
        'is_international','counterparty_country_risk','label']].head(5)"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 8 — Stage 2
# ─────────────────────────────────────────────────────────────────────────────
cells.append(code(r"""# @title ✂️ Stage 2 — Temporal Split (70/15/15) + StandardScaler
# Sorted by timestamp, NO shuffle — prevents future-SAR contamination.
# Scaler fitted on training set only; saved to models/scaler.pkl.

# Keep a pre-scale copy of test rows for the rule engine demo later
df_sorted   = df_raw.sort_values('timestamp').reset_index(drop=True)
n           = len(df_sorted)
n_train     = int(n * cfg['data']['train_frac'])
n_val       = int(n * cfg['data']['val_frac'])
test_df_raw = df_sorted.iloc[n_train + n_val:].copy()   # unscaled — needed for rule engine

splitter = TemporalSplitter(cfg)
train_df, val_df, test_df = splitter.split(df_raw)
splitter.save(train_df, val_df, test_df)

print('Split summary (after StandardScaler applied to continuous cols):')
for name, df in [('Train', train_df), ('Val', val_df), ('Test', test_df)]:
    sus = (df['label'] == 1).sum()
    print(f'  {name:5s}: {len(df):>10,} rows | suspicious={sus:>4,} ({sus/len(df):.4%})')
print(f'\nScaled columns ({len(CONTINUOUS_COLS)}): {CONTINUOUS_COLS}')
print(f'Scaler saved : {cfg["paths"]["models_dir"]}/scaler.pkl')"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 9 — Stage 3 CTGAN
# ─────────────────────────────────────────────────────────────────────────────
cells.append(code(r"""# @title 🧬 Stage 3 — CTGAN Synthetic Augmentation
# Requires: INSTALL_SDV=True in Step 2  AND  sufficient real suspicious rows.
# Generates synthetic suspicious rows for 3 AML typologies:
#   structuring | layering | high_risk_wire
# Quality gates: FPD score > 0.75, discriminator AUROC < 0.75, all 3 typologies present.

SKIP_CTGAN = True   # @param {type:"boolean"}
# Set False only after installing sdv (INSTALL_SDV=True in Step 2)

synthetic_df  = None
synthetic_path = Path(cfg['paths']['synthetic_dir']) / 'synthetic_suspicious.parquet'

if SKIP_CTGAN:
    if synthetic_path.exists():
        synthetic_df = pd.read_parquet(synthetic_path)
        print(f'Loaded cached synthetic data: {len(synthetic_df):,} rows')
    else:
        print('CTGAN skipped — no cached data. Continuing without augmentation.')
else:
    try:
        from src.data.synthetic import CTGANPipeline
        ctgan_pipeline = CTGANPipeline(cfg)
        print('Training 3 CTGAN synthesizers (structuring / layering / high_risk_wire)...')
        print('Expected time: 20-40 min on CPU, ~5 min on GPU T4')
        synthetic_df = ctgan_pipeline.run(train_df)
    except ImportError:
        print('sdv not installed. Rerun Step 2 with INSTALL_SDV=True.')
        synthetic_df = None
    except Exception as e:
        print(f'CTGAN failed: {e}')
        synthetic_df = None

# Augment training set
if synthetic_df is not None and len(synthetic_df) > 0:
    feat_cols = [c for c in FEATURE_COLS if c in train_df.columns]
    syn_train = synthetic_df[[c for c in feat_cols if c in synthetic_df.columns]].copy()
    syn_train['label'] = 1
    train_df_aug = pd.concat([train_df, syn_train], ignore_index=True)
    train_df_aug = train_df_aug.sample(frac=1, random_state=42).reset_index(drop=True)
    sus_aug = (train_df_aug['label'] == 1).sum()
    print(f'Augmented training set: {len(train_df_aug):,} rows  ({sus_aug:,} suspicious)')
    try: mlflow.log_param('ctgan_rows', len(synthetic_df))
    except Exception: pass
else:
    train_df_aug = train_df
    print(f'No augmentation — original training set: {len(train_df_aug):,} rows')

try: mlflow.log_param('skip_ctgan', SKIP_CTGAN)
except Exception: pass"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 10 — Stage 4 Feature Engineering
# ─────────────────────────────────────────────────────────────────────────────
cells.append(code(r"""# @title ⚙️ Stage 4 — Feature Engineering (41 Features)
# src/features/engineer.py builds 8 feature groups:
#   Amount(5) | CTR Threshold(3) | Temporal(4) | Velocity(5)
#   Counterparty(5) | Context(6) | Graph(7) | Geo/Device(6)

fe = FeatureEngineer()
print('Building feature matrices for train / val / test ...')

train_fe = fe.build_features(train_df_aug)
val_fe   = fe.build_features(val_df)
test_fe  = fe.build_features(test_df)

X_train = get_feature_matrix(train_fe).astype(np.float32)
y_train = train_fe['label'].values.astype(int)

X_val   = get_feature_matrix(val_fe).astype(np.float32)
y_val   = val_fe['label'].values.astype(int)

X_test  = get_feature_matrix(test_fe).astype(np.float32)
y_test  = test_fe['label'].values.astype(int)

print(f'\nFeature matrices:')
print(f'  X_train : {X_train.shape}  |  suspicious={y_train.sum():,}')
print(f'  X_val   : {X_val.shape}   |  suspicious={y_val.sum():,}')
print(f'  X_test  : {X_test.shape}  |  suspicious={y_test.sum():,}')
print(f'\n41 feature names:')
for i, f in enumerate(FEATURE_COLS_ORDERED):
    print(f'  {i+1:2d}. {f}')"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 11 — Stage 5 XGBoost
# ─────────────────────────────────────────────────────────────────────────────
cells.append(code(r"""# @title 🌲 Stage 5 — XGBoost Classifier + Optional Optuna Tuning
# SKIP_OPTUNA=True  → default params, ~2 min
# SKIP_OPTUNA=False → 30 Bayesian TPE trials, TimeSeriesSplit-5, ~15 min

SKIP_OPTUNA = True   # @param {type:"boolean"}

from sklearn.metrics import average_precision_score, roc_auc_score

spw = max(1, int((y_train == 0).sum() / max(y_train.sum(), 1)))
print(f'Class imbalance ratio (scale_pos_weight hint): {spw}')

xgb_model = XGBoostTRSModel(cfg)

if not SKIP_OPTUNA:
    print(f'Running Optuna ({cfg["xgboost"]["optuna_trials"]} trials)...')
    xgb_model.tune(X_train, y_train)
else:
    print('Using default params (set SKIP_OPTUNA=False for Bayesian tuning)')
    xgb_model.best_params = {
        'n_estimators':     300,
        'max_depth':        5,
        'learning_rate':    0.05,
        'subsample':        0.8,
        'colsample_bytree': 0.8,
        'scale_pos_weight': spw,
        'gamma':            0.1,
        'reg_alpha':        0.1,
        'reg_lambda':       1.0,
    }

print(f'\nTraining XGBoost...')
xgb_model.train(X_train, y_train, X_val, y_val)
test_metrics = xgb_model.evaluate(X_test, y_test, split='test')
xgb_model.save()

xgb_val_scores  = xgb_model.predict_proba(X_val)
xgb_test_scores = xgb_model.predict_proba(X_test)

print('\n--- XGBoost Test Metrics ---')
for k, v in test_metrics.items():
    if isinstance(v, float):
        print(f'  {k:30s}: {v:.4f}')
print(f'  Threshold (recall>=0.95) : {xgb_model.threshold:.4f}')

try: mlflow.log_param('skip_optuna', SKIP_OPTUNA)
except Exception: pass
try: mlflow.log_metrics({f'xgb_{k}': float(v) for k, v in test_metrics.items() if isinstance(v, float)})
except Exception: pass"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 12 — Stage 6 Autoencoder
# ─────────────────────────────────────────────────────────────────────────────
cells.append(code(r"""# @title 🔬 Stage 6 — Autoencoder Anomaly Detector
# Architecture: 41→64→32→16→8→(mirror)  BatchNorm + ReLU + Dropout(0.15)
# Trained on NORMAL transactions ONLY.
# Anomaly threshold = 99th percentile of normal-val reconstruction errors.

X_train_normal = X_train[y_train == 0]
X_val_normal   = X_val[y_val == 0]

print(f'Training autoencoder on {len(X_train_normal):,} normal samples')
print(f'Val normal samples      : {len(X_val_normal):,}')
print(f'Architecture            : 41→64→32→16→8→16→32→64→41')
print(f'Device                  : {cfg.get("autoencoder", {}).get("device", "auto")}')
print()

ae_model = AutoencoderAnomalyDetector(cfg)
ae_model.fit(X_train_normal, X_val_normal)
ae_model.save()

ae_val_scores  = ae_model.score(X_val)
ae_test_scores = ae_model.score(X_test)

ae_val_pr  = average_precision_score(y_val,  ae_val_scores)
ae_test_pr = average_precision_score(y_test, ae_test_scores)
ae_test_roc = roc_auc_score(y_test, ae_test_scores)

print(f'\nAutoencoder anomaly threshold : {ae_model.anomaly_threshold:.6f}')
print(f'Val  PR-AUC                   : {ae_val_pr:.4f}')
print(f'Test PR-AUC                   : {ae_test_pr:.4f}')
print(f'Test ROC-AUC                  : {ae_test_roc:.4f}')

try: mlflow.log_metric('ae_val_pr_auc',  ae_val_pr)
except Exception: pass
try: mlflow.log_metric('ae_test_pr_auc', ae_test_pr)
except Exception: pass"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 13 — Stage 7 Ensemble
# ─────────────────────────────────────────────────────────────────────────────
cells.append(code(r"""# @title ⚖️ Stage 7 — Ensemble Weight Calibration (scipy.minimize)
# Objective: maximise PR-AUC on validation set.
# Three-way blend: XGBoost + Autoencoder + Rule Engine scores.
# Rule engine runs at serving time; training uses proxy zeros.

rule_val_scores  = np.zeros(len(X_val),  dtype=np.float32)
rule_test_scores = np.zeros(len(X_test), dtype=np.float32)

ensemble = EnsembleScorer(cfg)
print('Calibrating ensemble weights via scipy.minimize (SLSQP, PR-AUC objective)...')
weights = ensemble.calibrate_weights(xgb_val_scores, ae_val_scores, rule_val_scores, y_val)
ensemble.save()

# Full test-set TRS scores and bands
trs_scores = ensemble.batch_score(xgb_test_scores, ae_test_scores, rule_test_scores)
bands      = ensemble.band_array(trs_scores)

ens_pr  = average_precision_score(y_test, trs_scores / 100)
ens_roc = roc_auc_score(y_test, trs_scores)

print(f'\nCalibrated weights:')
print(f'  XGBoost     : {weights["xgb"]:.4f}')
print(f'  Autoencoder : {weights["ae"]:.4f}')
print(f'  Rules       : {weights["rules"]:.4f}')
print(f'\nEnsemble Test PR-AUC  : {ens_pr:.4f}')
print(f'Ensemble Test ROC-AUC : {ens_roc:.4f}')

from collections import Counter
band_counts = Counter(bands)
print('\nTRS Band Distribution on Test Set:')
for b in ['LOW','MEDIUM','HIGH','CRITICAL']:
    c = band_counts.get(b, 0)
    bar = '█' * int(c / max(band_counts.values()) * 30)
    print(f'  {b:8s} {c:>8,}  {bar}')

try: mlflow.log_metrics({'ensemble_test_pr_auc': ens_pr, 'ensemble_test_roc_auc': ens_roc})
except Exception: pass
try: mlflow.log_params({'w_xgb': weights['xgb'], 'w_ae': weights['ae'], 'w_rules': weights['rules']})
except Exception: pass"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 14 — Confusion matrix + classification report
# ─────────────────────────────────────────────────────────────────────────────
cells.append(code(r"""# @title 📋 Evaluation — Confusion Matrix & Classification Report
from sklearn.metrics import confusion_matrix, classification_report
import plotly.figure_factory as ff
import plotly.graph_objects as go

# XGBoost binary predictions
xgb_preds    = (xgb_test_scores >= xgb_model.threshold).astype(int)
# Ensemble binary predictions (TRS >= 31 → suspicious)
ens_preds    = (trs_scores >= 31).astype(int)

print('=== XGBoost Classification Report ===')
print(classification_report(y_test, xgb_preds, target_names=['Normal','Suspicious'], digits=4))

print('=== Ensemble Classification Report (TRS >= 31) ===')
print(classification_report(y_test, ens_preds, target_names=['Normal','Suspicious'], digits=4))

# Confusion matrix heatmap
cm = confusion_matrix(y_test, xgb_preds)
tn, fp, fn, tp = cm.ravel()
print(f'XGBoost confusion matrix:')
print(f'  True  Negatives (correct normal)       : {tn:>8,}')
print(f'  False Positives (normal → suspicious)  : {fp:>8,}')
print(f'  False Negatives (missed suspicious)    : {fn:>8,}')
print(f'  True  Positives (caught suspicious)    : {tp:>8,}')
print(f'  Detection rate                         : {tp/(tp+fn):.2%}')

labels_text = [[f'TN={tn:,}', f'FP={fp:,}'], [f'FN={fn:,}', f'TP={tp:,}']]
fig = ff.create_annotated_heatmap(
    z=cm, x=['Pred Normal','Pred Suspicious'], y=['True Normal','True Suspicious'],
    annotation_text=labels_text, colorscale='Blues')
fig.update_layout(title='Confusion Matrix (XGBoost)', height=400)
fig.show()"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 15 — Evaluation plots
# ─────────────────────────────────────────────────────────────────────────────
cells.append(code(r"""# @title 📊 Evaluation Plots — ROC · PR · SHAP · TRS Distribution
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import roc_curve, precision_recall_curve
import numpy as np

fig = make_subplots(
    rows=2, cols=2,
    subplot_titles=[
        f'ROC Curve (XGB AUC={roc_auc_score(y_test, xgb_test_scores):.3f})',
        f'Precision-Recall Curve',
        'TRS Score Distribution',
        f'XGB vs Ensemble PR-AUC comparison'
    ]
)

# ROC
fpr, tpr, _ = roc_curve(y_test, xgb_test_scores)
fig.add_trace(go.Scatter(x=fpr, y=tpr, name=f'XGBoost ROC', line=dict(color='#1976D2', width=2)), row=1, col=1)
fpr_e, tpr_e, _ = roc_curve(y_test, trs_scores / 100)
fig.add_trace(go.Scatter(x=fpr_e, y=tpr_e, name=f'Ensemble ROC', line=dict(color='#9C27B0', width=2)), row=1, col=1)
fig.add_trace(go.Scatter(x=[0,1], y=[0,1], line=dict(dash='dash', color='gray'), showlegend=False), row=1, col=1)

# PR curves
prec_x, rec_x, _ = precision_recall_curve(y_test, xgb_test_scores)
prec_e, rec_e, _ = precision_recall_curve(y_test, trs_scores / 100)
fig.add_trace(go.Scatter(x=rec_x, y=prec_x, name=f'XGBoost PR (AUC={average_precision_score(y_test, xgb_test_scores):.3f})',
    line=dict(color='#1976D2')), row=1, col=2)
fig.add_trace(go.Scatter(x=rec_e, y=prec_e, name=f'Ensemble PR (AUC={ens_pr:.3f})',
    line=dict(color='#9C27B0')), row=1, col=2)

# TRS distribution
fig.add_trace(go.Histogram(x=trs_scores[y_test==0], name='Normal',     nbinsx=60,
    marker_color='#4CAF50', opacity=0.7), row=2, col=1)
fig.add_trace(go.Histogram(x=trs_scores[y_test==1], name='Suspicious', nbinsx=60,
    marker_color='#F44336', opacity=0.7), row=2, col=1)

# Band thresholds
for thr, lab in [(30,'LOW|MED'), (55,'MED|HIGH'), (75,'HIGH|CRIT')]:
    fig.add_vline(x=thr, line_dash='dash', line_color='gray', row=2, col=1)

# Score comparison scatter
sample = np.random.choice(len(y_test), min(2000, len(y_test)), replace=False)
colors = ['#4CAF50' if y==0 else '#F44336' for y in y_test[sample]]
fig.add_trace(go.Scatter(x=xgb_test_scores[sample], y=trs_scores[sample]/100,
    mode='markers', marker=dict(color=colors, size=4, opacity=0.5),
    name='XGB vs Ensemble'), row=2, col=2)

fig.update_layout(height=800, title='TRS Model Evaluation Dashboard', template='plotly_white')
fig.show()

# SHAP bar chart
print('\nComputing SHAP values (sample of 500 test rows)...')
sample_idx = np.random.choice(len(X_test), min(500, len(X_test)), replace=False)
sv = xgb_model.explainer.shap_values(X_test[sample_idx])
mean_shap = np.abs(sv).mean(axis=0)
top_idx   = np.argsort(mean_shap)[::-1][:20]

fig2 = go.Figure(go.Bar(
    x=mean_shap[top_idx],
    y=[FEATURE_COLS_ORDERED[i] for i in top_idx],
    orientation='h', marker_color='#1976D2'
))
fig2.update_layout(title='SHAP Feature Importance — Top 20 (mean |SHAP| on test sample)',
    xaxis_title='Mean |SHAP value|', yaxis_autorange='reversed',
    height=620, template='plotly_white')
fig2.show()"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 16 — Rule Engine batch evaluation
# ─────────────────────────────────────────────────────────────────────────────
cells.append(code(r"""# @title 📏 Rule Engine — Batch Evaluation on Test Transactions
# Uses the UNSCALED test data (test_df_raw saved before StandardScaler was applied).
# Runs all 9 Bangladesh Bank AML rules on each transaction.

from collections import Counter

rule_engine = RuleEngine(cfg)

n_rules     = len(rule_engine.rules)
n_sample    = min(1000, len(test_df_raw))
sample_raw  = test_df_raw.sample(n_sample, random_state=42)

print(f'Rule engine has {n_rules} rules.')
print(f'Evaluating {n_sample} raw test transactions...')

results_list = []
for _, row in sample_raw.iterrows():
    txn_dict = row.to_dict()
    rule_results, rule_score, is_critical = rule_engine.evaluate(txn_dict, {})
    triggered = [r.rule_id for r in rule_results if r.triggered]
    results_list.append({
        'label':            int(txn_dict.get('label', 0)),
        'rule_score':       round(float(rule_score), 4),
        'critical':         is_critical,
        'n_rules_triggered': len(triggered),
        'rules_triggered':  ', '.join(triggered) if triggered else 'none',
    })

rules_df = pd.DataFrame(results_list)

print(f'\nRule engine results on {n_sample} transactions:')
print(f'  Any rule triggered    : {(rules_df["n_rules_triggered"]>0).sum():,}')
print(f'  Critical overrides    : {rules_df["critical"].sum():,}')
print(f'  Suspicious in sample  : {rules_df["label"].sum():,}')

# Most common rules
all_triggered = []
for r in rules_df['rules_triggered']:
    if r != 'none':
        all_triggered.extend(r.split(', '))

print(f'\nTop rules triggered:')
for rule_id, count in Counter(all_triggered).most_common(10):
    print(f'  {rule_id:30s}: {count}')

print('\nSample of suspicious transactions with rule info:')
sus_with_rules = rules_df[rules_df['label']==1]
display(sus_with_rules.head(10))"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 17 — Save summary
# ─────────────────────────────────────────────────────────────────────────────
cells.append(code(r"""# @title 💾 Model Summary & Saved Artefacts
from pathlib import Path

models_dir = Path(cfg['paths']['models_dir'])
print('Saved model artefacts:')
print(f'  {"File":<40} {"Size":>10}')
print('  ' + '-'*52)
for f in sorted(models_dir.iterdir()):
    print(f'  {f.name:<40} {f.stat().st_size/1024:>8.1f} KB')

print()
print(f'XGBoost threshold        : {xgb_model.threshold:.4f}')
print(f'Autoencoder threshold    : {ae_model.anomaly_threshold:.6f}')
print(f'Ensemble weights         : xgb={weights["xgb"]:.3f}  ae={weights["ae"]:.3f}  rules={weights["rules"]:.3f}')
print()
print(f'Ensemble Test PR-AUC     : {ens_pr:.4f}')
print(f'Ensemble Test ROC-AUC    : {ens_roc:.4f}')
print()
print('Training complete. Run the cells below for live scoring.')

mlflow.end_run()
print(f'\nMLflow run closed. View at: sqlite:///{ROOT}/mlruns.db')"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 18 — Live scoring title
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md(r"""## 🎯 Section — Live Transaction Scoring

Uses `src/serving/score_transaction.py` — the **exact production serving class**.

- **TransactionScorer.from_saved_models(cfg)** loads all trained artefacts
- Applies the fitted StandardScaler to raw input fields
- Runs XGBoost → Autoencoder → Rule Engine → Ensemble in sequence
- Returns TRS score, risk band, SHAP explanation, rules triggered
- Target latency: < 100 ms per transaction"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 19 — Load TransactionScorer
# ─────────────────────────────────────────────────────────────────────────────
cells.append(code(r"""# @title 🔧 Load Production Scoring Engine
from src.serving.score_transaction import TransactionScorer

scorer = TransactionScorer.from_saved_models(cfg)
print('TransactionScorer loaded from saved models.')

# Quick smoke test
_test_txn = {
    'transaction_id': 'SMOKE-001',
    'customer_id':    'CUST-TEST',
    'counterparty_id':'RECV-TEST',
    'txn_amount':      9500.0,
    'txn_type':        'cash_deposit',
    'is_international': 0,
    'counterparty_country_risk': 0.15,
    'crs_score':       0.15,
    'is_sanctioned':   0,
    'is_pep':          0,
    'geo_mismatch':    0,
    'new_device':      0,
    'vpn_flag':        0,
    'timestamp':       '2024-03-15 14:30:00',
    'is_cash':         1,
    'txn_count_24h':   3,
    'txn_count_7d':    12,
    'txn_count_30d':   45,
}

r = scorer.score_transaction(_test_txn)
print(f'\nSmoke test — cash deposit £9,500:')
print(f'  TRS Score       : {r.trs_score}')
print(f'  Band            : {r.band}')
print(f'  XGB raw score   : {r.xgb_score:.4f}')
print(f'  AE  raw score   : {r.ae_score:.4f}')
print(f'  Rules triggered : {r.rules_triggered}')
print(f'  Critical override: {r.critical_override}')
print(f'  Elapsed         : {r.elapsed_ms:.1f} ms')
print(f'  SHAP top-5      : {r.shap_explanation}')"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 20 — Interactive Widget
# ─────────────────────────────────────────────────────────────────────────────
cells.append(code(r"""# @title 🎯 Live Scoring Widget — Score Any Transaction Interactively
import ipywidgets as widgets
from IPython.display import display, clear_output, HTML
import plotly.graph_objects as go

# Country → risk score mapping (same as csv_adapter.py)
COUNTRY_RISK = {
    'UK':0.15,'USA':0.15,'Germany':0.20,'France':0.20,'Japan':0.20,
    'Netherlands':0.25,'Austria':0.25,'Spain':0.25,'Italy':0.30,
    'Switzerland':0.30,'India':0.40,'Morocco':0.50,'Mexico':0.65,
    'Turkey':0.65,'UAE':0.70,'Albania':0.70,'Nigeria':0.75,'Pakistan':0.80,
}

BAND_STYLE = {
    'LOW':      ('#4CAF50','#E8F5E9','LOW — No Action'),
    'MEDIUM':   ('#FF9800','#FFF8E1','MEDIUM — Flag for Review'),
    'HIGH':     ('#F44336','#FFEBEE','HIGH — Escalate'),
    'CRITICAL': ('#9C27B0','#F3E5F5','CRITICAL — BLOCK + File SAR'),
}
ACTION = {
    'LOW':      'No action required. Transaction appears normal.',
    'MEDIUM':   'Flag for Level-1 analyst review within 24 hours.',
    'HIGH':     'Escalate to senior analyst. Consider temporary freeze.',
    'CRITICAL': 'BLOCK transaction immediately. File SAR. Notify MLRO.',
}

PAYMENT_MAP = {
    'ACH': 'ach', 'Cheque': 'cheque', 'Cash Deposit': 'cash_deposit',
    'Cash Withdrawal': 'cash_withdrawal', 'Cross-border Wire': 'cross_border',
    'Credit Card': 'credit_card', 'Debit Card': 'debit_card',
}

countries = sorted(COUNTRY_RISK.keys())

# ── Widget controls ──────────────────────────────────────────────────────────
w_amount   = widgets.FloatSlider(value=5000, min=0, max=100000, step=100,
                description='Amount (£):', style={'description_width':'130px'},
                layout=widgets.Layout(width='500px'))
w_pay_type = widgets.Dropdown(options=list(PAYMENT_MAP.keys()), value='ACH',
                description='Payment type:', style={'description_width':'130px'})
w_sender   = widgets.Dropdown(options=countries, value='UK',
                description='Sender country:', style={'description_width':'130px'})
w_receiver = widgets.Dropdown(options=countries, value='UK',
                description='Receiver country:', style={'description_width':'130px'})
w_ts       = widgets.Text(value='2024-06-01 10:00:00',
                description='Timestamp:', style={'description_width':'130px'})
w_sanc     = widgets.Checkbox(value=False, description='Sanctioned counterparty')
w_pep      = widgets.Checkbox(value=False, description='PEP customer')
w_geo      = widgets.Checkbox(value=False, description='Geo mismatch')
w_device   = widgets.Checkbox(value=False, description='New device')
w_vpn      = widgets.Checkbox(value=False, description='VPN detected')
w_c24h     = widgets.IntSlider(value=1, min=0, max=50, description='Txns last 24h:',
                style={'description_width':'130px'}, layout=widgets.Layout(width='400px'))
w_c7d      = widgets.IntSlider(value=5, min=0, max=200, description='Txns last 7d:',
                style={'description_width':'130px'}, layout=widgets.Layout(width='400px'))
w_c30d     = widgets.IntSlider(value=20, min=0, max=500, description='Txns last 30d:',
                style={'description_width':'130px'}, layout=widgets.Layout(width='400px'))

btn   = widgets.Button(description='Score Transaction', button_style='success',
            icon='check', layout=widgets.Layout(width='200px', height='40px'))
out   = widgets.Output()

def on_score(_):
    with out:
        clear_output(wait=True)
        cp_risk  = COUNTRY_RISK.get(w_receiver.value, 0.5)
        is_intl  = int(w_sender.value != w_receiver.value)
        pay_type = PAYMENT_MAP.get(w_pay_type.value, 'ach')
        is_cash  = int(pay_type in ['cash_deposit', 'cash_withdrawal'])

        txn = {
            'transaction_id':           'WIDGET-001',
            'customer_id':              'CUST-WIDGET',
            'counterparty_id':          'RECV-WIDGET',
            'txn_amount':               float(w_amount.value),
            'txn_type':                 pay_type,
            'is_international':         is_intl,
            'counterparty_country_risk': cp_risk,
            'crs_score':                cp_risk,
            'is_sanctioned':            int(w_sanc.value),
            'is_pep':                   int(w_pep.value),
            'geo_mismatch':             int(w_geo.value),
            'new_device':               int(w_device.value),
            'vpn_flag':                 int(w_vpn.value),
            'is_cash':                  is_cash,
            'timestamp':                w_ts.value,
            'txn_count_24h':            int(w_c24h.value),
            'txn_count_7d':             int(w_c7d.value),
            'txn_count_30d':            int(w_c30d.value),
        }

        result = scorer.score_transaction(txn)
        score  = result.trs_score
        band   = result.band
        clr, bg, label = BAND_STYLE[band]

        # Gauge chart
        gauge = go.Figure(go.Indicator(
            mode='gauge+number+delta',
            value=score,
            title={'text': f'TRS Score — {label}', 'font': {'size': 18}},
            gauge={
                'axis':  {'range': [0, 100], 'tickwidth': 1},
                'bar':   {'color': clr, 'thickness': 0.25},
                'steps': [
                    {'range': [0, 30],  'color': '#E8F5E9'},
                    {'range': [30, 55], 'color': '#FFF8E1'},
                    {'range': [55, 75], 'color': '#FFEBEE'},
                    {'range': [75,100], 'color': '#F3E5F5'},
                ],
                'threshold': {'line': {'color': clr, 'width': 4}, 'value': score},
            },
            number={'font': {'size': 48, 'color': clr}},
        ))
        gauge.update_layout(height=300, margin=dict(t=40, b=20, l=40, r=40),
                            paper_bgcolor=bg)
        gauge.show()

        # Layer scores
        display(HTML(f'''
<div style="font-family:monospace; background:{bg}; padding:10px; border-radius:8px; margin:8px 0">
  <b style="color:{clr}; font-size:16px">{label}</b><br>
  <table style="width:100%">
    <tr><td>XGBoost score</td><td><b>{result.xgb_score*100:.1f}</b></td></tr>
    <tr><td>Autoencoder score</td><td><b>{result.ae_score*100:.1f}</b></td></tr>
    <tr><td>Critical override</td><td><b>{"YES" if result.critical_override else "no"}</b></td></tr>
    <tr><td>Rules triggered</td><td><b>{", ".join(result.rules_triggered) if result.rules_triggered else "none"}</b></td></tr>
    <tr><td>Elapsed</td><td><b>{result.elapsed_ms:.1f} ms</b></td></tr>
  </table>
</div>
<div style="background:#FFF8E1; padding:10px; border-radius:8px; margin:4px 0; border-left:4px solid {clr}">
  <b>Action:</b> {ACTION[band]}
</div>'''))

        # SHAP waterfall
        if result.shap_explanation:
            feats  = list(result.shap_explanation.keys())
            values = list(result.shap_explanation.values())
            colors = ['#F44336' if v > 0 else '#4CAF50' for v in values]
            fig2   = go.Figure(go.Bar(x=values, y=feats, orientation='h',
                        marker_color=colors))
            fig2.update_layout(title='SHAP Feature Contributions (top 5)',
                xaxis_title='SHAP value (red=increases risk, green=decreases)',
                yaxis_autorange='reversed', height=280, template='plotly_white')
            fig2.show()

btn.on_click(on_score)

display(widgets.VBox([
    widgets.HTML('<h3>Transaction Details</h3>'),
    w_amount, w_pay_type, w_sender, w_receiver, w_ts,
    widgets.HTML('<h3>Risk Flags</h3>'),
    widgets.HBox([w_sanc, w_pep, w_geo]),
    widgets.HBox([w_device, w_vpn]),
    widgets.HTML('<h3>Customer Velocity</h3>'),
    w_c24h, w_c7d, w_c30d,
    widgets.HTML('<br>'),
    btn, out
]))"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 21 — Batch demo
# ─────────────────────────────────────────────────────────────────────────────
cells.append(code(r"""# @title 🔁 Batch Demo — Score 5 Example Transactions
examples = [
    {'desc':'Normal ACH domestic',
     'txn_amount':500.0,'txn_type':'ach','is_international':0,
     'counterparty_country_risk':0.15,'crs_score':0.15,'is_sanctioned':0,'is_pep':0,
     'geo_mismatch':0,'new_device':0,'vpn_flag':0,'is_cash':0,
     'txn_count_24h':2,'txn_count_7d':10,'txn_count_30d':40},
    {'desc':'Structuring — cash just below £10k',
     'txn_amount':9400.0,'txn_type':'cash_deposit','is_international':0,
     'counterparty_country_risk':0.15,'crs_score':0.15,'is_sanctioned':0,'is_pep':0,
     'geo_mismatch':0,'new_device':0,'vpn_flag':0,'is_cash':1,
     'txn_count_24h':5,'txn_count_7d':20,'txn_count_30d':80},
    {'desc':'High-risk international wire',
     'txn_amount':45000.0,'txn_type':'cross_border','is_international':1,
     'counterparty_country_risk':0.80,'crs_score':0.80,'is_sanctioned':0,'is_pep':0,
     'geo_mismatch':1,'new_device':0,'vpn_flag':0,'is_cash':0,
     'txn_count_24h':1,'txn_count_7d':3,'txn_count_30d':10},
    {'desc':'PEP customer + VPN + new device',
     'txn_amount':8000.0,'txn_type':'credit_card','is_international':1,
     'counterparty_country_risk':0.70,'crs_score':0.70,'is_sanctioned':0,'is_pep':1,
     'geo_mismatch':1,'new_device':1,'vpn_flag':1,'is_cash':0,
     'txn_count_24h':8,'txn_count_7d':30,'txn_count_30d':100},
    {'desc':'SANCTIONED counterparty → critical override',
     'txn_amount':1000.0,'txn_type':'ach','is_international':0,
     'counterparty_country_risk':0.15,'crs_score':0.15,'is_sanctioned':1,'is_pep':0,
     'geo_mismatch':0,'new_device':0,'vpn_flag':0,'is_cash':0,
     'txn_count_24h':1,'txn_count_7d':4,'txn_count_30d':15},
]

print(f'{"#":<3} {"Description":<40} {"TRS":>5} {"Band":<10} {"Rules Triggered":<35} {"ms":>6}')
print('-' * 105)
for i, ex in enumerate(examples, 1):
    desc = ex.pop('desc')
    ex.update({'transaction_id': f'DEMO-{i:03d}', 'customer_id': f'DEMO-CUST-{i}',
               'counterparty_id': f'DEMO-RECV-{i}', 'timestamp': '2024-06-01 10:00:00'})
    r = scorer.score_transaction(ex)
    rules = ', '.join(r.rules_triggered) if r.rules_triggered else 'none'
    print(f'{i:<3} {desc:<40} {r.trs_score:>5.1f} {r.band:<10} {rules:<35} {r.elapsed_ms:>5.1f}')

print('\nRun the widget cell above to score your own transactions interactively.')"""))

# ─────────────────────────────────────────────────────────────────────────────
# Build notebook
# ─────────────────────────────────────────────────────────────────────────────
nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.10.0"},
        "colab": {"provenance": [], "collapsed_sections": []},
    },
    "cells": cells,
}

out_path = "TRS_Full_Colab.ipynb"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print(f"Written: {out_path}  ({len(cells)} cells)")
