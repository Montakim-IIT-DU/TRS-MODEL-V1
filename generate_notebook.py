"""
Run:  python generate_notebook.py
Outputs: TRS_AML_Colab.ipynb  (open in Google Colab)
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
        "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
        "source": [l + '\n' for l in lines[:-1]] + ([lines[-1]] if lines[-1] else [])
    }

cells = []

# ─────────────────────────────────────────────────────────────────────────────
# CELL 1 — Title
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md(r"""# 🏦 TRS — Transaction Risk Scoring (AML)
## Complete Pipeline · Google Colab · Load → Train → Test → Live Score

| Stage | Description |
|---|---|
| 📂 Load | Upload `Dataset.csv` (local or Google Drive) |
| 📊 EDA | Class balance, payment types, country distribution |
| ⚙️ Features | 41 features across 8 AML risk groups |
| 🌲 XGBoost | PR-AUC-optimised classifier (optional Optuna tuning) |
| 🔬 Autoencoder | PyTorch unsupervised anomaly detector |
| ⚖️ Ensemble | scipy-calibrated blend of XGBoost + AE + rule engine |
| 📈 Evaluate | ROC / PR curves · confusion matrix · SHAP importance |
| 🎯 **Live Score** | **Interactive widget — score any new transaction instantly** |

**Dataset** · IBM Synthetic AML · ~1 M transactions · `Is_laundering` binary target · 0.09 % suspicious"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 2 — Install
# ─────────────────────────────────────────────────────────────────────────────
cells.append(code(r"""# @title ⚙️ Step 0 — Install Dependencies  (run once, ~60 s)
%%capture
!pip install xgboost optuna scikit-learn torch shap plotly ipywidgets
from IPython.display import HTML
display(HTML('<h3 style="color:#388E3C">✅ All packages installed</h3>'))"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 3 — Imports & global config
# ─────────────────────────────────────────────────────────────────────────────
cells.append(code(r"""# @title 📦 Imports & Global Configuration
import pandas as pd
import numpy as np
import warnings, time, json
from datetime import datetime

import xgboost as xgb
import optuna
import shap
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import (
    average_precision_score, roc_auc_score,
    precision_recall_curve, roc_curve,
    classification_report, confusion_matrix,
)
from scipy.optimize import minimize
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import ipywidgets as widgets
from IPython.display import display, HTML, clear_output

warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ── 41 feature columns (order matters — must match training) ──────────────────
FEATURE_COLS = [
    'txn_amount','amount_log','amount_vs_avg_ratio','amount_percentile','is_round_amount',
    'below_ctr_threshold','above_ctr_threshold','structuring_pattern',
    'hour_of_day','is_weekend','is_unusual_hour','days_since_last_txn',
    'txn_count_24h','txn_count_7d','txn_count_30d','velocity_change_ratio','rapid_movement_flag',
    'counterparty_country_risk','is_sanctioned','is_new_counterparty','is_cash_counterparty','cp_diversity_ratio',
    'txn_type_encoded','is_cash','is_international','crs_score','band_encoded','is_pep',
    'out_degree','in_degree','pagerank','betweenness','clustering','cycle_flag','high_risk_neighbours',
    'geo_mismatch','impossible_travel','new_device','ip_risk','vpn_flag','channel_switch',
]
assert len(FEATURE_COLS) == 41

PAYMENT_TYPE_MAP = {
    'cash deposit':'cash_deposit', 'cash withdrawal':'cash_withdrawal',
    'cross-border':'wire', 'cheque':'ach', 'ach':'ach',
    'credit card':'wire', 'debit card':'wire',
}
COUNTRY_RISK = {
    'uk':0.15,'usa':0.15,'japan':0.20,'germany':0.20,'france':0.25,
    'netherlands':0.25,'austria':0.25,'spain':0.25,'italy':0.30,
    'switzerland':0.30,'india':0.40,'morocco':0.50,'mexico':0.65,
    'turkey':0.65,'uae':0.70,'albania':0.70,'nigeria':0.75,'pakistan':0.80,
}
TXN_TYPE_MAP = {
    'wire':0,'ach':1,'cash_deposit':2,'cash_withdrawal':3,
    'internal_transfer':4,'fx':5,'atm':6,
}
CTR_THRESHOLD   = 10_000    # £10,000 — UK suspicious cash threshold
STRUCTURING_LOW = 9_000     # £9,000  — lower bound of structuring band

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'✅ Config ready | device={DEVICE} | PyTorch {torch.__version__} | XGBoost {xgb.__version__}')"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 4 — Load data
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md('## 📂 Section 1 — Load Dataset'))

cells.append(code(r"""# @title 📂 Load Dataset.csv
# ── Option A (recommended): Upload from your computer ─────────────────────────
from google.colab import files
print('Select Dataset.csv to upload...')
uploaded = files.upload()
CSV_PATH = list(uploaded.keys())[0]
print(f'Uploaded: {CSV_PATH}')

# ── Option B: Google Drive ─────────────────────────────────────────────────────
# from google.colab import drive
# drive.mount('/content/drive')
# CSV_PATH = '/content/drive/MyDrive/Dataset.csv'   # ← update path

df_raw = pd.read_csv(CSV_PATH, low_memory=False)
n_total   = len(df_raw)
n_launder = (df_raw['Is_laundering'] == 1).sum()

print(f'\n{"="*55}')
print(f'  Rows              : {n_total:>12,}')
print(f'  Columns           : {df_raw.shape[1]:>12}')
print(f'  Normal  (label=0) : {n_total-n_launder:>12,}  ({(n_total-n_launder)/n_total:.4%})')
print(f'  Suspicious(label=1): {n_launder:>12,}  ({n_launder/n_total:.4%})')
print(f'{"="*55}')
df_raw.head(3)"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 5 — EDA
# ─────────────────────────────────────────────────────────────────────────────
cells.append(code(r"""# @title 📊 Exploratory Data Analysis
fig = make_subplots(rows=1, cols=3,
    subplot_titles=('Class Balance','Payment Types','Top Receiver Countries'))

fig.add_trace(go.Bar(
    x=['Normal (0)','Suspicious (1)'], y=[n_total-n_launder, n_launder],
    marker_color=['#42A5F5','#EF5350'],
    text=[f'{(n_total-n_launder)/n_total:.3%}', f'{n_launder/n_total:.3%}'],
    textposition='outside'), row=1, col=1)

pt = df_raw['Payment_type'].value_counts()
fig.add_trace(go.Bar(x=pt.index, y=pt.values,
    marker_color=px.colors.qualitative.Safe[:len(pt)]), row=1, col=2)

rc = df_raw['Receiver_bank_location'].value_counts().head(10)
fig.add_trace(go.Bar(x=rc.index, y=rc.values,
    marker_color=px.colors.qualitative.Pastel[:len(rc)]), row=1, col=3)

fig.update_layout(height=400, showlegend=False, title_text='Dataset Overview')
fig.show()

# Amount distribution
cap = df_raw['Amount'].quantile(0.99)
fig2 = px.histogram(df_raw[df_raw['Amount'] <= cap], x='Amount',
    color='Is_laundering', color_discrete_map={0:'#42A5F5',1:'#EF5350'},
    barmode='overlay', opacity=0.70, nbins=80,
    title=f'Amount Distribution (99th pct cap = £{cap:,.0f})',
    labels={'Is_laundering':'Label'})
fig2.update_layout(height=360)
fig2.show()

# Suspicious rate by payment type
pt_ml = (df_raw.groupby('Payment_type')['Is_laundering']
         .agg(total='count', susp='sum')
         .assign(rate=lambda d: d['susp']/d['total']*100)
         .reset_index().sort_values('rate', ascending=False))
fig3 = px.bar(pt_ml, x='Payment_type', y='rate', color='rate',
    color_continuous_scale='RdYlGn_r',
    title='Suspicious Rate (%) by Payment Type',
    labels={'rate':'Suspicious Rate (%)'})
fig3.update_layout(height=350)
fig3.show()
print('✅ EDA complete')"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 6 — Feature engineering
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md('## ⚙️ Section 2 — Feature Engineering (41 Features)'))

cells.append(code(r"""# @title ⚙️ Build 41-Feature Dataset
def adapt_and_engineer(df_raw):
    df = df_raw.copy()

    # Timestamp  (Date = MM/DD/YYYY, Time = H:MM:SS)
    df['timestamp'] = pd.to_datetime(
        df['Date'].astype(str) + ' ' + df['Time'].astype(str),
        format='%m/%d/%Y %H:%M:%S', errors='coerce')
    bad = df['timestamp'].isna().sum()
    if bad: print(f'  ⚠️  Dropped {bad:,} unparseable timestamps')
    df = df.dropna(subset=['timestamp']).sort_values('timestamp').reset_index(drop=True)

    # Core fields
    df['customer_id']     = df['Sender_account'].astype(str)
    df['counterparty_id'] = df['Receiver_account'].astype(str)
    df['txn_amount']      = pd.to_numeric(df['Amount'], errors='coerce').fillna(0.0)
    df['label']           = df['Is_laundering'].astype(int)

    txn_type   = df['Payment_type'].str.lower().str.strip().map(PAYMENT_TYPE_MAP).fillna('wire')
    df['txn_type'] = txn_type
    sender_loc = df['Sender_bank_location'].str.lower().str.strip()
    recv_loc   = df['Receiver_bank_location'].str.lower().str.strip()
    pay_ccy    = df['Payment_currency'].str.lower().str.strip()
    recv_ccy   = df['Received_currency'].str.lower().str.strip()

    df['counterparty_country_risk'] = recv_loc.map(COUNTRY_RISK).fillna(0.5)
    df['is_international'] = ((sender_loc != recv_loc) | (pay_ccy != recv_ccy)).astype(int)
    df['is_cash']          = df['txn_type'].isin(['cash_deposit','cash_withdrawal']).astype(int)

    # Group 1 — Amount
    df['amount_log']          = np.log1p(df['txn_amount'])
    cust_avg                  = df.groupby('customer_id')['txn_amount'].transform('mean')
    df['amount_vs_avg_ratio'] = (df['txn_amount'] / (cust_avg + 1e-6)).clip(0, 100)
    df['amount_percentile']   = df['txn_amount'].rank(pct=True)
    df['is_round_amount']     = (
        (df['txn_amount'] % 1000 == 0) | (df['txn_amount'] % 500 == 0) |
        (df['txn_amount'] % 100 == 0)).astype(int)

    # Group 2 — Threshold / Structuring
    df['below_ctr_threshold'] = (df['txn_amount'] <  CTR_THRESHOLD).astype(int)
    df['above_ctr_threshold'] = (df['txn_amount'] >= CTR_THRESHOLD).astype(int)
    df['structuring_pattern'] = (
        (df['txn_amount'] >= STRUCTURING_LOW) & (df['txn_amount'] < CTR_THRESHOLD)).astype(int)

    # Group 3 — Temporal
    df['hour_of_day']       = df['timestamp'].dt.hour
    df['is_weekend']        = (df['timestamp'].dt.dayofweek >= 5).astype(int)
    df['is_unusual_hour']   = ((df['hour_of_day'] >= 22) | (df['hour_of_day'] < 6)).astype(int)
    df['days_since_last_txn'] = (
        df.groupby('customer_id')['timestamp'].diff()
          .dt.total_seconds().div(86400).fillna(30))

    # Group 4 — Velocity (batch: no rolling window → 0; enriched at inference via history)
    for c in ['txn_count_24h','txn_count_7d','txn_count_30d']:
        df[c] = 0
    df['velocity_change_ratio'] = (df['txn_count_24h'] / (df['txn_count_7d'] / 7 + 1e-6))
    df['rapid_movement_flag']   = (df['velocity_change_ratio'] > 3).astype(int)

    # Group 5 — Counterparty
    df['is_sanctioned']       = 0
    df['is_new_counterparty'] = 0
    df['is_cash_counterparty'] = df['is_cash']
    df['cp_diversity_ratio']  = (
        df.groupby('customer_id')['counterparty_id'].transform('nunique') / 100).clip(0, 1)

    # Group 6 — Context
    df['txn_type_encoded'] = df['txn_type'].map(TXN_TYPE_MAP).fillna(0).astype(int)
    df['crs_score']        = 0.0
    df['band_encoded']     = 0
    df['is_pep']           = 0

    # Group 7 — Graph (degree computed from batch; page rank / betweenness → 0)
    df['out_degree'] = df.groupby('customer_id')['counterparty_id'].transform('nunique').astype(int)
    df['in_degree']  = df.groupby('counterparty_id')['customer_id'].transform('nunique').astype(int)
    df['pagerank']   = 0.0
    df['betweenness'] = 0.0
    df['clustering']  = 0.0
    df['cycle_flag']  = 0
    df['high_risk_neighbours'] = (
        df.groupby('customer_id')['counterparty_country_risk']
          .transform(lambda x: (x >= 0.7).sum())).astype(int)

    # Group 8 — Geo / Device
    df['geo_mismatch']     = df['is_international']
    df['impossible_travel'] = 0
    df['new_device']       = 0
    df['ip_risk']          = 0.0
    df['vpn_flag']         = 0
    df['channel_switch']   = 0

    print(f'✅ Feature engineering done: {len(df):,} rows · 41 features')
    print(f'   Suspicious: {df["label"].sum():,} ({df["label"].mean():.4%})')
    return df

print('Building features...')
df = adapt_and_engineer(df_raw)
df[FEATURE_COLS[:8] + ['label']].head(3)"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 7 — Temporal split + scale
# ─────────────────────────────────────────────────────────────────────────────
cells.append(code(r"""# @title ✂️ Temporal Split (70 / 15 / 15) + StandardScaler
n       = len(df)
n_train = int(n * 0.70)
n_val   = int(n * 0.15)

train_df = df.iloc[:n_train].copy()
val_df   = df.iloc[n_train : n_train + n_val].copy()
test_df  = df.iloc[n_train + n_val :].copy()

for sname, sdf in [('Train', train_df), ('Val', val_df), ('Test', test_df)]:
    print(f'{sname:5s}: {len(sdf):>9,} rows | '
          f'suspicious={sdf["label"].sum():>4,} ({sdf["label"].mean():.4%})')

# Scale all 41 features using training statistics only
scaler  = StandardScaler()
X_train = scaler.fit_transform(train_df[FEATURE_COLS].values.astype(np.float32))
X_val   = scaler.transform(val_df[FEATURE_COLS].values.astype(np.float32))
X_test  = scaler.transform(test_df[FEATURE_COLS].values.astype(np.float32))

y_train = train_df['label'].values.astype(int)
y_val   = val_df['label'].values.astype(int)
y_test  = test_df['label'].values.astype(int)

print(f'\nX_train {X_train.shape}  X_val {X_val.shape}  X_test {X_test.shape}')"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 8 — XGBoost
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md('## 🌲 Section 3 — Model Training'))

cells.append(code(r"""# @title 🌲 XGBoost Classifier  (set USE_OPTUNA=True for Bayesian tuning ~15 min)
USE_OPTUNA = False  # @param {type:"boolean"}

spw = max(1, int((y_train == 0).sum() / max(y_train.sum(), 1)))  # scale_pos_weight
print(f'Class imbalance ratio (scale_pos_weight): {spw}')

if USE_OPTUNA:
    def _objective(trial):
        p = {
            'n_estimators':     trial.suggest_int('n_estimators', 100, 500),
            'max_depth':        trial.suggest_int('max_depth', 3, 8),
            'learning_rate':    trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'subsample':        trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'scale_pos_weight': trial.suggest_float('scale_pos_weight', 5, 50),
            'gamma':            trial.suggest_float('gamma', 0.0, 1.0),
            'reg_alpha':        trial.suggest_float('reg_alpha', 0.0, 1.0),
            'reg_lambda':       trial.suggest_float('reg_lambda', 0.5, 5.0),
            'tree_method':'hist','eval_metric':'aucpr','random_state':42,'n_jobs':-1,
        }
        tscv   = TimeSeriesSplit(n_splits=5, gap=1000)
        scores = []
        for tr, vl in tscv.split(X_train):
            m = xgb.XGBClassifier(**p, early_stopping_rounds=20)
            m.fit(X_train[tr], y_train[tr],
                  eval_set=[(X_train[vl], y_train[vl])], verbose=False)
            pr = m.predict_proba(X_train[vl])[:, 1]
            if y_train[vl].sum() > 0:
                scores.append(average_precision_score(y_train[vl], pr))
        return float(np.mean(scores)) if scores else 0.0

    study = optuna.create_study(direction='maximize',
                                sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(_objective, n_trials=30, show_progress_bar=True)
    best_p = study.best_params
    print(f'Optuna best val PR-AUC: {study.best_value:.4f}')
else:
    best_p = {
        'n_estimators':300,'max_depth':5,'learning_rate':0.05,
        'subsample':0.8,'colsample_bytree':0.8,'scale_pos_weight':spw,
        'gamma':0.1,'reg_alpha':0.1,'reg_lambda':1.0,
    }
    print('Using default params (set USE_OPTUNA=True for tuning)')

print('\nTraining XGBoost...')
xgb_model = xgb.XGBClassifier(
    **best_p, tree_method='hist', eval_metric='aucpr',
    random_state=42, n_jobs=-1, early_stopping_rounds=20)
xgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

# Calibrate threshold: lowest value giving recall >= 0.90
val_proba = xgb_model.predict_proba(X_val)[:, 1]
prec_arr, rec_arr, thr_arr = precision_recall_curve(y_val, val_proba)
XGB_THRESHOLD = float(thr_arr[0])
for thr, rec in zip(thr_arr, rec_arr[:-1]):
    if rec >= 0.90:
        XGB_THRESHOLD = float(thr)
        break

# SHAP explainer
xgb_explainer = shap.TreeExplainer(xgb_model)

print(f'✅ XGBoost trained')
print(f'   Val PR-AUC  : {average_precision_score(y_val, val_proba):.4f}')
print(f'   Val ROC-AUC : {roc_auc_score(y_val, val_proba):.4f}')
print(f'   Threshold   : {XGB_THRESHOLD:.4f}  (recall ≥ 0.90)')"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 9 — Autoencoder
# ─────────────────────────────────────────────────────────────────────────────
cells.append(code(r"""# @title 🔬 Autoencoder Anomaly Detector  (trained on normal samples only)
class TRSAutoencoder(nn.Module):
    def __init__(self, dims=(41, 64, 32, 16, 8)):
        super().__init__()
        enc = []
        for i in range(len(dims) - 1):
            enc += [nn.Linear(dims[i], dims[i+1]), nn.ReLU()]
            if i < len(dims) - 2:
                enc.append(nn.Dropout(0.15))
        rev = list(reversed(dims))
        dec = []
        for i in range(len(rev) - 1):
            dec.append(nn.Linear(rev[i], rev[i+1]))
            if i < len(rev) - 2:
                dec.append(nn.ReLU())
        self.encoder = nn.Sequential(*enc)
        self.decoder = nn.Sequential(*dec)
    def forward(self, x):
        return self.decoder(self.encoder(x))

def ae_score_fn(model, X, threshold, bs=512):
    '''Return anomaly score in [0, 1].'''
    model.eval()
    errs = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            b = torch.FloatTensor(X[i:i+bs]).to(DEVICE)
            r = model(b)
            errs.append(((b - r)**2).mean(dim=1).cpu().numpy())
    raw = np.concatenate(errs)
    return np.clip(raw / (threshold + 1e-9), 0.0, 1.0).astype(np.float32)

X_tr_normal = X_train[y_train == 0]
X_vl_normal = X_val[y_val == 0]

ae_model  = TRSAutoencoder().to(DEVICE)
ae_optim  = torch.optim.Adam(ae_model.parameters(), lr=1e-3, weight_decay=1e-5)
ae_crit   = nn.MSELoss()
ae_loader = DataLoader(
    TensorDataset(torch.FloatTensor(X_tr_normal).to(DEVICE)),
    batch_size=512, shuffle=True)

print(f'Training Autoencoder on {len(X_tr_normal):,} normal samples ({DEVICE})...')
best_val_ae, patience_cnt, patience = float('inf'), 0, 10
best_state_ae = None
tr_losses, vl_losses = [], []

for epoch in range(1, 201):
    ae_model.train()
    ep = []
    for (b,) in ae_loader:
        r = ae_model(b); loss = ae_crit(r, b)
        ae_optim.zero_grad(); loss.backward(); ae_optim.step()
        ep.append(loss.item())
    ae_model.eval()
    with torch.no_grad():
        vt = torch.FloatTensor(X_vl_normal).to(DEVICE)
        vl = ae_crit(ae_model(vt), vt).item()
    tr_losses.append(float(np.mean(ep))); vl_losses.append(vl)
    if vl < best_val_ae - 1e-7:
        best_val_ae, patience_cnt = vl, 0
        best_state_ae = {k: v.clone() for k, v in ae_model.state_dict().items()}
    else:
        patience_cnt += 1
        if patience_cnt >= patience:
            print(f'  Early stop epoch {epoch}')
            break
    if epoch % 20 == 0:
        print(f'  Epoch {epoch:3d} | train={tr_losses[-1]:.5f} | val={vl:.5f}')

ae_model.load_state_dict(best_state_ae)

# Anomaly threshold = 99th percentile of val-normal reconstruction errors
ae_model.eval()
with torch.no_grad():
    vt = torch.FloatTensor(X_vl_normal).to(DEVICE)
    ve = ((vt - ae_model(vt))**2).mean(dim=1).cpu().numpy()
AE_THRESHOLD = float(np.percentile(ve, 99))

ae_val = ae_score_fn(ae_model, X_val, AE_THRESHOLD)
print(f'\n✅ Autoencoder trained')
print(f'   Anomaly threshold : {AE_THRESHOLD:.6f}  (val-normal 99th pct)')
print(f'   Val PR-AUC        : {average_precision_score(y_val, ae_val):.4f}')

# Training curve
fig = go.Figure()
fig.add_trace(go.Scatter(y=tr_losses, name='Train Loss', line=dict(color='#42A5F5')))
fig.add_trace(go.Scatter(y=vl_losses, name='Val Loss',   line=dict(color='#EF5350')))
fig.update_layout(title='Autoencoder Training Loss', xaxis_title='Epoch',
                  yaxis_title='MSE', height=340)
fig.show()"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 10 — Ensemble calibration
# ─────────────────────────────────────────────────────────────────────────────
cells.append(code(r"""# @title ⚖️ Ensemble Weight Calibration  (scipy.minimize, PR-AUC objective)
xgb_v  = xgb_model.predict_proba(X_val)[:, 1]
ae_v   = ae_score_fn(ae_model, X_val, AE_THRESHOLD)
rule_v = np.zeros(len(X_val), dtype=np.float32)

def _neg_pr(w):
    w = np.clip(w, 0.01, 1.0); w /= w.sum()
    return -average_precision_score(y_val, w[0]*xgb_v + w[1]*ae_v + w[2]*rule_v)

res = minimize(_neg_pr, [0.70, 0.10, 0.20], method='SLSQP',
               bounds=[(0.01, 0.99)]*3,
               constraints={'type':'eq','fun': lambda w: w.sum()-1.0},
               options={'maxiter':300,'ftol':1e-10})

if res.success:
    w_opt = np.clip(res.x, 0.01, 1.0); w_opt /= w_opt.sum()
else:
    print('⚠️  Calibration did not converge — using defaults')
    w_opt = np.array([0.75, 0.05, 0.20])

W_XGB, W_AE, W_RULES = float(w_opt[0]), float(w_opt[1]), float(w_opt[2])
print(f'✅ Ensemble weights: XGB={W_XGB:.3f} · AE={W_AE:.3f} · Rules={W_RULES:.3f}')
print(f'   Val PR-AUC (ensemble): {-res.fun:.4f}')

fig = go.Figure(go.Pie(
    labels=['XGBoost','Autoencoder','Rules'],
    values=[W_XGB, W_AE, W_RULES],
    marker_colors=['#42A5F5','#66BB6A','#FFA726'],
    textinfo='label+percent', hole=0.4))
fig.update_layout(title='Calibrated Ensemble Weights', height=340)
fig.show()"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 11 — Evaluation
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md('## 📈 Section 4 — Evaluation on Test Set'))

cells.append(code(r"""# @title 📋 Test Metrics  (XGBoost + Ensemble)
xgb_test   = xgb_model.predict_proba(X_test)[:, 1]
ae_test    = ae_score_fn(ae_model, X_test, AE_THRESHOLD)
rule_test  = np.zeros(len(X_test), dtype=np.float32)

trs_test = np.clip(
    (W_XGB*xgb_test + W_AE*ae_test + W_RULES*rule_test) * 100, 0, 100
).astype(np.float32)

y_pred = (xgb_test >= XGB_THRESHOLD).astype(int)
cm     = confusion_matrix(y_test, y_pred)

print('=' * 65)
print(f'  {"TEST RESULTS":^61}')
print('=' * 65)
print(f'  XGBoost   PR-AUC  : {average_precision_score(y_test, xgb_test):.4f}')
print(f'  XGBoost   ROC-AUC : {roc_auc_score(y_test, xgb_test):.4f}')
print(f'  Ensemble  PR-AUC  : {average_precision_score(y_test, trs_test/100):.4f}')
print(f'  Ensemble  ROC-AUC : {roc_auc_score(y_test, trs_test):.4f}')
print('=' * 65)
print('\nClassification Report (threshold =', round(XGB_THRESHOLD, 4), '):')
print(classification_report(y_test, y_pred, target_names=['Normal','Suspicious'], digits=4))

# Confusion matrix
fig = px.imshow(cm, text_auto=True, color_continuous_scale='Blues', aspect='auto',
    x=['Pred: Normal','Pred: Suspicious'],
    y=['True: Normal','True: Suspicious'],
    title=f'Confusion Matrix  (threshold={XGB_THRESHOLD:.4f})')
fig.update_layout(height=360, width=460, coloraxis_showscale=False)
fig.show()"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 12 — ROC / PR / SHAP / TRS distribution
# ─────────────────────────────────────────────────────────────────────────────
cells.append(code(r"""# @title 📊 ROC Curve · PR Curve · SHAP · TRS Distribution
fpr, tpr, _ = roc_curve(y_test, xgb_test)
prec, rec, _ = precision_recall_curve(y_test, xgb_test)
roc_auc = roc_auc_score(y_test, xgb_test)
pr_auc  = average_precision_score(y_test, xgb_test)

fig = make_subplots(rows=1, cols=2,
    subplot_titles=(f'ROC  (AUC={roc_auc:.4f})',
                    f'Precision-Recall  (AUC={pr_auc:.4f})'))
fig.add_trace(go.Scatter(x=fpr, y=tpr, name='XGBoost', line=dict(color='#42A5F5',width=2)), row=1,col=1)
fig.add_trace(go.Scatter(x=[0,1], y=[0,1], name='Random', line=dict(color='gray',dash='dash')), row=1,col=1)
fig.add_trace(go.Scatter(x=rec, y=prec, name='XGBoost', line=dict(color='#66BB6A',width=2)), row=1,col=2)
bl = y_test.mean()
fig.add_trace(go.Scatter(x=[0,1],y=[bl,bl], name='Baseline', line=dict(color='gray',dash='dash')), row=1,col=2)
fig.update_xaxes(title_text='False Positive Rate', row=1,col=1)
fig.update_yaxes(title_text='True Positive Rate',  row=1,col=1)
fig.update_xaxes(title_text='Recall',    row=1,col=2)
fig.update_yaxes(title_text='Precision', row=1,col=2)
fig.update_layout(height=420, showlegend=False)
fig.show()

# SHAP feature importance
print('Computing SHAP values (500-sample subset)...')
idx_s     = np.random.choice(len(X_test), min(500, len(X_test)), replace=False)
shap_vals = xgb_explainer.shap_values(X_test[idx_s])
mean_shap = np.abs(shap_vals).mean(axis=0)
top15     = np.argsort(mean_shap)[::-1][:15]

fig2 = go.Figure(go.Bar(
    y=[FEATURE_COLS[i] for i in top15[::-1]], x=mean_shap[top15[::-1]],
    orientation='h', marker_color=px.colors.sequential.Blues_r[:15]))
fig2.update_layout(title='Top 15 Features by Mean |SHAP|',
                   xaxis_title='Mean |SHAP|', height=480, margin=dict(l=190))
fig2.show()

# TRS score distribution
fig3 = go.Figure()
for lbl, col, nm in [(0,'#42A5F5','Normal'), (1,'#EF5350','Suspicious')]:
    fig3.add_trace(go.Histogram(x=trs_test[y_test==lbl], name=nm,
        opacity=0.72, marker_color=col, nbinsx=50, histnorm='probability'))
for x, txt, c in [(30,'LOW|MED','orange'),(55,'MED|HIGH','red'),(75,'HIGH|CRIT','purple')]:
    fig3.add_vline(x=x, line_dash='dash', line_color=c, annotation_text=txt)
fig3.update_layout(title='TRS Score Distribution: Normal vs Suspicious',
    xaxis_title='TRS Score (0–100)', yaxis_title='Proportion',
    barmode='overlay', height=380)
fig3.show()
print('✅ Evaluation complete')"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 13 — Scoring engine
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("""## 🎯 Section 5 — Live Transaction Scoring

Fill in the form below and click **SCORE TRANSACTION** to get an instant TRS score with:
- 🎯 Score 0–100 + risk band (LOW / MEDIUM / HIGH / CRITICAL)
- 🔢 Gauge chart
- 🔍 Top-5 SHAP risk drivers (what drove the score)
- 💡 Action recommendation"""))

cells.append(code(r"""# @title 🔧 Scoring Engine  (run this cell before the widget)
COUNTRIES_UI = {
    'UK':0.15,'USA':0.15,'Japan':0.20,'Germany':0.20,'France':0.25,
    'Netherlands':0.25,'Austria':0.25,'Spain':0.25,'Italy':0.30,
    'Switzerland':0.30,'India':0.40,'Morocco':0.50,'Mexico':0.65,
    'Turkey':0.65,'UAE':0.70,'Albania':0.70,'Nigeria':0.75,'Pakistan':0.80,
}
PAYMENT_UI = ['ACH','Cheque','Cash Deposit','Cash Withdrawal',
              'Cross-border','Credit card','Debit card']

def build_fvec(amount, pay_type, sender, receiver, ts_str,
               is_sanc, is_pep_flag, geo_flag,
               c24h=0, c7d=0, c30d=0, cust_avg=None):
    '''Build raw 41-dim feature vector from transaction fields.'''
    txn_type  = PAYMENT_TYPE_MAP.get(pay_type.lower().strip(), 'wire')
    is_intl   = int(sender.lower() != receiver.lower())
    cp_risk   = COUNTRIES_UI.get(receiver, 0.5)
    is_cash_f = int(txn_type in ['cash_deposit','cash_withdrawal'])
    ts        = pd.Timestamp(ts_str)
    hour      = ts.hour
    cust_avg  = cust_avg if cust_avg else amount
    vcr       = c24h / (c7d / 7 + 1e-6)

    fv = np.array([
        # Group 1: Amount
        amount, np.log1p(amount), amount / (cust_avg + 1e-6),
        0.50,                                              # percentile — no batch context
        int(amount%1000==0 or amount%500==0 or amount%100==0),
        # Group 2: Threshold / Structuring
        int(amount < CTR_THRESHOLD), int(amount >= CTR_THRESHOLD),
        int(STRUCTURING_LOW <= amount < CTR_THRESHOLD),
        # Group 3: Temporal
        hour, int(ts.dayofweek >= 5),
        int(hour >= 22 or hour < 6), 30.0,
        # Group 4: Velocity
        float(c24h), float(c7d), float(c30d), float(vcr), int(vcr > 3),
        # Group 5: Counterparty
        cp_risk, float(is_sanc), 1.0, float(is_cash_f), 0.0,
        # Group 6: Context
        float(TXN_TYPE_MAP.get(txn_type, 0)), float(is_cash_f),
        float(is_intl), 0.0, 0.0, float(is_pep_flag),
        # Group 7: Graph (no history → defaults)
        1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        # Group 8: Geo / Device
        float(int(geo_flag) or is_intl), 0.0, 0.0, 0.0, 0.0, 0.0,
    ], dtype=np.float32)
    assert len(fv) == 41
    return fv

def score_txn(fvec_raw):
    '''Score a raw 41-dim feature vector. Returns result dict.'''
    X = scaler.transform(fvec_raw.reshape(1,-1)).astype(np.float32)

    xgb_p   = float(xgb_model.predict_proba(X)[0, 1])
    sv      = xgb_explainer.shap_values(X)[0]
    ae_p    = float(ae_score_fn(ae_model, X, AE_THRESHOLD)[0])

    # Rule engine
    amount      = float(fvec_raw[0])
    is_sanc     = bool(fvec_raw[18] > 0.5)
    structuring = bool(fvec_raw[7]  > 0.5)
    is_cash_f   = bool(fvec_raw[23] > 0.5)
    unu_hr      = bool(fvec_raw[10] > 0.5)
    cp_risk     = float(fvec_raw[17])
    c24h        = float(fvec_raw[12])

    rules, rule_s = [], 0.0
    if is_sanc:
        rules.append('BB_SANCTIONS');   rule_s = 1.0
    if structuring:
        rules.append('BB01_STRUCTURING'); rule_s = max(rule_s, 0.60)
    if unu_hr and is_cash_f:
        rules.append('BB07_LATE_NIGHT_CASH'); rule_s = max(rule_s, 0.40)
    if cp_risk >= 0.7 and amount > 5000:
        rules.append('BB15_HIGH_RISK_COUNTRY'); rule_s = max(rule_s, 0.50)
    if c24h >= 5:
        rules.append('BB02_HIGH_VELOCITY'); rule_s = max(rule_s, 0.35)

    trs  = float(np.clip((W_XGB*xgb_p + W_AE*ae_p + W_RULES*rule_s)*100, 0, 100))
    if 'BB_SANCTIONS' in rules:
        trs = max(trs, 80.0)

    band = ('LOW' if trs<=30 else 'MEDIUM' if trs<=55 else 'HIGH' if trs<=75 else 'CRITICAL')

    top5 = np.argsort(np.abs(sv))[::-1][:5]
    shap_top = {FEATURE_COLS[i]: float(sv[i]) for i in top5}

    return {
        'trs_score': round(trs, 2), 'band': band,
        'xgb_score': round(xgb_p*100, 2),
        'ae_score':  round(ae_p*100,  2),
        'rule_score': round(rule_s*100, 2),
        'rules': rules, 'override': 'BB_SANCTIONS' in rules,
        'shap': shap_top,
    }

print('✅ Scoring engine ready')"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 14 — Interactive widget
# ─────────────────────────────────────────────────────────────────────────────
cells.append(code(r"""# @title 🎯 Live Scoring Widget  ← run this cell to launch the form
BAND_STYLE = {
    'LOW':      ('#4CAF50','#E8F5E9','✅'),
    'MEDIUM':   ('#FF9800','#FFF8E1','⚠️'),
    'HIGH':     ('#F44336','#FFEBEE','🔴'),
    'CRITICAL': ('#9C27B0','#F3E5F5','🚨'),
}
RECS = {
    'LOW':      '✅ No action required. Transaction appears normal.',
    'MEDIUM':   '⚠️  Flag for Level-1 analyst review.',
    'HIGH':     '🔴 Escalate to senior analyst. Consider freezing pending investigation.',
    'CRITICAL': '🚨 BLOCK transaction immediately. File SAR. Notify MLRO.',
}

S = {'description_width':'170px'}
L = widgets.Layout(width='390px')

wa  = widgets.BoundedFloatText(value=5000.0, min=1, max=10_000_000,
                                description='💰 Amount (GBP):', style=S, layout=L)
wp  = widgets.Dropdown(options=PAYMENT_UI, value='ACH',
                        description='💳 Payment Type:', style=S, layout=L)
wsc = widgets.Dropdown(options=list(COUNTRIES_UI.keys()), value='UK',
                        description='📤 Sender Country:', style=S, layout=L)
wrc = widgets.Dropdown(options=list(COUNTRIES_UI.keys()), value='UK',
                        description='📥 Receiver Country:', style=S, layout=L)
wts = widgets.Text(value=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                   description='🕐 Timestamp:', style=S, layout=L)
wc1 = widgets.IntSlider(value=0, min=0, max=50, description='Txns last 24h:', style=S, layout=L)
wc7 = widgets.IntSlider(value=0, min=0, max=150, description='Txns last 7d:', style=S, layout=L)

wsan = widgets.ToggleButton(value=False, description='🚫 Sanctioned Entity',
                             button_style='danger',  layout=widgets.Layout(width='185px'))
wpep = widgets.ToggleButton(value=False, description='⚠️  PEP',
                             button_style='warning', layout=widgets.Layout(width='185px'))
wgeo = widgets.ToggleButton(value=False, description='📍 Geo Mismatch',
                             button_style='warning', layout=widgets.Layout(width='185px'))

btn = widgets.Button(description='🔍  SCORE TRANSACTION',
                     button_style='primary',
                     layout=widgets.Layout(width='265px', height='50px'))
out = widgets.Output()

def _on_score(_):
    with out:
        clear_output(wait=True)
        fv = build_fvec(
            amount=wa.value, pay_type=wp.value,
            sender=wsc.value, receiver=wrc.value, ts_str=wts.value,
            is_sanc=wsan.value, is_pep_flag=wpep.value, geo_flag=wgeo.value,
            c24h=wc1.value, c7d=wc7.value, c30d=wc7.value*4,
        )
        r  = score_txn(fv)
        sc = r['trs_score']; band = r['band']
        col, bg, ico = BAND_STYLE[band]

        rules_html = (f'<div style="margin-top:8px;background:#ffcdd2;'
                      f'padding:6px 10px;border-radius:6px">'
                      f'🚨 <b>Rules triggered:</b> {", ".join(r["rules"])}</div>'
                      if r['rules'] else '')
        ov_html = ('<div style="margin-top:6px;background:#e1bee7;padding:6px 10px;'
                   'border-radius:6px;color:#6a1b9a">⚠️ <b>Critical override — sanctions match</b></div>'
                   if r['override'] else '')

        display(HTML(
            f'<div style="border:2.5px solid {col};border-radius:14px;padding:20px;'
            f'background:{bg};margin:8px 0;font-family:sans-serif">'
            f'<h2 style="margin:0;color:{col}">{ico} TRS Score: '
            f'<span style="font-size:1.4em">{sc:.1f}</span> / 100 &nbsp;'
            f'<span style="background:{col};color:white;padding:4px 14px;'
            f'border-radius:20px;font-size:.8em">{band}</span></h2>'
            f'<hr style="border-color:{col}40;margin:10px 0">'
            f'<div style="display:flex;gap:28px;font-size:.95em">'
            f'<span>🌲 XGBoost: <b>{r["xgb_score"]:.1f}</b></span>'
            f'<span>🔬 AE: <b>{r["ae_score"]:.1f}</b></span>'
            f'<span>📋 Rules: <b>{r["rule_score"]:.1f}</b></span>'
            f'</div>{rules_html}{ov_html}</div>'
        ))

        # Gauge
        fig_g = go.Figure(go.Indicator(
            mode='gauge+number',
            value=sc,
            number={'suffix':' / 100','font':{'size':28}},
            title={'text':f'TRS Score — <b>{band}</b>','font':{'size':18}},
            gauge={
                'axis':{'range':[0,100],'tickwidth':1},
                'bar':{'color':col,'thickness':.25},
                'steps':[
                    {'range':[0, 30],'color':'#E8F5E9'},
                    {'range':[30,55],'color':'#FFF8E1'},
                    {'range':[55,75],'color':'#FFEBEE'},
                    {'range':[75,100],'color':'#F3E5F5'},
                ],
                'threshold':{'line':{'color':col,'width':4},'thickness':.75,'value':sc},
            }
        ))
        fig_g.update_layout(height=300, margin=dict(t=60,b=10,l=30,r=30))
        fig_g.show()

        # SHAP bars
        names_s = list(r['shap'].keys())[::-1]
        vals_s  = list(r['shap'].values())[::-1]
        clrs_s  = ['#EF5350' if v>0 else '#42A5F5' for v in vals_s]
        fig_s = go.Figure(go.Bar(
            y=names_s, x=vals_s, orientation='h', marker_color=clrs_s,
            text=[f'{v:+.4f}' for v in vals_s], textposition='outside'))
        fig_s.update_layout(
            title='Top 5 Risk Drivers (SHAP Values)',
            xaxis_title='SHAP value  (red = raises risk · blue = lowers risk)',
            height=320, margin=dict(l=160,t=50,b=30,r=90))
        fig_s.show()

        # Recommendation
        display(HTML(
            f'<div style="background:#F5F5F5;border-left:5px solid {col};'
            f'padding:12px 16px;border-radius:4px;margin-top:6px;font-family:sans-serif">'
            f'<b>Action:</b> {RECS[band]}</div>'
        ))

btn.on_click(_on_score)

display(widgets.VBox([
    widgets.HTML(
        '<div style="background:linear-gradient(135deg,#1565C0,#0288D1);color:white;'
        'padding:16px 24px;border-radius:12px;margin-bottom:10px;font-family:sans-serif">'
        '<h2 style="margin:0">🏦 TRS Live Transaction Scorer</h2>'
        '<p style="margin:4px 0 0;opacity:.9">Enter transaction details → click SCORE TRANSACTION</p>'
        '</div>'),
    widgets.HBox([
        widgets.VBox([wa,wp,wsc,wrc,wts,wc1,wc7],
                     layout=widgets.Layout(gap='4px')),
        widgets.VBox([wsan,wpep,wgeo,
                      widgets.HTML('<br>'), btn],
                     layout=widgets.Layout(gap='8px',margin='0 0 0 24px')),
    ]),
    out,
], layout=widgets.Layout(gap='6px')))"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 15 — Batch demo
# ─────────────────────────────────────────────────────────────────────────────
cells.append(code(r"""# @title 🔁 Demo — Score 5 Example Transactions (no widget needed)
DEMOS = [
    {'desc':'Normal domestic ACH',          'amt':1200,  'pay':'ACH',
     'sen':'UK','rec':'UK','ts':'2022-10-08 14:30:00','san':False,'pep':False,'geo':False},
    {'desc':'Cross-border to Pakistan 3am', 'amt':85000, 'pay':'Cross-border',
     'sen':'UK','rec':'Pakistan','ts':'2022-10-10 03:15:00','san':False,'pep':True,'geo':True},
    {'desc':'Structuring cash deposit',     'amt':9750,  'pay':'Cash Deposit',
     'sen':'UK','rec':'UK','ts':'2022-10-11 23:55:00','san':False,'pep':False,'geo':False},
    {'desc':'Sanctioned entity — UAE wire', 'amt':50000, 'pay':'Cross-border',
     'sen':'UK','rec':'UAE','ts':'2022-10-12 09:00:00','san':True,'pep':False,'geo':True},
    {'desc':'Normal credit card (Spain)',   'amt':350,   'pay':'Credit card',
     'sen':'UK','rec':'Spain','ts':'2022-10-09 16:00:00','san':False,'pep':False,'geo':False},
]

EMO = {'LOW':'🟢','MEDIUM':'🟡','HIGH':'🔴','CRITICAL':'🚨'}
print(f'{"#":<3} {"Description":<35} {"Amount":>9}  {"Score":>6}  {"Band":<10}  Top SHAP driver')
print('-'*100)
for i, t in enumerate(DEMOS, 1):
    fv = build_fvec(t['amt'],t['pay'],t['sen'],t['rec'],t['ts'],
                    t['san'],t['pep'],t['geo'])
    r  = score_txn(fv)
    top_f = max(r['shap'], key=lambda k: abs(r['shap'][k]))
    top_v = r['shap'][top_f]
    print(f"{i:<3} {t['desc']:<35} £{t['amt']:>8,.0f}  "
          f"{r['trs_score']:>6.1f}  {EMO[r['band']]} {r['band']:<8}  "
          f"{top_f} ({top_v:+.3f})")

print()
print('Run the widget cell above to score your own transactions interactively.')"""))

# ─────────────────────────────────────────────────────────────────────────────
# Assemble & save
# ─────────────────────────────────────────────────────────────────────────────
notebook = {
    "nbformat": 4,
    "nbformat_minor": 0,
    "metadata": {
        "colab": {"provenance": [], "toc_visible": True, "collapsed_sections": []},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.0"},
    },
    "cells": cells,
}

out_path = "TRS_AML_Colab.ipynb"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(notebook, f, ensure_ascii=False, indent=1)

print(f"✅ Notebook written: {out_path}")
print(f"   Cells : {len(cells)}")
