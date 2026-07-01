"""
Train the full TRS pipeline from Dataset.csv.

Usage:
  python train_from_csv.py
  python train_from_csv.py --csv "C:/path/to/Dataset.csv"
  python train_from_csv.py --skip-ctgan --skip-optuna   # fast dev run

What it does:
  1. Converts Dataset.csv → internal Parquet (via csv_adapter)
  2. Updates config to point at the converted file
  3. Runs the 8-stage TRS training pipeline
  4. Saves all artefacts: XGBoost model, autoencoder, ensemble weights, scaler
  5. Starts the FastAPI scoring server on port 8000
"""
import sys
import argparse
import shutil
import yaml
import numpy as np
import pandas as pd
from pathlib import Path
from loguru import logger
import mlflow

# ensure project root is on sys.path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.data.csv_adapter import save_as_parquet, load_and_adapt
from src.data.loader import DataLoader
from src.data.splitter import TemporalSplitter, FEATURE_COLS
from src.features.engineer import FeatureEngineer, get_feature_matrix
from src.models.xgboost_model import XGBoostTRSModel
from src.models.autoencoder import AutoencoderAnomalyDetector
from src.ensemble.scorer import EnsembleScorer


PARQUET_OUT = str(ROOT / "data" / "raw" / "transactions_labelled.parquet")
DEFAULT_CSV  = r"C:\Users\LENOVO\Documents\Dataset.csv"
CFG_PATH     = str(ROOT / "config.yaml")


def load_cfg() -> dict:
    with open(CFG_PATH) as f:
        return yaml.safe_load(f)


def run(csv_path: str, skip_ctgan: bool = False, skip_optuna: bool = False) -> None:
    cfg = load_cfg()
    mlflow.set_tracking_uri(cfg["paths"]["mlruns_dir"])

    with mlflow.start_run(run_name="trs_csv_train"):
        mlflow.log_param("csv_source", csv_path)
        mlflow.log_param("skip_ctgan",  skip_ctgan)
        mlflow.log_param("skip_optuna", skip_optuna)

        # ────────────────────────────────────────────────────────────────────
        # Stage 0 — Convert CSV → Parquet
        # ────────────────────────────────────────────────────────────────────
        logger.info("=" * 60)
        logger.info("STAGE 0 — CSV → Parquet conversion")
        save_as_parquet(csv_path, PARQUET_OUT)

        # ────────────────────────────────────────────────────────────────────
        # Stage 1 — Load & validate
        # ────────────────────────────────────────────────────────────────────
        logger.info("=" * 60)
        logger.info("STAGE 1 — Data loading & validation")
        # patch cfg to point at converted file
        cfg["paths"]["raw_data"] = PARQUET_OUT
        loader = DataLoader(cfg)
        df_raw = loader.load(PARQUET_OUT)
        mlflow.log_param("n_rows",        len(df_raw))
        mlflow.log_param("n_suspicious",  int((df_raw["label"] == 1).sum()))

        # ────────────────────────────────────────────────────────────────────
        # Stage 2 — Temporal split
        # ────────────────────────────────────────────────────────────────────
        logger.info("=" * 60)
        logger.info("STAGE 2 — Temporal split (70/15/15)")
        splitter = TemporalSplitter(cfg)
        train_df, val_df, test_df = splitter.split(df_raw)
        splitter.save(train_df, val_df, test_df)

        # ────────────────────────────────────────────────────────────────────
        # Stage 3 — CTGAN synthetic augmentation (optional)
        # ────────────────────────────────────────────────────────────────────
        logger.info("=" * 60)
        logger.info("STAGE 3 — CTGAN synthetic data generation")
        synthetic_path = Path(cfg["paths"]["synthetic_dir"]) / "synthetic_suspicious.parquet"

        if skip_ctgan:
            if synthetic_path.exists():
                logger.info("Skipping CTGAN — using cached synthetic data")
                synthetic_df = pd.read_parquet(synthetic_path)
            else:
                logger.warning("skip_ctgan=True but no cached data — running CTGAN")
                skip_ctgan = False

        if not skip_ctgan:
            try:
                from src.data.synthetic import CTGANPipeline
                ctgan = CTGANPipeline(cfg)
                synthetic_df = ctgan.run(train_df)
            except Exception as exc:
                logger.warning(f"CTGAN failed ({exc}) — skipping synthetic augmentation")
                synthetic_df = None

        if skip_ctgan or (not skip_ctgan and 'synthetic_df' in dir() and synthetic_df is not None):
            feature_cols_in_train = [c for c in FEATURE_COLS if c in train_df.columns]
            if synthetic_df is not None and len(synthetic_df) > 0:
                synthetic_train = synthetic_df[
                    [c for c in feature_cols_in_train if c in synthetic_df.columns]
                ].copy()
                synthetic_train["label"] = 1
                train_df = pd.concat([train_df, synthetic_train], ignore_index=True)
                train_df = train_df.sample(frac=1, random_state=cfg["data"]["random_seed"]).reset_index(drop=True)
                logger.info(f"Augmented training set: {len(train_df):,} rows "
                            f"({(train_df['label']==1).sum():,} suspicious)")
        else:
            logger.info("No synthetic augmentation — using original training set")

        # ────────────────────────────────────────────────────────────────────
        # Stage 4 — Feature engineering
        # ────────────────────────────────────────────────────────────────────
        logger.info("=" * 60)
        logger.info("STAGE 4 — Feature engineering (41 features)")
        fe = FeatureEngineer()
        train_fe = fe.build_features(train_df)
        val_fe   = fe.build_features(val_df)
        test_fe  = fe.build_features(test_df)

        X_train = get_feature_matrix(train_fe);  y_train = train_fe["label"].values
        X_val   = get_feature_matrix(val_fe);    y_val   = val_fe["label"].values
        X_test  = get_feature_matrix(test_fe);   y_test  = test_fe["label"].values

        logger.info(f"Feature matrices — train:{X_train.shape}  val:{X_val.shape}  test:{X_test.shape}")

        # ────────────────────────────────────────────────────────────────────
        # Stage 5 — XGBoost + Optuna
        # ────────────────────────────────────────────────────────────────────
        logger.info("=" * 60)
        logger.info("STAGE 5 — XGBoost training + Optuna hyperparameter search")
        xgb_model = XGBoostTRSModel(cfg)

        if skip_optuna:
            logger.info("Skipping Optuna — using default XGBoost params")
            xgb_model.best_params = {
                "n_estimators": 300, "max_depth": 5, "learning_rate": 0.05,
                "subsample": 0.8, "colsample_bytree": 0.8, "scale_pos_weight": 20,
                "gamma": 0.1, "reg_alpha": 0.1, "reg_lambda": 1.0,
            }
        else:
            xgb_model.tune(X_train, y_train)

        xgb_model.train(X_train, y_train, X_val, y_val)
        test_metrics = xgb_model.evaluate(X_test, y_test, split="test")
        xgb_model.save()
        mlflow.log_metrics({f"xgb_{k}": float(v) for k, v in test_metrics.items() if isinstance(v, (int, float))})

        # ────────────────────────────────────────────────────────────────────
        # Stage 6 — Autoencoder anomaly detector
        # ────────────────────────────────────────────────────────────────────
        logger.info("=" * 60)
        logger.info("STAGE 6 — Autoencoder anomaly detector")
        X_train_normal = X_train[y_train == 0]
        X_val_normal   = X_val[y_val == 0]
        logger.info(f"Training autoencoder on {len(X_train_normal):,} normal rows")

        ae_model = AutoencoderAnomalyDetector(cfg)
        ae_model.fit(X_train_normal, X_val_normal)
        ae_model.save()

        ae_val_scores   = ae_model.score(X_val)
        ae_train_scores = ae_model.score(X_train)
        from sklearn.metrics import average_precision_score
        ae_pr = average_precision_score(y_val, ae_val_scores)
        logger.info(f"Autoencoder val PR-AUC: {ae_pr:.4f}")
        mlflow.log_metric("ae_val_pr_auc", ae_pr)

        # ────────────────────────────────────────────────────────────────────
        # Stage 7 — Ensemble weight calibration
        # ────────────────────────────────────────────────────────────────────
        logger.info("=" * 60)
        logger.info("STAGE 7 — Ensemble weight calibration")
        xgb_val_scores  = xgb_model.predict_proba(X_val)
        rule_val_scores = np.zeros(len(X_val), dtype=np.float32)

        ensemble = EnsembleScorer(cfg)
        weights  = ensemble.calibrate_weights(xgb_val_scores, ae_val_scores, rule_val_scores, y_val)
        ensemble.save()
        mlflow.log_params({"w_xgb": weights["xgb"], "w_ae": weights["ae"], "w_rules": weights["rules"]})

        xgb_test_scores  = xgb_model.predict_proba(X_test)
        ae_test_scores   = ae_model.score(X_test)
        trs_test         = ensemble.batch_score(xgb_test_scores, ae_test_scores, np.zeros(len(X_test)))

        from sklearn.metrics import roc_auc_score
        ensemble_pr  = average_precision_score(y_test, trs_test / 100)
        ensemble_roc = roc_auc_score(y_test, trs_test)
        logger.success(f"Final ensemble — test PR-AUC={ensemble_pr:.4f}  ROC-AUC={ensemble_roc:.4f}")
        mlflow.log_metrics({"ensemble_test_pr_auc": ensemble_pr, "ensemble_test_roc_auc": ensemble_roc})

        logger.success("=" * 60)
        logger.success("TRS TRAINING COMPLETE")
        logger.success(f"XGBoost threshold  : {xgb_model.threshold:.4f}")
        logger.success(f"AE anomaly threshold: {ae_model.anomaly_threshold:.6f}")
        logger.success(f"Ensemble weights   : {weights}")
        logger.success(f"Models saved to    : {cfg['paths']['models_dir']}/")
        logger.success("")
        logger.success("To start the scoring API:")
        logger.success("  python -m uvicorn api.app:app --port 8000")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Train TRS model from Dataset.csv")
    p.add_argument("--csv",          default=DEFAULT_CSV,
                   help="Path to Dataset.csv")
    p.add_argument("--skip-ctgan",   action="store_true",
                   help="Skip CTGAN (use cached synthetic data if available)")
    p.add_argument("--skip-optuna",  action="store_true",
                   help="Skip Optuna (use default XGBoost hyperparameters)")
    args = p.parse_args()
    run(csv_path=args.csv, skip_ctgan=args.skip_ctgan, skip_optuna=args.skip_optuna)
