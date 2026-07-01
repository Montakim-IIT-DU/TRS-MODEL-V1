
"""
Full TRS training pipeline — Stages 1-7.
Run: python -m training.train_pipeline
"""
import sys
import yaml
import numpy as np
import pandas as pd
from pathlib import Path
from loguru import logger
import mlflow

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.loader import DataLoader
from src.data.splitter import TemporalSplitter, FEATURE_COLS_ORDERED
from src.data.synthetic import CTGANPipeline
from src.features.engineer import FeatureEngineer, get_feature_matrix
from src.models.xgboost_model import XGBoostTRSModel
from src.models.autoencoder import AutoencoderAnomalyDetector
from src.ensemble.scorer import EnsembleScorer


def load_cfg(path: str = "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def run(cfg_path: str = "config.yaml", skip_ctgan: bool = False,
        skip_optuna: bool = False) -> None:
    cfg = load_cfg(cfg_path)
    mlflow.set_tracking_uri(cfg["paths"]["mlruns_dir"])

    with mlflow.start_run(run_name="trs_full_train"):
        # ----------------------------------------------------------------
        # Stage 1 — Load & validate
        # ----------------------------------------------------------------
        logger.info("=" * 60)
        logger.info("STAGE 1 — Data loading & validation")
        loader = DataLoader(cfg)
        df_raw = loader.load()

        # ----------------------------------------------------------------
        # Stage 2 — Temporal split
        # ----------------------------------------------------------------
        logger.info("=" * 60)
        logger.info("STAGE 2 — Temporal split (70/15/15)")
        splitter = TemporalSplitter(cfg)
        train_df, val_df, test_df = splitter.split(df_raw)
        splitter.save(train_df, val_df, test_df)

        # ----------------------------------------------------------------
        # Stage 3 — CTGAN synthetic data
        # ----------------------------------------------------------------
        logger.info("=" * 60)
        logger.info("STAGE 3 — CTGAN synthetic data generation")
        synthetic_path = Path(cfg["paths"]["synthetic_dir"]) / "synthetic_suspicious.parquet"

        if skip_ctgan and synthetic_path.exists():
            logger.info("Skipping CTGAN (skip_ctgan=True, cached data exists)")
            synthetic_df = pd.read_parquet(synthetic_path)
        else:
            ctgan = CTGANPipeline(cfg)
            synthetic_df = ctgan.run(train_df)

        # Augment training set with synthetic suspicious
        feature_cols_in_train = [c for c in FEATURE_COLS_ORDERED if c in train_df.columns]
        synthetic_train = synthetic_df[[c for c in feature_cols_in_train if c in synthetic_df.columns]].copy()
        synthetic_train["label"] = 1
        train_augmented = pd.concat([train_df, synthetic_train], ignore_index=True)
        train_augmented = train_augmented.sample(frac=1, random_state=cfg["data"]["random_seed"]).reset_index(drop=True)
        logger.info(f"Augmented training set: {len(train_augmented):,} rows "
                    f"({(train_augmented['label']==1).sum():,} suspicious)")

        # ----------------------------------------------------------------
        # Stage 4 — Feature engineering
        # ----------------------------------------------------------------
        logger.info("=" * 60)
        logger.info("STAGE 4 — Feature engineering")
        fe = FeatureEngineer()
        train_fe = fe.build_features(train_augmented)
        val_fe = fe.build_features(val_df)
        test_fe = fe.build_features(test_df)

        X_train = get_feature_matrix(train_fe)
        y_train = train_fe["label"].values
        X_val = get_feature_matrix(val_fe)
        y_val = val_fe["label"].values
        X_test = get_feature_matrix(test_fe)
        y_test = test_fe["label"].values

        logger.info(f"Feature matrix: X_train={X_train.shape} X_val={X_val.shape} X_test={X_test.shape}")

        # ----------------------------------------------------------------
        # Stage 5 — XGBoost + Optuna
        # ----------------------------------------------------------------
        logger.info("=" * 60)
        logger.info("STAGE 5 — XGBoost training + Optuna tuning")
        xgb_model = XGBoostTRSModel(cfg)

        if skip_optuna:
            logger.info("Skipping Optuna (skip_optuna=True) — using default params")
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
        mlflow.log_metrics({f"xgb_{k}": float(v) for k, v in test_metrics.items() if isinstance(v, float)})

        # ----------------------------------------------------------------
        # Stage 6 — Autoencoder
        # ----------------------------------------------------------------
        logger.info("=" * 60)
        logger.info("STAGE 6 — Autoencoder anomaly detector")
        X_train_normal = X_train[y_train == 0]
        X_val_normal = X_val[y_val == 0]
        logger.info(f"Training autoencoder on {len(X_train_normal):,} normal rows")

        ae_model = AutoencoderAnomalyDetector(cfg)
        ae_model.fit(X_train_normal, X_val_normal)
        ae_model.save()

        # quick AE eval
        ae_train_scores = ae_model.score(X_train)
        ae_val_scores = ae_model.score(X_val)
        from sklearn.metrics import average_precision_score
        ae_pr = average_precision_score(y_val, ae_val_scores)
        logger.info(f"Autoencoder val PR-AUC: {ae_pr:.4f}")
        mlflow.log_metric("ae_val_pr_auc", ae_pr)

        # ----------------------------------------------------------------
        # Stage 7 — Ensemble weight calibration
        # ----------------------------------------------------------------
        logger.info("=" * 60)
        logger.info("STAGE 7 — Ensemble weight calibration")

        xgb_val_scores = xgb_model.predict_proba(X_val)
        rule_val_scores = np.zeros(len(X_val), dtype=np.float32)  # approximate for batch calibration

        ensemble = EnsembleScorer(cfg)
        weights = ensemble.calibrate_weights(xgb_val_scores, ae_val_scores, rule_val_scores, y_val)
        ensemble.save()
        mlflow.log_params({"w_xgb": weights["xgb"], "w_ae": weights["ae"], "w_rules": weights["rules"]})

        # final ensemble eval on test set
        xgb_test_scores = xgb_model.predict_proba(X_test)
        ae_test_scores = ae_model.score(X_test)
        trs_test = ensemble.batch_score(xgb_test_scores, ae_test_scores, np.zeros(len(X_test)))
        from sklearn.metrics import roc_auc_score
        ensemble_pr = average_precision_score(y_test, trs_test / 100)
        ensemble_roc = roc_auc_score(y_test, trs_test)
        logger.success(f"Final ensemble: test PR-AUC={ensemble_pr:.4f} ROC-AUC={ensemble_roc:.4f}")
        mlflow.log_metrics({"ensemble_test_pr_auc": ensemble_pr, "ensemble_test_roc_auc": ensemble_roc})

        logger.success("=" * 60)
        logger.success("TRS TRAINING PIPELINE COMPLETE")
        logger.success(f"XGBoost threshold: {xgb_model.threshold:.4f}")
        logger.success(f"AE anomaly threshold: {ae_model.anomaly_threshold:.6f}")
        logger.success(f"Ensemble weights: {weights}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--skip-ctgan", action="store_true", help="Skip CTGAN if cached data exists")
    p.add_argument("--skip-optuna", action="store_true", help="Skip Optuna, use default XGBoost params")
    args = p.parse_args()
    run(cfg_path=args.config, skip_ctgan=args.skip_ctgan, skip_optuna=args.skip_optuna)
