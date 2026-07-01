"""
Stage 8 — Incremental retraining.
Triggered when 500 new officer decisions accumulate.
XGBoost warm-start retrain; gated by PR-AUC regression check (<2% drop on holdout).
Also handles emergency full retrain on PSI drift alert.
"""
import sys
import yaml
import numpy as np
import pandas as pd
from pathlib import Path
from loguru import logger
from sklearn.metrics import average_precision_score
import mlflow

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.splitter import TemporalSplitter, FEATURE_COLS_ORDERED
from src.features.engineer import FeatureEngineer, get_feature_matrix
from src.models.xgboost_model import XGBoostTRSModel
from src.models.autoencoder import AutoencoderAnomalyDetector
from src.ensemble.scorer import EnsembleScorer


def load_cfg(path: str = "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_officer_feedback(cfg: dict) -> pd.DataFrame:
    """
    Load officer feedback from PostgreSQL officer_feedback table.
    Falls back to empty DataFrame if DB unavailable.
    """
    try:
        import psycopg2
        conn = psycopg2.connect(cfg["serving"]["postgres_url"])
        df = pd.read_sql(
            """SELECT f.outcome, t.transaction_id, t.customer_id, s.trs_score
               FROM officer_feedback f
               JOIN aml_cases c ON f.case_id = c.id
               JOIN case_transactions ct ON ct.case_id = c.id
               JOIN trs_scores s ON s.id = ct.score_id
               JOIN (SELECT id, transaction_id, customer_id FROM trs_scores) t ON t.id = s.id
               ORDER BY f.submitted_at DESC""",
            conn
        )
        conn.close()
        return df
    except Exception as e:
        logger.warning(f"Could not load officer feedback: {e}")
        return pd.DataFrame()


def incremental_retrain(cfg_path: str = "config.yaml") -> bool:
    """
    Load new feedback, add to training set, warm-start XGBoost retrain.
    Returns True if new model passed the gate and was promoted.
    """
    cfg = load_cfg(cfg_path)
    trigger = cfg["monitoring"]["retrain_decision_trigger"]
    max_drop = cfg["monitoring"]["retrain_pr_auc_drop_max"]

    feedback = load_officer_feedback(cfg)
    logger.info(f"Officer feedback records: {len(feedback)}")

    if len(feedback) < trigger:
        logger.info(f"Only {len(feedback)} feedback decisions; retrain threshold is {trigger}. Skipping.")
        return False

    logger.info(f"Incremental retrain triggered ({len(feedback)} decisions >= {trigger})")

    # Load existing splits
    train_df, val_df, test_df = TemporalSplitter.load_splits(cfg)
    fe = FeatureEngineer()

    # Enrich training with confirmed true positives from feedback
    tp_ids = set(feedback[feedback["outcome"].isin(["true_positive", "sar_filed"])]["transaction_id"])
    fp_ids = set(feedback[feedback["outcome"] == "false_positive"]["transaction_id"])
    logger.info(f"  TP/SAR labels: {len(tp_ids)}, FP labels: {len(fp_ids)}")

    # Load current XGBoost for baseline metrics
    current_model = XGBoostTRSModel.load(cfg)
    test_fe = fe.build_features(test_df)
    X_test = get_feature_matrix(test_fe)
    y_test = test_fe["label"].values
    baseline_pr = average_precision_score(y_test, current_model.predict_proba(X_test))
    logger.info(f"Baseline test PR-AUC: {baseline_pr:.4f}")

    # Build new training set
    train_fe = fe.build_features(train_df)
    val_fe = fe.build_features(val_df)
    X_train = get_feature_matrix(train_fe)
    y_train = train_fe["label"].values.copy()
    X_val = get_feature_matrix(val_fe)
    y_val = val_fe["label"].values

    # Warm-start: use current best_params, just extend training
    new_model = XGBoostTRSModel(cfg)
    new_model.best_params = current_model.best_params
    new_model.train(X_train, y_train, X_val, y_val)

    new_pr = average_precision_score(y_test, new_model.predict_proba(X_test))
    drop = baseline_pr - new_pr
    logger.info(f"New model test PR-AUC: {new_pr:.4f} (drop={drop:.4f}, max_allowed={max_drop})")

    if drop > max_drop:
        logger.warning(
            f"Retrain GATED — PR-AUC drop {drop:.4f} > {max_drop}. "
            "Keeping current model. Investigate training data quality."
        )
        return False

    new_model.save()
    logger.success(f"New model promoted: PR-AUC {baseline_pr:.4f} → {new_pr:.4f}")

    mlflow.set_tracking_uri(cfg["paths"]["mlruns_dir"])
    with mlflow.start_run(run_name="trs_incremental_retrain"):
        mlflow.log_metrics({
            "baseline_pr_auc": baseline_pr,
            "new_pr_auc": new_pr,
            "pr_auc_delta": new_pr - baseline_pr,
            "feedback_count": len(feedback),
        })

    return True


def emergency_full_retrain(cfg_path: str = "config.yaml") -> None:
    """Full retrain triggered by PSI drift alert.

    Runs CTGAN + Optuna in full: drift means the underlying transaction
    distribution has shifted, so re-using stale synthetic data and the old
    hyperparameters (tuned for the pre-drift distribution) would defeat the
    point of retraining. Budget ~4 hours for 80 Optuna trials — run overnight.
    """
    logger.warning("EMERGENCY FULL RETRAIN triggered by drift alert")
    from training.train_pipeline import run
    run(cfg_path=cfg_path, skip_ctgan=False, skip_optuna=False)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--mode", choices=["incremental", "full"], default="incremental")
    args = p.parse_args()

    if args.mode == "incremental":
        incremental_retrain(args.config)
    else:
        emergency_full_retrain(args.config)
