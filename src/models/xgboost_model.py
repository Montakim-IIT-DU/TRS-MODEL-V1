"""
Stage 5 — XGBoost training with Optuna hyperparameter search.
80 Bayesian TPE trials, 5-fold TimeSeriesSplit, objective = PR-AUC.
SHAP TreeExplainer fitted once after best-model training.
Operational threshold: lowest value giving recall >= 0.95 on val PR curve.
"""
import numpy as np
import pandas as pd
import xgboost as xgb
import optuna
import shap
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import (
    average_precision_score, precision_recall_curve,
    roc_auc_score, classification_report,
)
from pathlib import Path
from loguru import logger
import joblib
import mlflow
import yaml

from src.features.engineer import FEATURE_COLS_ORDERED, get_feature_matrix

optuna.logging.set_verbosity(optuna.logging.WARNING)


class XGBoostTRSModel:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.best_params: dict = {}
        self.model: xgb.XGBClassifier | None = None
        self.explainer: shap.TreeExplainer | None = None
        self.threshold: float = 0.5
        self.feature_names = FEATURE_COLS_ORDERED

    # ------------------------------------------------------------------
    # Optuna objective
    # ------------------------------------------------------------------
    def _objective(self, trial: optuna.Trial, X: np.ndarray, y: np.ndarray) -> float:
        sp = self.cfg["xgboost"]["search_space"]
        params = {
            "n_estimators": trial.suggest_int("n_estimators", *sp["n_estimators"]),
            "max_depth": trial.suggest_int("max_depth", *sp["max_depth"]),
            "learning_rate": trial.suggest_float("learning_rate", *sp["learning_rate"], log=True),
            "subsample": trial.suggest_float("subsample", *sp["subsample"]),
            "colsample_bytree": trial.suggest_float("colsample_bytree", *sp["colsample_bytree"]),
            "scale_pos_weight": trial.suggest_float("scale_pos_weight", *sp["scale_pos_weight"]),
            "gamma": trial.suggest_float("gamma", *sp["gamma"]),
            "reg_alpha": trial.suggest_float("reg_alpha", *sp["reg_alpha"]),
            "reg_lambda": trial.suggest_float("reg_lambda", *sp["reg_lambda"]),
            "tree_method": "hist",
            "eval_metric": "aucpr",
            "random_state": self.cfg["xgboost"]["seed"],
            "n_jobs": -1,
        }

        tscv = TimeSeriesSplit(
            n_splits=self.cfg["xgboost"]["cv_splits"],
            gap=self.cfg["xgboost"]["cv_gap"],
        )
        pr_aucs = []
        for fold_idx, (tr_idx, val_idx) in enumerate(tscv.split(X)):
            X_tr, X_val = X[tr_idx], X[val_idx]
            y_tr, y_val = y[tr_idx], y[val_idx]

            clf = xgb.XGBClassifier(**params, early_stopping_rounds=self.cfg["xgboost"]["early_stopping_rounds"])
            clf.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
            proba = clf.predict_proba(X_val)[:, 1]
            if y_val.sum() == 0:
                continue
            pr_aucs.append(average_precision_score(y_val, proba))

        return float(np.mean(pr_aucs)) if pr_aucs else 0.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def tune(self, X_train: np.ndarray, y_train: np.ndarray) -> dict:
        n_trials = self.cfg["xgboost"]["optuna_trials"]
        logger.info(f"Starting Optuna search: {n_trials} trials, TPE sampler")
        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=self.cfg["xgboost"]["seed"]),
        )
        study.optimize(
            lambda trial: self._objective(trial, X_train, y_train),
            n_trials=n_trials,
            show_progress_bar=True,
        )
        self.best_params = study.best_params
        logger.success(f"Best PR-AUC: {study.best_value:.4f} | params: {self.best_params}")
        return self.best_params

    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              X_val: np.ndarray, y_val: np.ndarray) -> "XGBoostTRSModel":
        params = {**self.best_params,
                  "tree_method": "hist",
                  "eval_metric": "aucpr",
                  "random_state": self.cfg["xgboost"]["seed"],
                  "n_jobs": -1,
                  "early_stopping_rounds": self.cfg["xgboost"]["early_stopping_rounds"]}
        logger.info("Training final XGBoost model on full training set")
        self.model = xgb.XGBClassifier(**params)
        self.model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

        # calibrate threshold on validation set
        val_proba = self.model.predict_proba(X_val)[:, 1]
        self.threshold = self._calibrate_threshold(y_val, val_proba)

        # SHAP explainer
        logger.info("Fitting SHAP TreeExplainer")
        self.explainer = shap.TreeExplainer(self.model)

        # evaluate on val
        self._evaluate("val", y_val, val_proba)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]

    def explain(self, X: np.ndarray, top_k: int = 5) -> list[dict]:
        """Return top-k SHAP feature contributions per row."""
        sv = self.explainer.shap_values(X)
        results = []
        for i in range(len(X)):
            row_shap = sv[i] if sv.ndim == 1 else sv[i]
            top_idx = np.argsort(np.abs(row_shap))[::-1][:top_k]
            results.append({
                self.feature_names[j]: float(row_shap[j]) for j in top_idx
            })
        return results

    def _calibrate_threshold(self, y_true: np.ndarray, y_proba: np.ndarray,
                              target_recall: float = 0.95) -> float:
        precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
        # find lowest threshold giving recall >= target
        for thr, rec in zip(thresholds, recall[:-1]):
            if rec >= target_recall:
                logger.info(f"Operational threshold set to {thr:.4f} (recall={rec:.4f})")
                return float(thr)
        # fallback: use threshold at max F1
        f1 = 2 * precision * recall / (precision + recall + 1e-9)
        best_idx = np.argmax(f1[:-1])
        thr = float(thresholds[best_idx])
        logger.warning(f"Could not reach recall={target_recall:.2f}; using F1-optimal threshold={thr:.4f}")
        return thr

    def _evaluate(self, split: str, y_true: np.ndarray, y_proba: np.ndarray) -> dict:
        pr_auc = average_precision_score(y_true, y_proba)
        roc = roc_auc_score(y_true, y_proba)
        y_pred = (y_proba >= self.threshold).astype(int)
        report = classification_report(y_true, y_pred, digits=4, output_dict=True)
        sus = report.get("1", {})
        logger.info(
            f"[{split}] PR-AUC={pr_auc:.4f} ROC-AUC={roc:.4f} "
            f"Precision={sus.get('precision', 0):.4f} "
            f"Recall={sus.get('recall', 0):.4f} "
            f"F1={sus.get('f1-score', 0):.4f} @ threshold={self.threshold:.4f}"
        )
        return {"pr_auc": pr_auc, "roc_auc": roc, **sus}

    def evaluate(self, X: np.ndarray, y: np.ndarray, split: str = "test") -> dict:
        proba = self.predict_proba(X)
        return self._evaluate(split, y, proba)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self, path: str | None = None) -> None:
        path = path or str(Path(self.cfg["paths"]["models_dir"]) / "xgboost_model.pkl")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "model": self.model,
            "best_params": self.best_params,
            "threshold": self.threshold,
            "feature_names": self.feature_names,
        }, path)
        logger.success(f"XGBoost model saved to {path}")

    @classmethod
    def load(cls, cfg: dict, path: str | None = None) -> "XGBoostTRSModel":
        path = path or str(Path(cfg["paths"]["models_dir"]) / "xgboost_model.pkl")
        data = joblib.load(path)
        obj = cls(cfg)
        obj.model = data["model"]
        obj.best_params = data["best_params"]
        obj.threshold = data["threshold"]
        obj.feature_names = data["feature_names"]
        obj.explainer = shap.TreeExplainer(obj.model)
        logger.info(f"XGBoost model loaded from {path}")
        return obj

    def log_to_mlflow(self, run_name: str = "xgboost_trs", metrics: dict | None = None) -> None:
        mlflow.set_tracking_uri(self.cfg["paths"]["mlruns_dir"])
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params(self.best_params)
            mlflow.log_param("threshold", self.threshold)
            if metrics:
                mlflow.log_metrics(metrics)
            mlflow.xgboost.log_model(self.model, "xgboost_model")
        logger.info("Logged to MLflow")
