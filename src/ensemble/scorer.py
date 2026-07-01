"""
Stage 7 — Ensemble scoring.
Combines XGBoost, Autoencoder, and Rule Engine scores with data-calibrated weights.
Weights calibrated by scipy.minimize on validation set — not hardcoded.
Critical rule override forces TRS score >= 80.
Output bands: LOW <=30 | MEDIUM 31-55 | HIGH 56-75 | CRITICAL >75
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import average_precision_score
from loguru import logger
import joblib
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any


BANDS = {
    "LOW": (0, 30),
    "MEDIUM": (31, 55),
    "HIGH": (56, 75),
    "CRITICAL": (76, 100),
}


def _band(score: float) -> str:
    if score <= 30:
        return "LOW"
    if score <= 55:
        return "MEDIUM"
    if score <= 75:
        return "HIGH"
    return "CRITICAL"


@dataclass
class TRSResult:
    trs_score: float
    band: str
    xgb_score: float
    ae_score: float
    rule_score: float
    weights: dict[str, float]
    rules_triggered: list[str]
    shap_explanation: dict[str, float]
    critical_override: bool
    elapsed_ms: float = 0.0

    def to_dict(self) -> dict:
        return {
            "trs_score": round(self.trs_score, 2),
            "band": self.band,
            "layer_scores": {
                "xgboost": round(self.xgb_score * 100, 2),
                "autoencoder": round(self.ae_score * 100, 2),
                "rules": round(self.rule_score * 100, 2),
            },
            "weights": {k: round(v, 4) for k, v in self.weights.items()},
            "rules_triggered": self.rules_triggered,
            "shap_explanation": {k: round(v, 4) for k, v in self.shap_explanation.items()},
            "critical_override": self.critical_override,
            "elapsed_ms": round(self.elapsed_ms, 2),
        }


class EnsembleScorer:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        ens = cfg["ensemble"]
        self.weights = {
            "xgb": ens["initial_weights"]["xgb"],
            "ae": ens["initial_weights"]["ae"],
            "rules": ens["initial_weights"]["rules"],
        }
        self.critical_override_score = ens["critical_override_score"]

    # ------------------------------------------------------------------
    # Calibration (scipy minimize on val set)
    # ------------------------------------------------------------------
    def calibrate_weights(self,
                          xgb_scores: np.ndarray, ae_scores: np.ndarray,
                          rule_scores: np.ndarray, y_true: np.ndarray) -> dict:
        """Find optimal weights by maximising PR-AUC on validation set."""
        logger.info("Calibrating ensemble weights via scipy.minimize (PR-AUC objective)")

        def neg_pr_auc(w: np.ndarray) -> float:
            w = np.clip(w, 0.01, 1.0)
            w = w / w.sum()
            combined = w[0] * xgb_scores + w[1] * ae_scores + w[2] * rule_scores
            if y_true.sum() == 0:
                return 1.0
            return -average_precision_score(y_true, combined)

        x0 = np.array([self.weights["xgb"], self.weights["ae"], self.weights["rules"]])
        constraints = {"type": "eq", "fun": lambda w: w.sum() - 1.0}
        bounds = [(0.01, 0.99)] * 3

        result = minimize(neg_pr_auc, x0, method="SLSQP", bounds=bounds, constraints=constraints,
                          options={"maxiter": 200, "ftol": 1e-9})

        if result.success:
            w_opt = np.clip(result.x, 0.01, 1.0)
            w_opt = w_opt / w_opt.sum()
            self.weights = {"xgb": float(w_opt[0]), "ae": float(w_opt[1]), "rules": float(w_opt[2])}
            logger.success(f"Calibrated weights: {self.weights}  (PR-AUC={-result.fun:.4f})")
        else:
            logger.warning(f"Weight calibration did not converge: {result.message} — using initial weights")

        return self.weights

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------
    def compute_trs(self,
                    xgb_score: float, ae_score: float, rule_score: float,
                    critical_override: bool,
                    rules_triggered: list[str] | None = None,
                    shap_explanation: dict | None = None,
                    elapsed_ms: float = 0.0) -> TRSResult:
        w = self.weights
        raw = w["xgb"] * xgb_score + w["ae"] * ae_score + w["rules"] * rule_score
        trs_score = round(float(raw * 100), 2)

        if critical_override:
            trs_score = max(trs_score, float(self.critical_override_score))

        trs_score = float(np.clip(trs_score, 0.0, 100.0))
        band = _band(trs_score)

        return TRSResult(
            trs_score=trs_score,
            band=band,
            xgb_score=xgb_score,
            ae_score=ae_score,
            rule_score=rule_score,
            weights=dict(self.weights),
            rules_triggered=rules_triggered or [],
            shap_explanation=shap_explanation or {},
            critical_override=critical_override,
            elapsed_ms=elapsed_ms,
        )

    def batch_score(self,
                    xgb_scores: np.ndarray, ae_scores: np.ndarray,
                    rule_scores: np.ndarray,
                    critical_overrides: np.ndarray | None = None) -> np.ndarray:
        """Vectorised batch scoring. Returns TRS scores 0-100."""
        w = self.weights
        raw = w["xgb"] * xgb_scores + w["ae"] * ae_scores + w["rules"] * rule_scores
        trs = (raw * 100).clip(0, 100)
        if critical_overrides is not None:
            trs = np.where(critical_overrides, np.maximum(trs, self.critical_override_score), trs)
        return trs.astype(np.float32)

    def band_array(self, trs_scores: np.ndarray) -> list[str]:
        return [_band(float(s)) for s in trs_scores]

    # ------------------------------------------------------------------
    # Case creation logic
    # ------------------------------------------------------------------
    @staticmethod
    def should_create_case(band: str) -> bool:
        return band in {"MEDIUM", "HIGH", "CRITICAL"}

    @staticmethod
    def case_score_from_transactions(trs_scores: list[float]) -> float:
        """90th percentile of transaction scores in a case."""
        return float(np.percentile(trs_scores, 90)) if trs_scores else 0.0

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self, path: str | None = None) -> None:
        path = path or str(Path(self.cfg["paths"]["models_dir"]) / "ensemble_weights.pkl")
        joblib.dump(self.weights, path)
        logger.info(f"Ensemble weights saved to {path}")

    def load(self, path: str | None = None) -> None:
        path = path or str(Path(self.cfg["paths"]["models_dir"]) / "ensemble_weights.pkl")
        self.weights = joblib.load(path)
        logger.info(f"Ensemble weights loaded: {self.weights}")
