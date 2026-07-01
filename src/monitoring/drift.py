"""
Stage 8 — Feature drift monitoring.
Evidently AI PSI check run daily.
PSI > 0.2 on >= 3 features triggers emergency full retrain.
"""
import numpy as np
import pandas as pd
from loguru import logger

try:
    from evidently.report import Report
    from evidently.metric_preset import DataDriftPreset
    from evidently import ColumnMapping
    EVIDENTLY_AVAILABLE = True
except ImportError:
    EVIDENTLY_AVAILABLE = False
    logger.warning("evidently not installed. Install with: pip install evidently")

from src.features.engineer import FEATURE_COLS_ORDERED


def _psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index for a single feature."""
    eps = 1e-9
    exp_counts, edges = np.histogram(expected, bins=bins)
    act_counts, _ = np.histogram(actual, bins=edges)
    exp_pct = (exp_counts + eps) / exp_counts.sum()
    act_pct = (act_counts + eps) / act_counts.sum()
    psi = np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct))
    return float(psi)


class DriftMonitor:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.psi_threshold = cfg["monitoring"]["drift_psi_threshold"]
        self.feature_count_threshold = cfg["monitoring"]["drift_feature_count"]
        self.reference_df: pd.DataFrame | None = None

    def set_reference(self, df: pd.DataFrame) -> None:
        """Set training distribution as reference."""
        available = [c for c in FEATURE_COLS_ORDERED if c in df.columns]
        self.reference_df = df[available].copy()
        logger.info(f"Drift reference set: {len(self.reference_df):,} rows")

    def check(self, current_df: pd.DataFrame) -> dict:
        """
        Run PSI check on all features.
        Returns dict with per-feature PSI and drift_triggered flag.
        """
        if self.reference_df is None:
            raise RuntimeError("Call set_reference() before check()")

        available = [c for c in FEATURE_COLS_ORDERED if c in current_df.columns and c in self.reference_df.columns]
        psi_scores: dict[str, float] = {}
        drifted_features: list[str] = []

        for feat in available:
            ref = self.reference_df[feat].dropna().values
            cur = current_df[feat].dropna().values
            if len(ref) < 10 or len(cur) < 10:
                continue
            psi_val = _psi(ref, cur)
            psi_scores[feat] = round(psi_val, 4)
            if psi_val > self.psi_threshold:
                drifted_features.append(feat)

        n_drifted = len(drifted_features)
        drift_triggered = n_drifted >= self.feature_count_threshold

        report = {
            "psi_scores": psi_scores,
            "drifted_features": drifted_features,
            "n_drifted": n_drifted,
            "drift_triggered": drift_triggered,
            "threshold": self.psi_threshold,
        }

        if drift_triggered:
            logger.warning(
                f"DRIFT ALERT: {n_drifted} features with PSI > {self.psi_threshold}: "
                f"{drifted_features}. Emergency retrain required."
            )
        else:
            logger.info(f"Drift check OK: {n_drifted}/{len(available)} features drifted")

        if EVIDENTLY_AVAILABLE and len(current_df) >= 100:
            self._evidently_report(current_df[available])

        return report

    def _evidently_report(self, current_df: pd.DataFrame) -> None:
        try:
            available = [c for c in current_df.columns if c in self.reference_df.columns]
            report = Report(metrics=[DataDriftPreset()])
            report.run(
                reference_data=self.reference_df[available],
                current_data=current_df[available],
            )
            out = self.cfg["paths"]["logs_dir"] + "/drift_report.html"
            report.save_html(out)
            logger.info(f"Evidently drift report saved to {out}")
        except Exception as e:
            logger.warning(f"Evidently report failed: {e}")
