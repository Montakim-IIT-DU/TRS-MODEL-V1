"""
Stage 8 — Fairness audit.
Monthly FPR disparity check per nationality group.
Disparity ratio > 1.25 → investigate.
Disparity ratio > 2.0 → model suspended.
"""
import numpy as np
import pandas as pd
from loguru import logger
from dataclasses import dataclass


@dataclass
class FairnessReport:
    fpr_by_group: dict[str, float]
    disparity_ratio: float
    max_group: str
    min_group: str
    status: str           # "ok" | "investigate" | "suspend"
    message: str


class FairnessAuditor:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.warn_threshold = cfg["monitoring"]["fairness_fpr_warn"]
        self.suspend_threshold = cfg["monitoring"]["fairness_fpr_suspend"]

    def audit(self, df: pd.DataFrame,
              y_true_col: str = "label",
              y_pred_col: str = "predicted_label",
              group_col: str = "nationality") -> FairnessReport:
        """
        Compute FPR per group and disparity ratio.
        df must contain: y_true_col, y_pred_col, group_col.
        """
        required = {y_true_col, y_pred_col, group_col}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Missing columns for fairness audit: {missing}")

        groups = df[group_col].dropna().unique()
        fpr_by_group: dict[str, float] = {}

        for g in groups:
            sub = df[df[group_col] == g]
            neg = sub[sub[y_true_col] == 0]
            if len(neg) < 10:   # skip tiny groups
                continue
            fp = ((neg[y_pred_col] == 1)).sum()
            fpr = fp / len(neg)
            fpr_by_group[str(g)] = round(float(fpr), 4)

        if len(fpr_by_group) < 2:
            return FairnessReport(
                fpr_by_group=fpr_by_group,
                disparity_ratio=1.0,
                max_group="", min_group="",
                status="ok",
                message="Insufficient groups for disparity analysis",
            )

        max_group = max(fpr_by_group, key=fpr_by_group.get)
        min_group = min(fpr_by_group, key=fpr_by_group.get)
        max_fpr = fpr_by_group[max_group]
        min_fpr = fpr_by_group[min_group]
        disparity = max_fpr / (min_fpr + 1e-9)

        if disparity > self.suspend_threshold:
            status = "suspend"
            message = (
                f"CRITICAL — FPR disparity ratio {disparity:.2f} > {self.suspend_threshold}. "
                f"MODEL SUSPENDED. Group '{max_group}' FPR={max_fpr:.4f} vs '{min_group}' FPR={min_fpr:.4f}."
            )
            logger.critical(message)
        elif disparity > self.warn_threshold:
            status = "investigate"
            message = (
                f"WARNING — FPR disparity ratio {disparity:.2f} > {self.warn_threshold}. "
                f"Investigate group '{max_group}' (FPR={max_fpr:.4f}) vs '{min_group}' (FPR={min_fpr:.4f})."
            )
            logger.warning(message)
        else:
            status = "ok"
            message = f"Fairness OK — disparity ratio={disparity:.2f} < {self.warn_threshold}"
            logger.success(message)

        report = FairnessReport(
            fpr_by_group=fpr_by_group,
            disparity_ratio=round(float(disparity), 4),
            max_group=max_group,
            min_group=min_group,
            status=status,
            message=message,
        )
        self._log_report(report)
        return report

    @staticmethod
    def _log_report(report: FairnessReport) -> None:
        logger.info("=== Fairness Audit Report ===")
        for group, fpr in sorted(report.fpr_by_group.items(), key=lambda x: -x[1]):
            logger.info(f"  {group}: FPR={fpr:.4f}")
        logger.info(f"  Disparity ratio: {report.disparity_ratio:.4f}  Status: {report.status}")
