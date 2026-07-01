"""
Stage 2 — Temporal split.
Sort by timestamp, split 70/15/15 (train/val/test).
StandardScaler fit on training set ONLY; transform val and test with training statistics.
No random shuffle — prevents future-SAR contamination.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from loguru import logger
import joblib
import yaml


FEATURE_COLS = [
    "txn_amount", "amount_log", "amount_vs_avg_ratio", "amount_percentile", "is_round_amount",
    "below_ctr_threshold", "above_ctr_threshold", "structuring_pattern",
    "hour_of_day", "is_weekend", "is_unusual_hour", "days_since_last_txn",
    "txn_count_24h", "txn_count_7d", "txn_count_30d", "velocity_change_ratio", "rapid_movement_flag",
    "counterparty_country_risk", "is_sanctioned", "is_new_counterparty", "is_cash_counterparty", "cp_diversity_ratio",
    "txn_type_encoded", "is_cash", "is_international", "crs_score", "band_encoded", "is_pep",
    "out_degree", "in_degree", "pagerank", "betweenness", "clustering", "cycle_flag", "high_risk_neighbours",
    "geo_mismatch", "impossible_travel", "new_device", "ip_risk", "vpn_flag", "channel_switch",
]

# continuous features that get StandardScaler treatment
CONTINUOUS_COLS = [
    "txn_amount", "amount_log", "amount_vs_avg_ratio", "amount_percentile",
    "days_since_last_txn", "txn_count_24h", "txn_count_7d", "txn_count_30d",
    "velocity_change_ratio", "counterparty_country_risk", "crs_score", "cp_diversity_ratio",
    "out_degree", "in_degree", "pagerank", "betweenness", "clustering", "high_risk_neighbours", "ip_risk",
]


class TemporalSplitter:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.train_frac = cfg["data"]["train_frac"]
        self.val_frac = cfg["data"]["val_frac"]
        self.scaler = StandardScaler()

    def split(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        logger.info("Sorting by timestamp (ascending) — no shuffle")
        df = df.sort_values("timestamp").reset_index(drop=True)

        n = len(df)
        n_train = int(n * self.train_frac)
        n_val = int(n * self.val_frac)

        train = df.iloc[:n_train].copy()
        val = df.iloc[n_train: n_train + n_val].copy()
        test = df.iloc[n_train + n_val:].copy()

        logger.info(
            f"Split: train={len(train):,} ({len(train)/n:.1%})  "
            f"val={len(val):,} ({len(val)/n:.1%})  "
            f"test={len(test):,} ({len(test)/n:.1%})"
        )
        self._log_class_dist("train", train)
        self._log_class_dist("val", val)
        self._log_class_dist("test", test)

        # fit scaler on training set ONLY
        logger.info("Fitting StandardScaler on training set only")
        available_continuous = [c for c in CONTINUOUS_COLS if c in train.columns]
        self._last_scaler_cols = available_continuous   # persisted to scaler.pkl for serving
        train[available_continuous] = self.scaler.fit_transform(train[available_continuous])
        val[available_continuous] = self.scaler.transform(val[available_continuous])
        test[available_continuous] = self.scaler.transform(test[available_continuous])

        return train, val, test

    def save(self, train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame,
             out_dir: str | None = None) -> None:
        out_dir = Path(out_dir or self.cfg["paths"]["processed_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)

        train.to_parquet(out_dir / "train.parquet", index=False)
        val.to_parquet(out_dir / "val.parquet", index=False)
        test.to_parquet(out_dir / "test.parquet", index=False)

        scaler_path = Path(self.cfg["paths"]["models_dir"]) / "scaler.pkl"
        scaler_path.parent.mkdir(parents=True, exist_ok=True)
        # Save scaler alongside the column list it was fitted on so serving can
        # apply the same transformation to raw transaction fields before feature engineering.
        joblib.dump({"scaler": self.scaler, "scaler_cols": self._last_scaler_cols}, scaler_path)

        logger.success(f"Splits saved to {out_dir}, scaler to {scaler_path}")

    @staticmethod
    def _log_class_dist(name: str, df: pd.DataFrame) -> None:
        n_sus = (df["label"] == 1).sum()
        logger.info(f"  {name}: {n_sus:,} suspicious ({n_sus/len(df):.4%})")

    @classmethod
    def load_splits(cls, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        d = Path(cfg["paths"]["processed_dir"])
        train = pd.read_parquet(d / "train.parquet")
        val = pd.read_parquet(d / "val.parquet")
        test = pd.read_parquet(d / "test.parquet")
        logger.info(f"Loaded splits: train={len(train):,} val={len(val):,} test={len(test):,}")
        return train, val, test
