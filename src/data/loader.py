"""
Stage 1 — Raw data loading and validation.
Loads transactions_labelled.parquet, enforces schema, verifies class ratio.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from loguru import logger
import yaml


REQUIRED_COLS = [
    "transaction_id", "customer_id", "counterparty_id", "timestamp",
    "txn_amount", "txn_type", "counterparty_country", "label",
    "below_ctr_threshold", "structuring_pattern", "rapid_movement_flag",
    "cycle_flag", "counterparty_country_risk", "is_international",
    "txn_count_24h", "txn_count_7d", "txn_count_30d",
    "is_sanctioned", "is_pep", "crs_score",
]


class DataLoader:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.min_ratio = cfg["data"]["suspicious_min_ratio"]
        self.max_ratio = cfg["data"]["suspicious_max_ratio"]

    def load(self, path: str | None = None) -> pd.DataFrame:
        path = path or self.cfg["paths"]["raw_data"]
        logger.info(f"Loading data from {path}")

        if not Path(path).exists():
            raise FileNotFoundError(
                f"Data not found at {path}. "
                "Run: python -m src.data.generator  to generate sample data."
            )

        df = pd.read_parquet(path)
        logger.info(f"Loaded {len(df):,} rows, {df.shape[1]} columns")

        self._validate(df)
        return df

    def _validate(self, df: pd.DataFrame) -> None:
        # schema check
        missing = [c for c in REQUIRED_COLS if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        # null check on label
        null_labels = df["label"].isna().sum()
        if null_labels > 0:
            raise ValueError(f"Found {null_labels} null labels — fix labelling pipeline")

        # label values
        unique_labels = set(df["label"].unique())
        if not unique_labels.issubset({0, 1}):
            raise ValueError(f"Label column contains unexpected values: {unique_labels}")

        # class ratio check
        n_total = len(df)
        n_sus = (df["label"] == 1).sum()
        ratio = n_sus / n_total
        logger.info(f"Class distribution: {n_sus:,} suspicious ({ratio:.4%}) / {n_total - n_sus:,} normal")

        if not (self.min_ratio <= ratio <= self.max_ratio):
            raise ValueError(
                f"Suspicious ratio {ratio:.4%} outside expected range "
                f"[{self.min_ratio:.4%}, {self.max_ratio:.4%}]. "
                "Possible labelling error — investigate before proceeding."
            )

        # timestamp sanity
        if not pd.api.types.is_datetime64_any_dtype(df["timestamp"]):
            logger.warning("timestamp not datetime — converting")
            df["timestamp"] = pd.to_datetime(df["timestamp"])

        # amount sanity
        neg_amounts = (df["txn_amount"] <= 0).sum()
        if neg_amounts > 0:
            logger.warning(f"{neg_amounts} non-positive amounts found — review data")

        logger.success("Data validation passed")


def load_data(cfg_path: str = "config.yaml") -> pd.DataFrame:
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    loader = DataLoader(cfg)
    return loader.load()
