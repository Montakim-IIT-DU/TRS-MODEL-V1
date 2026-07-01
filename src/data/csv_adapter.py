"""
CSV adapter — converts Dataset.csv (IBF AML synthetic dataset) to the internal TRS schema.

Column mapping:
  Time + Date            → timestamp
  Sender_account         → customer_id
  Receiver_account       → counterparty_id
  Amount                 → txn_amount
  Payment_type           → txn_type (normalised)
  Receiver_bank_location → counterparty_country
  Is_laundering          → label
  Sender_bank_location   → used for is_international
  Payment_currency       → used for is_international
  Received_currency      → used for is_international
"""
import pandas as pd
import numpy as np
from pathlib import Path
from loguru import logger


PAYMENT_TYPE_MAP = {
    "cash deposit":    "cash_deposit",
    "cash withdrawal": "cash_withdrawal",
    "cross-border":    "wire",
    "cheque":          "ach",
    "ach":             "ach",
    "credit card":     "wire",
    "debit card":      "wire",
}

# Country risk scores (0–1).  Higher = higher AML risk.
# Sources: FATF grey/black list membership, Basel AML Index, regional context.
COUNTRY_RISK = {
    "uk":          0.15,
    "usa":         0.15,
    "japan":       0.20,
    "germany":     0.20,
    "france":      0.25,
    "netherlands": 0.25,
    "austria":     0.25,
    "spain":       0.25,
    "italy":       0.30,
    "switzerland": 0.30,
    "india":       0.40,
    "morocco":     0.50,
    "mexico":      0.65,
    "turkey":      0.65,
    "uae":         0.70,
    "albania":     0.70,
    "nigeria":     0.75,
    "pakistan":    0.80,
}
DEFAULT_COUNTRY_RISK = 0.50


def load_and_adapt(csv_path: str) -> pd.DataFrame:
    """
    Load Dataset.csv and return a DataFrame in the TRS internal schema,
    ready to be consumed by DataLoader._validate() and FeatureEngineer.
    """
    logger.info(f"Loading CSV from {csv_path}")
    df = pd.read_csv(csv_path, low_memory=False)
    logger.info(f"Raw CSV: {len(df):,} rows, {df.shape[1]} columns")

    out = pd.DataFrame()

    # ── Timestamp ────────────────────────────────────────────────────────────
    out["timestamp"] = pd.to_datetime(
        df["Date"].astype(str) + " " + df["Time"].astype(str),
        format="%m/%d/%Y %H:%M:%S",   # explicit: Date is MM/DD/YYYY (US format)
        errors="coerce",
    )
    out["timestamp"] = out["timestamp"].dt.tz_localize(None)   # naive UTC

    # ── Core identity ────────────────────────────────────────────────────────
    out["transaction_id"]  = df.index.astype(str)
    out["customer_id"]     = df["Sender_account"].astype(str)
    out["counterparty_id"] = df["Receiver_account"].astype(str)

    # ── Amount ───────────────────────────────────────────────────────────────
    out["txn_amount"] = pd.to_numeric(df["Amount"], errors="coerce").fillna(0.0).astype(np.float32)

    # ── Payment type → normalised txn_type ───────────────────────────────────
    out["txn_type"] = (
        df["Payment_type"]
        .str.lower()
        .str.strip()
        .map(PAYMENT_TYPE_MAP)
        .fillna("wire")          # safe default for unmapped types
    )

    # ── Geography ────────────────────────────────────────────────────────────
    sender_loc = df["Sender_bank_location"].str.lower().str.strip()
    recv_loc   = df["Receiver_bank_location"].str.lower().str.strip()

    out["counterparty_country"] = df["Receiver_bank_location"].str.strip()

    out["counterparty_country_risk"] = (
        recv_loc.map(COUNTRY_RISK).fillna(DEFAULT_COUNTRY_RISK).astype(np.float32)
    )

    # ── International flag ───────────────────────────────────────────────────
    pay_ccy  = df["Payment_currency"].str.lower().str.strip()
    recv_ccy = df["Received_currency"].str.lower().str.strip()
    out["is_international"] = (
        ((sender_loc != recv_loc) | (pay_ccy != recv_ccy))
        .astype(np.int8)
    )

    # ── Cash flag ────────────────────────────────────────────────────────────
    out["is_cash"] = out["txn_type"].isin(["cash_deposit", "cash_withdrawal"]).astype(np.int8)

    # ── Label ────────────────────────────────────────────────────────────────
    out["label"] = pd.to_numeric(df["Is_laundering"], errors="coerce").fillna(0).astype(np.int8)

    # ── Optional metadata (kept for downstream reference) ────────────────────
    out["laundering_type"]    = df["Laundering_type"].fillna("Normal")
    out["payment_currency"]   = df["Payment_currency"].str.strip()
    out["received_currency"]  = df["Received_currency"].str.strip()

    # ── Defaults for columns required by DataLoader._validate ────────────────
    # These will be enriched by FeatureEngineer; set to zero here.
    for col in [
        "below_ctr_threshold", "structuring_pattern",
        "rapid_movement_flag", "cycle_flag",
        "txn_count_24h", "txn_count_7d", "txn_count_30d",
        "is_sanctioned", "is_pep", "crs_score",
    ]:
        out[col] = np.int8(0)

    # drop rows with missing timestamps (should be zero)
    bad_ts = out["timestamp"].isna().sum()
    if bad_ts:
        logger.warning(f"Dropping {bad_ts} rows with unparseable timestamps")
        out = out.dropna(subset=["timestamp"])

    out = out.reset_index(drop=True)
    n_sus = (out["label"] == 1).sum()
    logger.success(
        f"Adapter complete: {len(out):,} rows | "
        f"{n_sus:,} suspicious ({n_sus/len(out):.4%})"
    )
    return out


def save_as_parquet(csv_path: str, out_path: str) -> None:
    """Convert CSV → Parquet so DataLoader.load() can read it."""
    df = load_and_adapt(csv_path)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    logger.success(f"Saved adapted data to {out_path}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Convert Dataset.csv to TRS internal Parquet")
    p.add_argument("--csv",  default=r"C:\Users\LENOVO\Documents\Dataset.csv")
    p.add_argument("--out",  default="data/raw/transactions_labelled.parquet")
    args = p.parse_args()
    save_as_parquet(args.csv, args.out)
