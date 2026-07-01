"""
Stage 4 — Feature engineering.
Produces the canonical 41-feature vector across 8 groups.
At inference time all features must be computable in <20ms using Redis cache.
"""
import numpy as np
import pandas as pd
import networkx as nx
from datetime import datetime, timedelta
from loguru import logger
from typing import Any


FEATURE_COLS_ORDERED = [
    # Group 1 — Amount (5)
    "txn_amount", "amount_log", "amount_vs_avg_ratio", "amount_percentile", "is_round_amount",
    # Group 2 — Threshold / structuring (3)
    "below_ctr_threshold", "above_ctr_threshold", "structuring_pattern",
    # Group 3 — Temporal (4)
    "hour_of_day", "is_weekend", "is_unusual_hour", "days_since_last_txn",
    # Group 4 — Velocity (5)
    "txn_count_24h", "txn_count_7d", "txn_count_30d", "velocity_change_ratio", "rapid_movement_flag",
    # Group 5 — Counterparty (5)
    "counterparty_country_risk", "is_sanctioned", "is_new_counterparty", "is_cash_counterparty", "cp_diversity_ratio",
    # Group 6 — Context (6)
    "txn_type_encoded", "is_cash", "is_international", "crs_score", "band_encoded", "is_pep",
    # Group 7 — Graph (7)
    "out_degree", "in_degree", "pagerank", "betweenness", "clustering", "cycle_flag", "high_risk_neighbours",
    # Group 8 — Geo/device (6)
    "geo_mismatch", "impossible_travel", "new_device", "ip_risk", "vpn_flag", "channel_switch",
]

assert len(FEATURE_COLS_ORDERED) == 41, f"Expected 41 features, got {len(FEATURE_COLS_ORDERED)}"

CTR_THRESHOLD = 1_000_000     # BDT 10 Lakh — Cash Transaction Report threshold
STRUCTURING_LOW = 900_000      # BDT 9 Lakh — lower bound of BB structuring band
UNUSUAL_HOURS_START = 22       # BB07: 10 PM
UNUSUAL_HOURS_END = 6          # BB07: 6 AM
ROUND_AMOUNT_MODULI = [100_000, 50_000, 10_000]   # BDT round amounts
HIGH_RISK_COUNTRY_RISK = 0.7


class FeatureEngineer:
    """
    Batch mode: call build_features(df) on a DataFrame.
    Real-time mode: call build_single(txn_dict, customer_history, graph) per transaction.
    """

    def build_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Build all 41 features for a DataFrame. Assumes raw columns are present."""
        df = df.copy()

        # Group 1 — Amount
        df["txn_amount"] = df["txn_amount"].astype(np.float32)
        df["amount_log"] = np.log1p(df["txn_amount"]).astype(np.float32)
        if "amount_vs_avg_ratio" not in df.columns:
            cust_avg = df.groupby("customer_id")["txn_amount"].transform("mean")
            df["amount_vs_avg_ratio"] = (df["txn_amount"] / (cust_avg + 1e-6)).astype(np.float32)
        if "amount_percentile" not in df.columns:
            df["amount_percentile"] = (df["txn_amount"].rank(pct=True)).astype(np.float32)
        if "is_round_amount" not in df.columns:
            df["is_round_amount"] = self._is_round(df["txn_amount"]).astype(np.int8)

        # Group 2 — Threshold / structuring
        df["below_ctr_threshold"] = (df["txn_amount"] < CTR_THRESHOLD).astype(np.int8)   # < 10L BDT
        df["above_ctr_threshold"] = (df["txn_amount"] >= CTR_THRESHOLD).astype(np.int8)  # >= 10L BDT
        df["structuring_pattern"] = (
            (df["txn_amount"] >= STRUCTURING_LOW) & (df["txn_amount"] < CTR_THRESHOLD)
        ).astype(np.int8)  # 9L-9.99L BDT band

        # Group 3 — Temporal
        if not pd.api.types.is_datetime64_any_dtype(df["timestamp"]):
            df["timestamp"] = pd.to_datetime(df["timestamp"])
        df["hour_of_day"] = df["timestamp"].dt.hour.astype(np.int8)
        df["is_weekend"] = (df["timestamp"].dt.dayofweek >= 5).astype(np.int8)
        df["is_unusual_hour"] = (
            (df["hour_of_day"] >= UNUSUAL_HOURS_START) | (df["hour_of_day"] <= UNUSUAL_HOURS_END)
        ).astype(np.int8)
        if "days_since_last_txn" not in df.columns:
            df = df.sort_values("timestamp")
            df["days_since_last_txn"] = (
                df.groupby("customer_id")["timestamp"]
                .diff()
                .dt.total_seconds()
                .div(86400)
                .fillna(30)
                .astype(np.float32)
            )

        # Group 4 — Velocity (requires pre-computed rolling counts)
        for col in ["txn_count_24h", "txn_count_7d", "txn_count_30d"]:
            if col not in df.columns:
                df[col] = 0
        if "velocity_change_ratio" not in df.columns:
            df["velocity_change_ratio"] = (
                df["txn_count_24h"] / (df["txn_count_7d"] / 7 + 1e-6)
            ).astype(np.float32)
        if "rapid_movement_flag" not in df.columns:
            df["rapid_movement_flag"] = (df["velocity_change_ratio"] > 3).astype(np.int8)

        # Group 5 — Counterparty
        for col in ["counterparty_country_risk", "is_sanctioned", "is_new_counterparty",
                    "is_cash_counterparty", "cp_diversity_ratio"]:
            if col not in df.columns:
                df[col] = 0

        # Group 6 — Context
        if "txn_type_encoded" not in df.columns and "txn_type" in df.columns:
            txn_type_map = {"wire": 0, "ach": 1, "cash_deposit": 2, "cash_withdrawal": 3,
                            "internal_transfer": 4, "fx": 5, "atm": 6}
            df["txn_type_encoded"] = df["txn_type"].map(txn_type_map).fillna(0).astype(np.int8)
        for col in ["is_cash", "is_international", "crs_score", "band_encoded", "is_pep"]:
            if col not in df.columns:
                df[col] = 0

        # Group 7 — Graph (batch: use degree from groupby; graph features require graph object)
        if "out_degree" not in df.columns:
            deg = df.groupby("customer_id")["counterparty_id"].transform("nunique")
            df["out_degree"] = deg.astype(np.int16)
        if "in_degree" not in df.columns:
            deg_in = df.groupby("counterparty_id")["customer_id"].transform("nunique")
            df["in_degree"] = deg_in.astype(np.int16)
        for col in ["pagerank", "betweenness", "clustering"]:
            if col not in df.columns:
                df[col] = 0.0
        if "cycle_flag" not in df.columns:
            df["cycle_flag"] = 0
        if "high_risk_neighbours" not in df.columns:
            df["high_risk_neighbours"] = (
                df.groupby("customer_id")["counterparty_country_risk"]
                .transform(lambda x: (x >= HIGH_RISK_COUNTRY_RISK).sum())
            ).astype(np.int16)

        # Group 8 — Geo/device
        for col in ["geo_mismatch", "impossible_travel", "new_device", "ip_risk", "vpn_flag", "channel_switch"]:
            if col not in df.columns:
                df[col] = 0

        # ensure all 41 columns exist
        missing = [c for c in FEATURE_COLS_ORDERED if c not in df.columns]
        if missing:
            logger.warning(f"Still missing features after engineering: {missing} — filling with 0")
            for c in missing:
                df[c] = 0

        logger.success(f"Feature engineering complete: {len(FEATURE_COLS_ORDERED)} features on {len(df):,} rows")
        return df

    @staticmethod
    def _is_round(amounts: pd.Series) -> pd.Series:
        return (
            (amounts % 1000 == 0) | (amounts % 500 == 0) | (amounts % 100 == 0)
        ).astype(np.int8)

    def build_single(self, txn: dict[str, Any], history: dict[str, Any],
                     graph: nx.DiGraph | None = None) -> np.ndarray:
        """
        Real-time feature vector for a single transaction.
        txn: raw transaction fields
        history: pre-fetched customer history from Redis (rolling counts, avg amount, etc.)
        graph: live NetworkX DiGraph (optional — uses cached degree if None)
        Returns numpy array of shape (41,)
        """
        amount = float(txn.get("txn_amount", 0))
        ts = pd.Timestamp(txn.get("timestamp", datetime.utcnow()))
        hour = ts.hour
        cust_id = txn.get("customer_id", "")
        cp_id = txn.get("counterparty_id", "")

        # Group 1
        cust_avg = history.get("avg_amount", amount)
        amt_pct = history.get("amount_percentile", 0.5)
        f_amount = [
            amount,
            np.log1p(amount),
            amount / (cust_avg + 1e-6),
            amt_pct,
            int(any(amount % m == 0 for m in ROUND_AMOUNT_MODULI)),
        ]

        # Group 2 — BDT thresholds (9L structuring band, 10L CTR)
        f_threshold = [
            int(amount < CTR_THRESHOLD),
            int(amount >= CTR_THRESHOLD),
            int(STRUCTURING_LOW <= amount < CTR_THRESHOLD),
        ]

        # Group 3 — BB07 late night: 10 PM (>=22) to 6 AM (<6)
        days_since = history.get("days_since_last_txn", 30.0)
        f_temporal = [
            hour,
            int(ts.dayofweek >= 5),
            int(hour >= UNUSUAL_HOURS_START or hour < UNUSUAL_HOURS_END),
            days_since,
        ]

        # Group 4
        c24 = history.get("txn_count_24h", 0)
        c7 = history.get("txn_count_7d", 0)
        c30 = history.get("txn_count_30d", 0)
        vcr = c24 / (c7 / 7 + 1e-6)
        f_velocity = [c24, c7, c30, vcr, int(vcr > 3)]

        # Group 5
        cp_country = txn.get("counterparty_country", "US")
        cp_risk = float(txn.get("counterparty_country_risk", 0.1))
        f_counterparty = [
            cp_risk,
            int(txn.get("is_sanctioned", 0)),
            int(history.get("is_new_counterparty", 0)),
            int(txn.get("txn_type", "") in ["cash_deposit", "cash_withdrawal", "atm"]),
            history.get("cp_diversity_ratio", 0.0),
        ]

        # Group 6
        txn_type_map = {"wire": 0, "ach": 1, "cash_deposit": 2, "cash_withdrawal": 3,
                        "internal_transfer": 4, "fx": 5, "atm": 6}
        f_context = [
            txn_type_map.get(txn.get("txn_type", "wire"), 0),
            int(txn.get("txn_type", "") in ["cash_deposit", "cash_withdrawal", "atm"]),
            int(txn.get("is_international", 0)),
            float(txn.get("crs_score", 0.0)),
            int(history.get("band_encoded", 0)),
            int(txn.get("is_pep", 0)),
        ]

        # Group 7 — Graph
        if graph is not None and cust_id in graph:
            out_deg = graph.out_degree(cust_id)
            in_deg = graph.in_degree(cust_id)
            try:
                pr = nx.pagerank(graph).get(cust_id, 0.0)
            except Exception:
                pr = 0.0
            try:
                bt = nx.betweenness_centrality(graph, normalized=True).get(cust_id, 0.0)
            except Exception:
                bt = 0.0
            cl = nx.clustering(graph.to_undirected()).get(cust_id, 0.0) if not graph.is_directed() else 0.0
        else:
            out_deg = history.get("out_degree", 0)
            in_deg = history.get("in_degree", 0)
            pr = history.get("pagerank", 0.0)
            bt = history.get("betweenness", 0.0)
            cl = history.get("clustering", 0.0)

        cycle = int(history.get("cycle_flag", 0))
        hrn = int(history.get("high_risk_neighbours", 0))
        f_graph = [out_deg, in_deg, pr, bt, cl, cycle, hrn]

        # Group 8
        f_geo = [
            int(txn.get("geo_mismatch", 0)),
            int(txn.get("impossible_travel", 0)),
            int(txn.get("new_device", 0)),
            float(txn.get("ip_risk", 0.0)),
            int(txn.get("vpn_flag", 0)),
            int(txn.get("channel_switch", 0)),
        ]

        vector = (f_amount + f_threshold + f_temporal + f_velocity +
                  f_counterparty + f_context + f_graph + f_geo)
        assert len(vector) == 41
        return np.array(vector, dtype=np.float32)


def get_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    """Extract the 41-column feature matrix from an engineered DataFrame."""
    missing = [c for c in FEATURE_COLS_ORDERED if c not in df.columns]
    if missing:
        raise ValueError(f"Missing features: {missing}")
    return df[FEATURE_COLS_ORDERED].values.astype(np.float32)
