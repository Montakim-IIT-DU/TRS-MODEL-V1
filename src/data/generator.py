"""
Generate a realistic sample dataset for TRS model development.
2,000,000 rows; ~0.05% suspicious (y=1).

Amounts are in BDT (Bangladeshi Taka).
BB monitoring indicator fields included for all 29 typologies.
"""
import numpy as np
import pandas as pd
from pathlib import Path
import yaml
from loguru import logger


def load_config(cfg_path: str = "config.yaml") -> dict:
    with open(cfg_path) as f:
        return yaml.safe_load(f)


# Bangladesh-relevant counterparty countries
COUNTRIES = ["BD", "US", "UK", "DE", "AE", "CN", "NG", "IR", "KP", "RU", "SG", "MY", "IN", "PK"]
COUNTRY_RISK = {
    "BD": 0.10, "US": 0.10, "UK": 0.12, "DE": 0.15,
    "AE": 0.55, "CN": 0.50, "NG": 0.72, "IR": 0.95,
    "KP": 0.99, "RU": 0.85, "SG": 0.20, "MY": 0.30,
    "IN": 0.25, "PK": 0.65,
}

TXN_TYPES = ["cash_deposit", "cash_withdrawal", "wire", "ach",
             "internal_transfer", "atm", "pay_order", "fx"]

ACCOUNT_TYPES = ["individual", "proprietorship", "corporate",
                 "student", "housewife", "farmer", "minor", "staff"]

# BDT: 10 Lakh = CTR threshold
CTR_BDT = 1_000_000
STRUCT_LOW_BDT = 900_000

HIGH_RISK_COUNTRIES = ["IR", "KP", "RU", "NG", "PK"]


def _rng(seed: int = 42) -> np.random.Generator:
    return np.random.default_rng(seed)


def generate_dataset(
    n_rows: int = 2_000_000,
    suspicious_ratio: float = 0.0005,
    seed: int = 42,
    output_path: str | None = None,
) -> pd.DataFrame:
    rng = _rng(seed)
    n_sus = max(700, int(n_rows * suspicious_ratio))
    n_norm = n_rows - n_sus
    logger.info(f"Generating {n_norm:,} normal + {n_sus:,} suspicious rows (BDT amounts)")

    # --- timestamps (2 years, ascending) ---
    base_ts = pd.Timestamp("2022-01-01")
    all_ts = pd.to_datetime(
        np.sort(rng.integers(0, int(pd.Timedelta("730 days").total_seconds()), n_rows)),
        unit="s", origin=base_ts,
    )

    # --- IDs ---
    n_customers = 50_000
    customer_ids = rng.integers(1, n_customers + 1, n_rows).astype(str)
    counterparty_ids = rng.integers(1, 80_000 + 1, n_rows).astype(str)

    countries = rng.choice(
        COUNTRIES,
        n_rows,
        p=[0.30, 0.15, 0.08, 0.07, 0.06, 0.07, 0.04, 0.03, 0.01, 0.04, 0.04, 0.04, 0.04, 0.03],
    )
    txn_types = rng.choice(TXN_TYPES, n_rows,
                           p=[0.20, 0.15, 0.12, 0.12, 0.15, 0.12, 0.07, 0.07])

    # Account types (weighted toward individual for Bangladesh retail)
    acct_types = rng.choice(
        ACCOUNT_TYPES, n_rows,
        p=[0.55, 0.12, 0.08, 0.06, 0.06, 0.04, 0.03, 0.06],
    )

    # --- BDT amounts: lognormal, median ~36K BDT ---
    amounts = np.exp(rng.normal(10.5, 1.5, n_rows)).clip(100, 500_000_000)

    # --- label mask ---
    labels = np.zeros(n_rows, dtype=np.int8)
    sus_idx = rng.choice(n_rows, n_sus, replace=False)
    labels[sus_idx] = 1
    sus_bool = np.zeros(n_rows, dtype=bool)   # boolean mask for compound conditions
    sus_bool[sus_idx] = True

    # Suspicious amounts: 40% structuring band (9L-9.99L), 60% high-value
    amounts[sus_idx] = np.where(
        rng.random(n_sus) < 0.40,
        rng.uniform(STRUCT_LOW_BDT, CTR_BDT - 1, n_sus),  # structuring
        np.exp(rng.normal(14.5, 1.5, n_sus)).clip(500_000, 200_000_000),
    )
    countries[sus_idx] = rng.choice(HIGH_RISK_COUNTRIES, n_sus)

    # -------------------------------------------------------
    # Core derived fields
    # -------------------------------------------------------
    hour = all_ts.hour
    dow = all_ts.dayofweek
    is_weekend = (dow >= 5).astype(np.int8)
    is_unusual_hour = ((hour >= 22) | (hour < 6)).astype(np.int8)

    is_cash_arr = np.isin(txn_types, ["cash_deposit", "cash_withdrawal", "atm"]).astype(np.int8)
    is_international_arr = (countries != "BD").astype(np.int8)

    country_risk_arr = np.array([COUNTRY_RISK.get(c, 0.5) for c in countries])
    is_sanctioned_arr = np.isin(countries, ["IR", "KP"]).astype(np.int8)

    crs_score = rng.uniform(0, 1, n_rows).astype(np.float32)
    crs_score[sus_idx] = rng.uniform(0.6, 1.0, n_sus).astype(np.float32)

    is_pep = rng.choice([0, 1], n_rows, p=[0.97, 0.03]).astype(np.int8)
    is_pep[sus_idx] = rng.choice([0, 1], n_sus, p=[0.85, 0.15]).astype(np.int8)

    # BDT-based threshold features
    below_ctr = (amounts < CTR_BDT).astype(np.int8)
    above_ctr = (amounts >= CTR_BDT).astype(np.int8)
    structuring_pattern = ((amounts >= STRUCT_LOW_BDT) & (amounts < CTR_BDT)).astype(np.int8)

    amount_log = np.log1p(amounts)
    amount_vs_avg_ratio = amounts / np.exp(rng.normal(10.5, 0.3, n_rows)).clip(100)
    amount_percentile = (amounts.argsort().argsort() / n_rows).astype(np.float32)
    is_round_amount = (
        (amounts % 100_000 == 0) | (amounts % 50_000 == 0) | (amounts % 10_000 == 0)
    ).astype(np.int8)

    # Velocity (synthetic rolling)
    txn_count_24h = rng.poisson(2, n_rows).astype(np.int16)
    txn_count_7d = rng.poisson(12, n_rows).astype(np.int16)
    txn_count_30d = rng.poisson(45, n_rows).astype(np.int16)
    txn_count_24h[sus_idx] = rng.poisson(12, n_sus).astype(np.int16)
    txn_count_7d[sus_idx] = rng.poisson(50, n_sus).astype(np.int16)
    txn_count_30d[sus_idx] = rng.poisson(150, n_sus).astype(np.int16)

    velocity_change_ratio = (txn_count_24h / (txn_count_7d / 7 + 1e-6)).astype(np.float32)
    rapid_movement_flag = (velocity_change_ratio > 3).astype(np.int8)

    days_since_last = rng.exponential(3, n_rows).astype(np.float32)
    days_since_last[sus_idx] = rng.exponential(0.3, n_sus).astype(np.float32)

    is_new_counterparty = rng.choice([0, 1], n_rows, p=[0.85, 0.15]).astype(np.int8)
    cp_diversity_ratio = rng.uniform(0, 1, n_rows).astype(np.float32)
    is_cash_counterparty = rng.choice([0, 1], n_rows, p=[0.80, 0.20]).astype(np.int8)

    txn_type_encoded = pd.Categorical(txn_types, categories=TXN_TYPES).codes.astype(np.int8)
    band_encoded = rng.integers(0, 4, n_rows).astype(np.int8)

    # Graph features
    out_degree = rng.poisson(5, n_rows).astype(np.int16)
    in_degree = rng.poisson(5, n_rows).astype(np.int16)
    pagerank = rng.beta(1, 10, n_rows).astype(np.float32)
    betweenness = rng.beta(1, 20, n_rows).astype(np.float32)
    clustering = rng.beta(2, 5, n_rows).astype(np.float32)
    cycle_flag = rng.choice([0, 1], n_rows, p=[0.98, 0.02]).astype(np.int8)
    cycle_flag[sus_idx] = rng.choice([0, 1], n_sus, p=[0.55, 0.45]).astype(np.int8)
    high_risk_neighbours = rng.poisson(0.5, n_rows).astype(np.int16)
    high_risk_neighbours[sus_idx] = rng.poisson(3, n_sus).astype(np.int16)

    # Geo/device
    geo_mismatch = rng.choice([0, 1], n_rows, p=[0.96, 0.04]).astype(np.int8)
    impossible_travel = rng.choice([0, 1], n_rows, p=[0.99, 0.01]).astype(np.int8)
    new_device = rng.choice([0, 1], n_rows, p=[0.90, 0.10]).astype(np.int8)
    ip_risk = rng.beta(1, 5, n_rows).astype(np.float32)
    vpn_flag = rng.choice([0, 1], n_rows, p=[0.95, 0.05]).astype(np.int8)
    channel_switch = rng.choice([0, 1], n_rows, p=[0.93, 0.07]).astype(np.int8)

    geo_mismatch[sus_idx] = rng.choice([0, 1], n_sus, p=[0.60, 0.40]).astype(np.int8)
    vpn_flag[sus_idx] = rng.choice([0, 1], n_sus, p=[0.70, 0.30]).astype(np.int8)

    # -------------------------------------------------------
    # BB-specific fields (Bangladesh Bank 29 indicators)
    # -------------------------------------------------------

    # Account metadata
    account_age_days = rng.integers(0, 3650, n_rows).astype(np.int16)
    account_age_days[sus_idx] = rng.integers(0, 365, n_sus).astype(np.int16)

    is_dormant = rng.choice([0, 1], n_rows, p=[0.97, 0.03]).astype(np.int8)
    is_dormant[sus_idx] = rng.choice([0, 1], n_sus, p=[0.80, 0.20]).astype(np.int8)

    is_frozen = rng.choice([0, 1], n_rows, p=[0.999, 0.001]).astype(np.int8)

    # Transaction Profile (TP) limit in BDT — varies by account type
    tp_base = {"individual": 500_000, "proprietorship": 2_000_000, "corporate": 10_000_000,
               "student": 100_000, "housewife": 200_000, "farmer": 200_000,
               "minor": 50_000, "staff": 300_000}
    tp_monthly_limit = np.array([tp_base.get(a, 500_000) for a in acct_types], dtype=np.float32)
    tp_monthly_limit *= rng.uniform(0.8, 1.5, n_rows).astype(np.float32)

    # BB01 — structuring count this month (elevated for suspicious rows in structuring band)
    structuring_count_month = np.zeros(n_rows, dtype=np.int8)
    sus_struct_mask = structuring_pattern[sus_idx].astype(bool)
    _s_mask = sus_idx[sus_struct_mask]
    if len(_s_mask):
        structuring_count_month[_s_mask] = rng.integers(3, 8, len(_s_mask)).astype(np.int8)

    # BB02 — history-like fields
    max_txn_6m = np.exp(rng.normal(11.0, 1.5, n_rows)).clip(1_000, 100_000_000).astype(np.float32)
    max_txn_6m[sus_idx] = amounts[sus_idx] * rng.uniform(0.2, 0.6, n_sus).astype(np.float32)

    txn_count_1d = txn_count_24h.copy()

    weekly_total_bdt = (amounts * txn_count_7d * rng.uniform(0.5, 1.5, n_rows)).astype(np.float32)
    txn_count_6m_avg_monthly = (txn_count_30d * rng.uniform(0.8, 1.2, n_rows)).astype(np.float32)

    monthly_total_bdt = (amounts * txn_count_30d * rng.uniform(0.6, 1.4, n_rows)).astype(np.float32)
    monthly_total_bdt[sus_idx] *= rng.uniform(3, 20, n_sus).astype(np.float32)

    daily_total_bdt = (amounts * txn_count_1d * rng.uniform(0.5, 2.0, n_rows)).astype(np.float32)

    # BB03 — donations
    is_charity_donation = rng.choice([0, 1], n_rows, p=[0.99, 0.01]).astype(np.int8)
    monthly_donation_total_bdt = np.where(
        is_charity_donation,
        rng.uniform(10_000, 5_000_000, n_rows),
        0.0,
    ).astype(np.float32)
    donation_count_month = np.where(
        is_charity_donation,
        rng.integers(1, 15, n_rows),
        0,
    ).astype(np.int8)

    # BB04 — clustered small transactions
    small_txn_counterparties_1d = np.zeros(n_rows, dtype=np.int8)
    small_mask = amounts < 10_000
    small_txn_counterparties_1d[small_mask] = rng.integers(1, 15, small_mask.sum()).astype(np.int8)
    sus_small = sus_bool & small_mask
    if sus_small.sum():
        small_txn_counterparties_1d[sus_small] = rng.integers(10, 20, sus_small.sum()).astype(np.int8)

    # BB05 — quick withdrawal fields
    same_day_withdrawal_count_week = rng.poisson(0.5, n_rows).astype(np.int8)
    same_day_withdrawal_count_week[sus_idx] = rng.poisson(5, n_sus).astype(np.int8)

    withdrawal_pct_next_day = rng.beta(1, 5, n_rows).astype(np.float32)
    withdrawal_pct_next_day[sus_idx] = rng.beta(9, 1, n_sus).astype(np.float32)  # skew high

    rapid_withdrawal_count_10d = rng.poisson(0.3, n_rows).astype(np.int8)
    rapid_withdrawal_count_10d[sus_idx] = rng.poisson(5, n_sus).astype(np.int8)

    # BB06 — multi-branch fragmented deposits
    fragmented_cash_deposits_1d = np.zeros(n_rows, dtype=np.int8)
    cd_mask = np.isin(txn_types, ["cash_deposit"])
    fragmented_cash_deposits_1d[cd_mask & (amounts > 100_000)] = rng.integers(1, 4, (cd_mask & (amounts > 100_000)).sum())
    sus_frag_mask = sus_bool & cd_mask
    if sus_frag_mask.sum():
        fragmented_cash_deposits_1d[sus_frag_mask] = rng.integers(5, 10, sus_frag_mask.sum())

    # BB07 — late-night transaction count
    late_night_txn_count_1d = np.zeros(n_rows, dtype=np.int8)
    late_mask = (hour >= 22) | (hour < 6)
    late_night_txn_count_1d[late_mask] = rng.integers(1, 4, late_mask.sum()).astype(np.int8)
    sus_late = sus_bool & late_mask
    if sus_late.sum():
        late_night_txn_count_1d[sus_late] = rng.integers(5, 12, sus_late.sum()).astype(np.int8)

    # BB08 — crypto keyword flag
    has_crypto_keyword = rng.choice([0, 1], n_rows, p=[0.998, 0.002]).astype(np.int8)
    has_crypto_keyword[sus_idx] = rng.choice([0, 1], n_sus, p=[0.90, 0.10]).astype(np.int8)

    # BB09 — cumulative total for new accounts
    cumulative_total_bdt = np.where(
        account_age_days < 30,
        monthly_total_bdt,
        0.0,
    ).astype(np.float32)

    # BB10 — cheque bounce count
    cheque_bounce_count_1d = np.zeros(n_rows, dtype=np.int8)
    cheque_mask = rng.random(n_rows) < 0.005
    cheque_bounce_count_1d[cheque_mask] = rng.integers(1, 4, cheque_mask.sum()).astype(np.int8)
    sus_cheque = sus_bool & cheque_mask
    if sus_cheque.sum():
        cheque_bounce_count_1d[sus_cheque] = rng.integers(5, 10, sus_cheque.sum()).astype(np.int8)

    # BB12 — proprietorship daily total already computed above

    # BB13 — TP violation tracking
    tp_violation_count_month = np.zeros(n_rows, dtype=np.int8)
    tp_breach = amounts > (3 * tp_monthly_limit)
    tp_violation_count_month[tp_breach] = rng.integers(1, 2, tp_breach.sum()).astype(np.int8)
    sus_tp = sus_bool & tp_breach
    if sus_tp.sum():
        tp_violation_count_month[sus_tp] = rng.integers(2, 5, sus_tp.sum()).astype(np.int8)

    tp_breach_count_3m = (tp_violation_count_month > 0).astype(np.int8) * rng.integers(1, 4, n_rows).astype(np.int8)

    # BB14 — unrelated sender counts
    sender_count_5d = rng.poisson(2, n_rows).astype(np.int8)
    sender_count_5d[sus_idx] = rng.poisson(20, n_sus).astype(np.int8)

    withdrawal_pct_5d = rng.beta(2, 5, n_rows).astype(np.float32)
    withdrawal_pct_5d[sus_idx] = rng.beta(8, 2, n_sus).astype(np.float32)

    sender_count_30d = rng.poisson(8, n_rows).astype(np.int8)
    sender_count_30d[sus_idx] = rng.poisson(25, n_sus).astype(np.int8)

    # BB16/17 — low cash count
    low_cash_count_30d = np.zeros(n_rows, dtype=np.int8)
    low_cash_mask = is_cash_arr.astype(bool) & (amounts <= 100_000)
    low_cash_count_30d[low_cash_mask] = rng.integers(5, 15, low_cash_mask.sum()).astype(np.int8)
    sus_lc = sus_bool & low_cash_mask
    if sus_lc.sum():
        low_cash_count_30d[sus_lc] = rng.integers(20, 35, sus_lc.sum()).astype(np.int8)

    # BB18 — recipient counts
    recipient_count_1d = rng.poisson(1, n_rows).astype(np.int8)
    recipient_count_1d[sus_idx] = rng.poisson(7, n_sus).astype(np.int8)

    # BB19 — small cash count 3d
    small_cash_count_3d = np.zeros(n_rows, dtype=np.int8)
    sc3_mask = is_cash_arr.astype(bool) & (amounts >= 5_000) & (amounts <= 50_000)
    small_cash_count_3d[sc3_mask] = rng.integers(1, 4, sc3_mask.sum()).astype(np.int8)
    sus_sc3 = sus_bool & sc3_mask
    if sus_sc3.sum():
        small_cash_count_3d[sus_sc3] = rng.integers(5, 12, sus_sc3.sum()).astype(np.int8)

    # BB20 — monthly total already exists; mark high-risk customers with elevated CRS
    # (crs_score already elevated for sus_idx above)

    # BB21 — precious metal dealers
    is_precious_metal_dealer = rng.choice([0, 1], n_rows, p=[0.98, 0.02]).astype(np.int8)

    # BB22 — product risk level
    product_risk_level = rng.beta(1, 4, n_rows).astype(np.float32)
    product_risk_level[sus_idx] = rng.beta(4, 1, n_sus).astype(np.float32)

    # BB23 — vulnerable accounts (acct_types already varied)

    # BB24 — monthly cash total
    monthly_cash_total = np.where(is_cash_arr, monthly_total_bdt * 0.6, 0).astype(np.float32)
    monthly_cash_total[sus_idx] *= rng.uniform(2, 10, n_sus).astype(np.float32)

    # BB25 — staff cash deposits in 30 days
    is_staff_account = (acct_types == "staff").astype(np.int8)
    cash_deposit_30d = np.where(
        is_staff_account & is_cash_arr,
        monthly_cash_total * 0.5,
        0.0,
    ).astype(np.float32)

    # BB26 — pay order fields
    is_pay_order = (txn_types == "pay_order").astype(np.int8)
    annual_turnover = rng.uniform(1_000_000, 500_000_000, n_rows).astype(np.float32)
    po_amount = np.where(is_pay_order, amounts, 0.0).astype(np.float32)
    po_age_days = np.where(is_pay_order, rng.integers(0, 365, n_rows), 0).astype(np.int16)
    sus_po = sus_bool & is_pay_order.astype(bool)
    if sus_po.sum():
        po_age_days[sus_po] = rng.integers(180, 400, sus_po.sum()).astype(np.int16)
    parked_po_count = np.where(is_pay_order, rng.integers(0, 5, n_rows), 0).astype(np.int8)

    # BB27 — static data changes
    static_data_changes_2m = rng.choice([0, 1, 2, 3, 4, 5], n_rows,
                                         p=[0.70, 0.15, 0.08, 0.04, 0.02, 0.01]).astype(np.int8)
    static_data_changes_2m[sus_idx] = rng.choice([0, 1, 2, 3, 4, 5], n_sus,
                                                  p=[0.30, 0.20, 0.20, 0.15, 0.10, 0.05]).astype(np.int8)

    # BB28 — dormant already set above; add was_dormant for history
    was_dormant = is_dormant.copy()

    # BB29 — amount return ratio for round-tripping
    amount_return_ratio = rng.beta(1, 5, n_rows).astype(np.float32)
    amount_return_ratio[cycle_flag.astype(bool)] = rng.beta(9, 1, cycle_flag.sum()).astype(np.float32)

    # -------------------------------------------------------
    # Assemble DataFrame
    # -------------------------------------------------------
    df = pd.DataFrame({
        # Core identifiers
        "transaction_id": [f"TXN{i:09d}" for i in range(n_rows)],
        "customer_id": customer_ids,
        "counterparty_id": counterparty_ids,
        "timestamp": all_ts,
        "label": labels,

        # Transaction basics
        "txn_amount": amounts.astype(np.float32),
        "txn_type": txn_types,
        "counterparty_country": countries,

        # Account metadata (BB-specific)
        "account_type": acct_types,
        "account_age_days": account_age_days,
        "is_dormant": is_dormant,
        "is_frozen": is_frozen,
        "tp_monthly_limit": tp_monthly_limit,
        "is_staff_account": is_staff_account,
        "is_precious_metal_dealer": is_precious_metal_dealer,
        "annual_turnover": annual_turnover,
        "is_pay_order": is_pay_order,

        # 41 ML feature columns (pre-computed signals)
        "amount_log": amount_log.astype(np.float32),
        "amount_vs_avg_ratio": amount_vs_avg_ratio.astype(np.float32),
        "amount_percentile": amount_percentile,
        "is_round_amount": is_round_amount,
        "below_ctr_threshold": below_ctr,
        "above_ctr_threshold": above_ctr,
        "structuring_pattern": structuring_pattern,
        "hour_of_day": hour.astype(np.int8),
        "is_weekend": is_weekend,
        "is_unusual_hour": is_unusual_hour,
        "days_since_last_txn": days_since_last,
        "txn_count_24h": txn_count_24h,
        "txn_count_7d": txn_count_7d,
        "txn_count_30d": txn_count_30d,
        "velocity_change_ratio": velocity_change_ratio,
        "rapid_movement_flag": rapid_movement_flag,
        "counterparty_country_risk": country_risk_arr.astype(np.float32),
        "is_sanctioned": is_sanctioned_arr,
        "is_new_counterparty": is_new_counterparty,
        "is_cash_counterparty": is_cash_counterparty,
        "cp_diversity_ratio": cp_diversity_ratio,
        "txn_type_encoded": txn_type_encoded,
        "is_cash": is_cash_arr,
        "is_international": is_international_arr,
        "crs_score": crs_score,
        "band_encoded": band_encoded,
        "is_pep": is_pep,
        "out_degree": out_degree,
        "in_degree": in_degree,
        "pagerank": pagerank,
        "betweenness": betweenness,
        "clustering": clustering,
        "cycle_flag": cycle_flag,
        "high_risk_neighbours": high_risk_neighbours,
        "geo_mismatch": geo_mismatch,
        "impossible_travel": impossible_travel,
        "new_device": new_device,
        "ip_risk": ip_risk,
        "vpn_flag": vpn_flag,
        "channel_switch": channel_switch,

        # Demographic (for fairness audit)
        "nationality": rng.choice(
            ["BD", "IN", "PK", "CN", "UK", "US", "SY", "NG"], n_rows,
            p=[0.55, 0.12, 0.08, 0.06, 0.06, 0.05, 0.05, 0.03],
        ),

        # ---- BB01 — Structuring ----
        "structuring_count_month": structuring_count_month,

        # ---- BB02 — High-value ----
        "max_txn_6m": max_txn_6m,
        "txn_count_1d": txn_count_1d,
        "weekly_total_bdt": weekly_total_bdt,
        "txn_count_6m_avg_monthly": txn_count_6m_avg_monthly.astype(np.float32),
        "monthly_total_bdt": monthly_total_bdt.clip(0, 5e9).astype(np.float32),
        "daily_total_bdt": daily_total_bdt.clip(0, 1e9).astype(np.float32),

        # ---- BB03 — Donations ----
        "is_charity_donation": is_charity_donation,
        "monthly_donation_total_bdt": monthly_donation_total_bdt,
        "donation_count_month": donation_count_month,

        # ---- BB04 — Clustered small ----
        "small_txn_counterparties_1d": small_txn_counterparties_1d,

        # ---- BB05 — Quick withdrawals ----
        "same_day_withdrawal_count_week": same_day_withdrawal_count_week,
        "withdrawal_pct_next_day": withdrawal_pct_next_day,
        "rapid_withdrawal_count_10d": rapid_withdrawal_count_10d,

        # ---- BB06 — Smurfing ----
        "fragmented_cash_deposits_1d": fragmented_cash_deposits_1d,

        # ---- BB07 — Late-night timing ----
        "late_night_txn_count_1d": late_night_txn_count_1d,

        # ---- BB08 — Crypto ----
        "has_crypto_keyword": has_crypto_keyword,

        # ---- BB09 — Early high ----
        "cumulative_total_bdt": cumulative_total_bdt.clip(0, 5e9).astype(np.float32),

        # ---- BB10 — Cheque bounce ----
        "cheque_bounce_count_1d": cheque_bounce_count_1d,

        # ---- BB13 — TP violation ----
        "tp_violation_count_month": tp_violation_count_month,
        "tp_breach_count_3m": tp_breach_count_3m,

        # ---- BB14 — Unrelated A2A ----
        "sender_count_5d": sender_count_5d,
        "withdrawal_pct_5d": withdrawal_pct_5d,

        # ---- BB16/17 — Frequent low cash / many-to-one ----
        "low_cash_count_30d": low_cash_count_30d,
        "sender_count_30d": sender_count_30d,

        # ---- BB18 — One-to-many ----
        "recipient_count_1d": recipient_count_1d,

        # ---- BB19 — Small cash + ATM location ----
        "small_cash_count_3d": small_cash_count_3d,

        # ---- BB22 — Product risk ----
        "product_risk_level": product_risk_level,

        # ---- BB24/25 — Cash volume ----
        "monthly_cash_total": monthly_cash_total.clip(0, 5e9).astype(np.float32),
        "cash_deposit_30d": cash_deposit_30d.clip(0, 5e9).astype(np.float32),

        # ---- BB26 — Pay order ----
        "po_amount": po_amount,
        "po_age_days": po_age_days,
        "parked_po_count": parked_po_count,

        # ---- BB27 — Static data ----
        "static_data_changes_2m": static_data_changes_2m,

        # ---- BB28 — Dormant ----
        "was_dormant": was_dormant,

        # ---- BB29 — Round-tripping ----
        "amount_return_ratio": amount_return_ratio,
    })

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(output_path, index=False)
        logger.info(f"Saved {len(df):,} rows to {output_path}")

    return df


if __name__ == "__main__":
    cfg = load_config()
    generate_dataset(
        n_rows=cfg["data"]["total_rows"],
        suspicious_ratio=0.0005,
        seed=cfg["data"]["random_seed"],
        output_path=cfg["paths"]["raw_data"],
    )
