"""
Test client for the TRS Triton Inference Server.

Usage:
    # Health check
    python deploy/test_client.py --health

    # Score a single synthetic transaction
    python deploy/test_client.py --single

    # Benchmark: 1000 transactions
    python deploy/test_client.py --bench --n 1000

    # Score from a CSV file (raw features pre-computed)
    python deploy/test_client.py --csv path/to/features.csv

Requires:
    pip install tritonclient[http] numpy
"""
import argparse
import time
import json
import numpy as np
import requests

TRITON_URL = "http://localhost:8000"
MODEL_NAME = "trs_scoring"
N_FEATURES = 41


# ─────────────────────────────────────────────────────────────────
# HTTP helpers (uses raw Triton HTTP API — no tritonclient dep)
# ─────────────────────────────────────────────────────────────────
def health_check() -> bool:
    try:
        r = requests.get(f"{TRITON_URL}/v2/health/ready", timeout=5)
        if r.status_code == 200:
            print("Triton server: READY")
            return True
        print(f"Triton server not ready: {r.status_code}")
        return False
    except Exception as e:
        print(f"Connection failed: {e}")
        return False


def model_metadata() -> dict:
    r = requests.get(f"{TRITON_URL}/v2/models/{MODEL_NAME}", timeout=5)
    r.raise_for_status()
    return r.json()


def infer(features: np.ndarray, rule_score: np.ndarray | None = None,
          critical: np.ndarray | None = None) -> dict:
    """
    features: np.ndarray shape [batch, 41] float32
    rule_score/critical: optional [batch] arrays — Bangladesh Bank RuleEngine
    output, computed upstream (Triton only sees the feature vector). Default
    to 0/False if omitted.
    Returns dict with trs_score, band, xgb_prob, ae_score per row.
    """
    batch = features.shape[0]
    inputs = [
        {
            "name": "features",
            "shape": [batch, N_FEATURES],
            "datatype": "FP32",
            "data": features.flatten().tolist(),
        }
    ]
    if rule_score is not None:
        inputs.append({"name": "rule_score", "shape": [batch, 1], "datatype": "FP32",
                       "data": np.asarray(rule_score, dtype=np.float32).reshape(-1).tolist()})
    if critical is not None:
        inputs.append({"name": "critical_override", "shape": [batch, 1], "datatype": "FP32",
                       "data": np.asarray(critical, dtype=np.float32).reshape(-1).tolist()})
    payload = {
        "inputs": inputs,
        "outputs": [
            {"name": "trs_score"},
            {"name": "band"},
            {"name": "xgb_prob"},
            {"name": "ae_score"},
        ],
    }

    r = requests.post(
        f"{TRITON_URL}/v2/models/{MODEL_NAME}/infer",
        json=payload,
        timeout=30,
    )
    r.raise_for_status()
    resp = r.json()

    results = {}
    for output in resp["outputs"]:
        name = output["name"]
        data = output["data"]
        shape = output["shape"]
        results[name] = np.array(data).reshape(shape)

    return results


# ─────────────────────────────────────────────────────────────────
# Tritonclient approach (optional, cleaner for production)
# ─────────────────────────────────────────────────────────────────
def infer_tritonclient(features: np.ndarray) -> dict:
    try:
        import tritonclient.http as httpclient
        import tritonclient.http as grpcclient
    except ImportError:
        raise ImportError("pip install tritonclient[http]")

    client = httpclient.InferenceServerClient(url=TRITON_URL.replace("http://", ""))
    batch  = features.shape[0]

    inp = httpclient.InferInput("features", [batch, N_FEATURES], "FP32")
    inp.set_data_from_numpy(features)

    out_names = ["trs_score", "band", "xgb_prob", "ae_score"]
    outputs = [httpclient.InferRequestedOutput(n) for n in out_names]

    response = client.infer(MODEL_NAME, [inp], outputs=outputs)
    return {n: response.as_numpy(n) for n in out_names}


# ─────────────────────────────────────────────────────────────────
# Demo transactions
# ─────────────────────────────────────────────────────────────────
DEMO_TRANSACTIONS = [
    {
        "name": "Normal salary deposit",
        # 41 features in FEATURE_COLS_ORDERED order:
        # txn_amount, amount_log, amount_vs_avg_ratio, amount_percentile, is_round_amount,
        # below_ctr_threshold, above_ctr_threshold, structuring_pattern,
        # hour_of_day, is_weekend, is_unusual_hour, days_since_last_txn,
        # txn_count_24h, txn_count_7d, txn_count_30d, velocity_change_ratio, rapid_movement_flag,
        # counterparty_country_risk, is_sanctioned, is_new_counterparty, is_cash_counterparty, cp_diversity_ratio,
        # txn_type_encoded, is_cash, is_international, crs_score, band_encoded, is_pep,
        # out_degree, in_degree, pagerank, betweenness, clustering, cycle_flag, high_risk_neighbours,
        # geo_mismatch, impossible_travel, new_device, ip_risk, vpn_flag, channel_switch
        "features": [
            50000, 10.82, 1.0, 0.45, 0,       # amount group
            1, 0, 0,                            # threshold / structuring
            10, 0, 0, 7,                        # temporal
            2, 8, 25, 1.0, 0,                   # velocity
            0.1, 0, 0, 0, 0.2,                  # counterparty
            1, 0, 0, 0.1, 1, 0,                 # context
            3, 2, 0.001, 0.0, 0.3, 0, 0,        # graph
            0, 0, 0, 0.1, 0, 0,                 # geo/device
        ],
        "rule_score": 0.0, "critical": False,
    },
    {
        "name": "Structuring near CTR threshold",
        "features": [
            980000, 13.79, 3.5, 0.92, 0,        # large round-ish amount
            1, 0, 1,                             # below CTR, structuring
            23, 0, 1, 0,                         # unusual hour, same day
            8, 20, 60, 3.2, 1,                   # high velocity
            0.6, 0, 1, 1, 0.8,                   # high country risk, new CP, cash
            0, 1, 0, 0.7, 0, 1,                  # cash, PEP
            5, 8, 0.003, 0.01, 0.1, 1, 2,        # cycle flag, high-risk neighbours
            1, 0, 1, 0.6, 1, 0,                  # geo mismatch, new device, VPN
        ],
        "rule_score": 0.40, "critical": False,
    },
    {
        "name": "Sanctioned counterparty wire",
        "features": [
            5000000, 15.42, 8.0, 0.99, 1,        # very large, round
            0, 1, 0,                              # above CTR
            14, 0, 0, 2,                          # business hours
            1, 3, 10, 1.5, 0,                     # moderate velocity
            0.95, 1, 1, 0, 0.5,                   # sanctioned, new CP
            3, 0, 1, 0.9, 0, 1,                   # international, high CRS, PEP
            2, 1, 0.002, 0.02, 0.05, 0, 3,        # high-risk neighbours
            0, 1, 0, 0.8, 0, 1,                   # impossible travel, channel switch
        ],
        "rule_score": 1.0, "critical": True,
    },
]


def print_result(name: str, results: dict, idx: int = 0) -> None:
    trs   = float(results["trs_score"][idx, 0])
    band  = results["band"][idx, 0].decode() if isinstance(results["band"][idx, 0], bytes) else str(results["band"][idx, 0])
    xgb_p = float(results["xgb_prob"][idx, 0])
    ae_s  = float(results["ae_score"][idx, 0])

    bar_len = int(trs / 2)
    bar = "█" * bar_len + "░" * (50 - bar_len)
    color = {"LOW": "✅", "MEDIUM": "🟡", "HIGH": "🟠", "CRITICAL": "🔴"}.get(band, "❓")

    print(f"\n{'─'*60}")
    print(f"  {color}  {name}")
    print(f"  TRS Score : {trs:6.2f}  [{bar}]")
    print(f"  Band      : {band}")
    print(f"  XGBoost   : {xgb_p:.4f}")
    print(f"  AE Anomaly: {ae_s:.4f}")


# ─────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────
def main():
    global TRITON_URL
    parser = argparse.ArgumentParser(description="TRS Triton test client")
    parser.add_argument("--url",    default=TRITON_URL, help="Triton server URL")
    parser.add_argument("--health", action="store_true", help="Health check only")
    parser.add_argument("--meta",   action="store_true", help="Print model metadata")
    parser.add_argument("--single", action="store_true", help="Score 3 demo transactions")
    parser.add_argument("--bench",  action="store_true", help="Benchmark throughput")
    parser.add_argument("--n",      type=int, default=1000, help="Benchmark requests")
    parser.add_argument("--csv",    type=str, default=None, help="Score from CSV")
    args = parser.parse_args()
    TRITON_URL = args.url

    if args.health or not any([args.meta, args.single, args.bench, args.csv]):
        if not health_check():
            return

    if args.meta:
        print(json.dumps(model_metadata(), indent=2))

    if args.single or not any([args.health, args.meta, args.bench, args.csv]):
        print("\nScoring 3 demo transactions...")
        for txn in DEMO_TRANSACTIONS:
            feat = np.array(txn["features"], dtype=np.float32).reshape(1, N_FEATURES)
            result = infer(feat, np.array([txn["rule_score"]]), np.array([txn["critical"]]))
            print_result(txn["name"], result)

    if args.bench:
        print(f"\nBenchmark: {args.n} requests (batch_size=32)...")
        batch = np.random.randn(32, N_FEATURES).astype(np.float32)
        n_iters = args.n // 32

        # warm-up
        for _ in range(3):
            infer(batch)

        start = time.perf_counter()
        for _ in range(n_iters):
            infer(batch)
        elapsed = time.perf_counter() - start

        total_txns = n_iters * 32
        print(f"  {total_txns:,} transactions in {elapsed:.2f}s")
        print(f"  Throughput : {total_txns / elapsed:,.0f} txn/s")
        print(f"  Latency    : {elapsed / n_iters * 1000:.2f} ms/batch")

    if args.csv:
        import pandas as pd
        df = pd.read_csv(args.csv)
        assert df.shape[1] == N_FEATURES, f"CSV must have {N_FEATURES} columns"
        features = df.values.astype(np.float32)
        print(f"\nScoring {len(features):,} rows from {args.csv}...")
        results = infer(features)
        df["trs_score"] = results["trs_score"][:, 0]
        df["band"]      = [b.decode() if isinstance(b, bytes) else str(b)
                          for b in results["band"][:, 0]]
        out = args.csv.replace(".csv", "_scored.csv")
        df.to_csv(out, index=False)
        print(f"Saved scored file: {out}")


if __name__ == "__main__":
    main()
