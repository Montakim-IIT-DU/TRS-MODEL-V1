"""
Triton HTTP Client for TRS scoring.
Run AFTER Triton server is up:
    python deploy/triton_client.py

Tests: health check, model metadata, 3 demo transactions, benchmark
"""
import json
import time
import struct
import numpy as np
import requests

TRITON_URL = "http://localhost:8001"   # change to :8000 when using real Docker Triton
MODEL      = "trs_scoring"
N_FEAT     = 41

BAND_ICON = {"LOW": "[LOW]     ", "MEDIUM": "[MEDIUM]  ",
             "HIGH": "[HIGH]    ", "CRITICAL": "[CRITICAL]"}


# ─────────────────────────────────────────────────────────────────
# Raw HTTP helpers (Triton KServe v2 protocol)
# ─────────────────────────────────────────────────────────────────
def health() -> bool:
    try:
        r = requests.get(f"{TRITON_URL}/v2/health/ready", timeout=5)
        return r.status_code == 200
    except Exception:
        return False


def model_meta() -> dict:
    r = requests.get(f"{TRITON_URL}/v2/models/{MODEL}", timeout=5)
    r.raise_for_status()
    return r.json()


def infer(features: np.ndarray, rule_score: np.ndarray | None = None,
          critical: np.ndarray | None = None) -> dict:
    """KServe v2 inference request.

    rule_score / critical are optional — they are computed upstream by the
    Bangladesh Bank RuleEngine (Triton only sees the feature vector, not the
    raw transaction), and default to 0/False if omitted.
    """
    batch = features.shape[0]
    inputs = [{
        "name":     "features",
        "shape":    [batch, N_FEAT],
        "datatype": "FP32",
        "data":     features.flatten().tolist(),
    }]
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
        f"{TRITON_URL}/v2/models/{MODEL}/infer",
        json=payload, timeout=30,
    )
    r.raise_for_status()
    resp = r.json()

    out = {}
    for o in resp["outputs"]:
        name  = o["name"]
        data  = o["data"]
        shape = o["shape"]
        out[name] = np.array(data).reshape(shape)
    return out


# ─────────────────────────────────────────────────────────────────
# Demo transactions (41 features in FEATURE_COLS_ORDERED order)
# rule_score/critical below are illustrative RuleEngine outputs for each
# scenario (in real deployment these come from src.rules.engine.RuleEngine,
# computed upstream since Triton only receives the feature vector).
# ─────────────────────────────────────────────────────────────────
DEMOS = [
    ("Normal salary deposit", np.array([
        50000, 10.82, 1.0, 0.45, 0,      # amount group
        1, 0, 0,                          # threshold/structuring
        10, 0, 0, 7,                      # temporal
        2, 8, 25, 1.0, 0,                 # velocity
        0.05, 0, 0, 0, 0.3,               # counterparty
        1, 0, 0, 0.1, 1, 0,               # context
        3, 2, 0.001, 0.0, 0.3, 0, 0,      # graph
        0, 0, 0, 0.05, 0, 0,              # geo/device
    ], dtype=np.float32), 0.0, False),

    ("Structuring — BDT 9.6L cash-out", np.array([
        960000, 13.77, 3.5, 0.92, 0,      # large amount near CTR
        1, 0, 1,                          # below CTR, structuring
        23, 0, 1, 0,                      # unusual hour
        8, 20, 60, 3.2, 1,                # high velocity + rapid movement
        0.3, 0, 1, 1, 0.8,                # new CP, cash CP
        5, 1, 0, 0.4, 0, 0,               # cash_out type
        5, 8, 0.003, 0.01, 0.1, 0, 1,     # high-risk neighbour
        0, 0, 1, 0.2, 1, 1,               # new device, VPN, channel switch
    ], dtype=np.float32), 0.40, False),

    ("Sanctioned international wire", np.array([
        5000000, 15.42, 8.0, 0.99, 1,     # very large round amount
        0, 1, 0,                          # above CTR
        14, 0, 0, 2,                      # business hours
        2, 5, 12, 1.5, 0,                 # moderate velocity
        0.95, 1, 1, 0, 0.5,               # sanctioned, high risk
        2, 0, 1, 0.9, 0, 1,               # international, high CRS, PEP
        2, 1, 0.002, 0.02, 0.05, 0, 3,    # high-risk neighbours
        1, 1, 1, 0.8, 0, 1,               # geo mismatch, impossible travel
    ], dtype=np.float32), 1.0, True),
]


def print_result(name: str, out: dict, idx: int = 0):
    trs  = float(out["trs_score"][idx, 0])
    band = out["band"][idx, 0]
    if isinstance(band, bytes):
        band = band.decode()
    else:
        band = str(band)
    xgb  = float(out["xgb_prob"][idx, 0])
    ae   = float(out["ae_score"][idx, 0])

    bar  = "#" * int(trs / 2) + "-" * (50 - int(trs / 2))
    icon = BAND_ICON.get(band, "[?]")

    print(f"\n  {'='*60}")
    print(f"  {name}")
    print(f"  {icon}  TRS: {trs:6.2f}  |{bar}|")
    print(f"  XGBoost prob : {xgb:.4f}  ({xgb*100:.2f})")
    print(f"  AE anomaly   : {ae:.4f}  ({ae*100:.2f})")


def main():
    print("\n" + "="*65)
    print("  TRS — Triton Inference Server Client")
    print("="*65)

    # ── Health check ──────────────────────────────────────────────
    print("\n[1] Health check...")
    for attempt in range(10):
        if health():
            print("    Triton server: READY")
            break
        print(f"    Waiting for Triton... ({attempt+1}/10)")
        time.sleep(3)
    else:
        print("    ERROR: Triton not reachable at", TRITON_URL)
        print("    Make sure Docker is running:")
        print("      docker compose -f deploy/docker-compose.yml up -d")
        return

    # ── Model metadata ────────────────────────────────────────────
    print("\n[2] Model metadata...")
    try:
        meta = model_meta()
        print(f"    Model : {meta['name']} (v{meta.get('versions', ['?'])[0]})")
        for inp in meta.get("inputs", []):
            print(f"    Input : {inp['name']}  {inp['datatype']}  {inp['shape']}")
        for out in meta.get("outputs", []):
            print(f"    Output: {out['name']}  {out['datatype']}  {out['shape']}")
    except Exception as e:
        print(f"    Could not fetch metadata: {e}")

    # ── Demo transactions ─────────────────────────────────────────
    print("\n[3] Scoring 3 demo transactions (with rule-engine scores)...")
    for name, feat, rule_score, critical in DEMOS:
        X = feat.reshape(1, N_FEAT)
        t0  = time.perf_counter()
        out = infer(X, np.array([rule_score]), np.array([critical]))
        ms  = (time.perf_counter() - t0) * 1000
        print_result(name, out)
        print(f"  Rule score: {rule_score:.2f}  Critical override: {critical}")
        print(f"  Latency: {ms:.1f} ms  (Triton Python backend + ONNX Runtime)")

    # ── Batch inference ───────────────────────────────────────────
    print("\n[4] Batch inference (3 transactions in one request)...")
    X_batch = np.stack([f for _, f, _, _ in DEMOS])
    rule_batch = np.array([r for _, _, r, _ in DEMOS])
    crit_batch = np.array([c for _, _, _, c in DEMOS])
    t0 = time.perf_counter()
    out_batch = infer(X_batch, rule_batch, crit_batch)
    ms = (time.perf_counter() - t0) * 1000
    print(f"    Batch of 3 scored in {ms:.1f} ms")
    for i, (name, _, _, _) in enumerate(DEMOS):
        trs  = float(out_batch["trs_score"][i, 0])
        band = out_batch["band"][i, 0]
        band = band.decode() if isinstance(band, bytes) else str(band)
        print(f"    [{i+1}] {trs:6.2f}  {band:8s}  {name}")

    # ── Throughput benchmark ──────────────────────────────────────
    print("\n[5] Throughput benchmark (batch=64, 50 iterations)...")
    dummy   = np.random.randn(64, N_FEAT).astype(np.float32)
    n_iter  = 50
    for _ in range(3):            # warm-up
        infer(dummy)
    t0 = time.perf_counter()
    for _ in range(n_iter):
        infer(dummy)
    elapsed = time.perf_counter() - t0
    total   = n_iter * 64
    print(f"    {total:,} transactions in {elapsed:.2f}s")
    print(f"    Throughput : {total/elapsed:,.0f} txn/s")
    print(f"    Latency    : {elapsed/n_iter*1000:.1f} ms per batch")

    print("\n" + "="*65)
    print("  DONE — Triton is serving TRS model via ONNX Runtime")
    print("="*65 + "\n")


if __name__ == "__main__":
    main()
