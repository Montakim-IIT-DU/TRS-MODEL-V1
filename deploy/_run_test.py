import sys, json, time
import numpy as np
import requests
sys.stdout.reconfigure(encoding='utf-8')

URL   = "http://localhost:8001"
MODEL = "trs_scoring"
N     = 41

def infer(X, rule_score=None, critical=None):
    inputs = [{"name":"features","shape":list(X.shape),"datatype":"FP32","data":X.flatten().tolist()}]
    if rule_score is not None:
        inputs.append({"name":"rule_score","shape":[X.shape[0],1],"datatype":"FP32",
                       "data":np.asarray(rule_score,dtype=np.float32).reshape(-1).tolist()})
    if critical is not None:
        inputs.append({"name":"critical_override","shape":[X.shape[0],1],"datatype":"FP32",
                       "data":np.asarray(critical,dtype=np.float32).reshape(-1).tolist()})
    payload = {
        "inputs": inputs,
        "outputs": [{"name":"trs_score"},{"name":"band"},{"name":"xgb_prob"},{"name":"ae_score"}]
    }
    r = requests.post(f"{URL}/v2/models/{MODEL}/infer", json=payload, timeout=10)
    r.raise_for_status()
    resp = r.json()
    out = {o["name"]: (o["data"], o["shape"]) for o in resp["outputs"]}
    return out, resp.get("elapsed_ms", 0)

# rule_score/critical: illustrative RuleEngine output per scenario (computed
# upstream in real deployment — Triton only receives the feature vector)
DEMOS = [
    ("Normal salary deposit",
     [50000,10.82,1.0,0.45,0,  1,0,0,  10,0,0,7,  2,8,25,1.0,0,
      0.05,0,0,0,0.3,  1,0,0,0.1,1,0,  3,2,0.001,0.0,0.3,0,0,  0,0,0,0.05,0,0],
     0.0, False),
    ("Structuring BDT 9.6L cash-out",
     [960000,13.77,3.5,0.92,0,  1,0,1,  23,0,1,0,  8,20,60,3.2,1,
      0.3,0,1,1,0.8,  5,1,0,0.4,0,0,  5,8,0.003,0.01,0.1,0,1,  0,0,1,0.2,1,1],
     0.40, False),
    ("Sanctioned international wire",
     [5000000,15.42,8.0,0.99,1,  0,1,0,  14,0,0,2,  2,5,12,1.5,0,
      0.95,1,1,0,0.5,  2,0,1,0.9,0,1,  2,1,0.002,0.02,0.05,0,3,  1,1,1,0.8,0,1],
     1.0, True),
    ("PEP high-risk transfer",
     [3200000,14.98,6.5,0.97,1,  0,1,0,  2,0,0,3,  3,10,28,2.8,1,
      0.75,0,1,0,0.6,  3,0,1,0.85,0,1,  4,3,0.002,0.01,0.1,1,2,  1,0,0,0.5,0,0],
     0.30, False),
]

print()
print("=" * 65)
print("  TRS -- Triton v2 KServe HTTP Protocol -- LIVE SCORING")
print("=" * 65)

# [1] Health
r = requests.get(f"{URL}/v2/health/ready")
print(f"\n[1] GET /v2/health/ready  ->  {r.json()}")

# [2] Model metadata
r = requests.get(f"{URL}/v2/models/{MODEL}")
m = r.json()
print(f"[2] GET /v2/models/{MODEL}  ->  name={m['name']} | {len(m['inputs'])} input | {len(m['outputs'])} outputs")
print(f"    Input : features  FP32  {m['inputs'][0]['shape']}")
for o in m["outputs"]:
    print(f"    Output: {o['name']:10s}  {o['datatype']:6s}  {o['shape']}")

# [3] Score transactions
print(f"\n[3] POST /v2/models/{MODEL}/infer  ({len(DEMOS)} transactions)")
print()
for name, feat, rule_score, critical in DEMOS:
    X = np.array(feat, dtype=np.float32).reshape(1, N)
    out, ms = infer(X, [rule_score], [critical])
    trs  = out["trs_score"][0][0]
    band = out["band"][0][0]
    xgb  = out["xgb_prob"][0][0]
    ae   = out["ae_score"][0][0]
    bar  = "#" * int(trs / 2) + "-" * (50 - int(trs / 2))
    icon = {"LOW":"[LOW]     ","MEDIUM":"[MEDIUM]  ","HIGH":"[HIGH]    ","CRITICAL":"[CRITICAL]"}.get(band,"[?]")
    print(f"  {icon}  {name}")
    print(f"  TRS Score : {trs:6.2f}  |{bar}|")
    print(f"  XGBoost   : {xgb*100:.2f}    AE: {ae*100:.2f}    Rules: {rule_score*100:.2f}    Latency: {ms:.1f} ms")
    print()

# [4] Batch inference
print("[4] Batch inference (4 transactions in 1 request)...")
X_batch = np.stack([np.array(f, dtype=np.float32) for _, f, _, _ in DEMOS])
rule_batch = [r for _, _, r, _ in DEMOS]
crit_batch = [c for _, _, _, c in DEMOS]
out_b, ms_b = infer(X_batch, rule_batch, crit_batch)
print(f"    All 4 scored in {ms_b:.1f} ms (single Triton v2 request)")
for i, (name, _, _, _) in enumerate(DEMOS):
    trs  = out_b["trs_score"][0][i]
    band = out_b["band"][0][i]
    print(f"    [{i+1}] TRS={trs:6.2f}  {band:8s}  {name}")

# [5] Benchmark
print()
print("[5] Throughput benchmark (batch=64, 30 iterations)...")
dummy = np.random.randn(64, N).astype(np.float32)
for _ in range(3): infer(dummy)
t0 = time.perf_counter()
for _ in range(30): infer(dummy)
elapsed = time.perf_counter() - t0
total   = 30 * 64
print(f"    {total:,} transactions in {elapsed:.2f}s")
print(f"    Throughput : {total/elapsed:,.0f} txn/s")
print(f"    Latency    : {elapsed/30*1000:.1f} ms per batch of 64")

print()
print("=" * 65)
print("  LIVE SERVER  :  http://localhost:8001/")
print("  DEMO PAGE    :  http://localhost:8001/")
print("  SWAGGER UI   :  http://localhost:8001/docs")
print("  TRITON HEALTH:  http://localhost:8001/v2/health/ready")
print("=" * 65)
print()
