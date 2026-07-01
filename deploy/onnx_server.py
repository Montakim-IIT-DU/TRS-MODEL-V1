"""
TRS ONNX Runtime Server — Triton v2 HTTP Protocol Compatible.

Implements the exact same KServe v2 API as NVIDIA Triton Inference Server:
  GET  /v2/health/ready
  GET  /v2/health/live
  GET  /v2/models/trs_scoring
  POST /v2/models/trs_scoring/infer      <-- same as Triton

Also provides:
  GET  /                                 <- live demo HTML page
  GET  /health                           <- simple health JSON
  GET  /docs                             <- Swagger UI
  POST /score                            <- simple scoring endpoint

Run:
    python deploy/onnx_server.py
"""
import sys, json, time, math, joblib, yaml
import numpy as np
import onnxruntime as ort
from pathlib import Path
from datetime import datetime
from typing import Optional, Any
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ROOT       = Path(__file__).resolve().parent.parent
REPO_DIR   = ROOT / "deploy" / "model_repository" / "trs_scoring" / "1"
MODELS_DIR = ROOT / "models"
sys.path.insert(0, str(ROOT))

from src.rules.engine import RuleEngine

FEATURE_COLS = [
    "txn_amount","amount_log","amount_vs_avg_ratio","amount_percentile","is_round_amount",
    "below_ctr_threshold","above_ctr_threshold","structuring_pattern",
    "hour_of_day","is_weekend","is_unusual_hour","days_since_last_txn",
    "txn_count_24h","txn_count_7d","txn_count_30d","velocity_change_ratio","rapid_movement_flag",
    "counterparty_country_risk","is_sanctioned","is_new_counterparty","is_cash_counterparty","cp_diversity_ratio",
    "txn_type_encoded","is_cash","is_international","crs_score","band_encoded","is_pep",
    "out_degree","in_degree","pagerank","betweenness","clustering","cycle_flag","high_risk_neighbours",
    "geo_mismatch","impossible_travel","new_device","ip_risk","vpn_flag","channel_switch",
]
CTR_THRESHOLD   = 1_000_000
STRUCTURING_LOW =   900_000
# Maps serving txn_type → (txn_type_encoded, is_cash) to match training exactly.
# Training encoding (engineer.py): wire=0, ach=1, cash_deposit=2, cash_withdrawal=3,
#                                  internal_transfer=4, fx=5, atm=6
# is_cash=1 for cash_deposit and cash_withdrawal (mirrors csv_adapter.py line 112)
TXN_TYPE_MAP = {
    "wire":              (0, 0),
    "ach":               (1, 0),
    "cash_deposit":      (2, 1),
    "cash_withdrawal":   (3, 1),
    "internal_transfer": (4, 0),
    "fx":                (5, 0),
    "atm":               (6, 1),
    # UI/API aliases → map to nearest training equivalent
    "deposit":           (1, 0),  # non-cash electronic deposit → ach
    "withdrawal":        (3, 1),  # cash counter withdrawal → cash_withdrawal
    "cash_in":           (2, 1),  # alias for cash_deposit
    "cash_out":          (3, 1),  # alias for cash_withdrawal
    "transfer":          (4, 0),  # alias for internal_transfer
    "other":             (0, 0),
}

def _band(s):
    if s<=30: return "LOW"
    if s<=55: return "MEDIUM"
    if s<=75: return "HIGH"
    return "CRITICAL"

# ── app ──────────────────────────────────────────────────────────
app = FastAPI(
    title="TRS — Triton-Compatible ONNX Runtime Server",
    description="Implements Triton KServe v2 HTTP protocol via ONNX Runtime",
    version="1.0.0",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# ── globals ──────────────────────────────────────────────────────
_xgb_sess=_ae_sess=_xgb_in_name=None
_xgb_out_mode="sklearn"
_ae_thr=84.177; _w_xgb=0.75; _w_ae=0.05; _w_rules=0.20
_critical_override_score=80.0
_scaler=None; _scaler_cols=[]; _start=None; _reqs=0
_rule_engine: "RuleEngine | None" = None

@app.on_event("startup")
def _startup():
    global _xgb_sess,_ae_sess,_xgb_in_name,_xgb_out_mode
    global _ae_thr,_w_xgb,_w_ae,_w_rules,_critical_override_score
    global _scaler,_scaler_cols,_start,_rule_engine
    _start = datetime.utcnow().isoformat()
    providers = ["CPUExecutionProvider"]
    _xgb_sess = ort.InferenceSession(str(REPO_DIR/"xgboost.onnx"),    providers=providers)
    _ae_sess  = ort.InferenceSession(str(REPO_DIR/"autoencoder.onnx"), providers=providers)
    _xgb_in_name = _xgb_sess.get_inputs()[0].name
    info = json.loads((REPO_DIR/"export_info.json").read_text())
    _xgb_out_mode = info.get("xgb_output_mode","sklearn")
    meta = json.loads((REPO_DIR/"meta.json").read_text())
    _ae_thr = float(meta["ae_threshold"])
    w = json.loads((REPO_DIR/"ensemble_weights.json").read_text())
    _w_xgb=float(w["xgb"]); _w_ae=float(w["ae"]); _w_rules=float(w.get("rules",0))
    sp = MODELS_DIR/"scaler.pkl"
    if sp.exists():
        sd=joblib.load(sp)
        if isinstance(sd,dict):
            _scaler=sd.get("scaler"); _scaler_cols=sd.get("scaler_cols",[])
    cfg_path = ROOT / "config.yaml"
    if cfg_path.exists():
        cfg = yaml.safe_load(cfg_path.read_text())
        _rule_engine = RuleEngine(cfg)
        _critical_override_score = float(meta.get(
            "critical_override_score", cfg["ensemble"]["critical_override_score"]
        ))
    else:
        _rule_engine = RuleEngine({"rules": {}})
        _critical_override_score = float(meta.get("critical_override_score", 80.0))
    print(f"\n{'='*55}")
    print(f"  TRS ONNX Server  (Triton v2 compatible)")
    print(f"  XGBoost output mode : {_xgb_out_mode}")
    print(f"  AE threshold        : {_ae_thr:.4f}")
    print(f"  Weights             : xgb={_w_xgb} ae={_w_ae} rules={_w_rules}")
    print(f"  Critical override   : >={_critical_override_score}")
    print(f"  Demo page : http://localhost:8001/")
    print(f"  Triton API: http://localhost:8001/v2/health/ready")
    print(f"  Swagger   : http://localhost:8001/docs")
    print(f"{'='*55}\n")

# ── ONNX inference ────────────────────────────────────────────────
def _run(X: np.ndarray, rule_score: Optional[np.ndarray] = None, critical: Optional[np.ndarray] = None):
    xgb_out = _xgb_sess.run(None,{_xgb_in_name: X})
    if _xgb_out_mode=="sklearn" and len(xgb_out)==2 and xgb_out[1].ndim==2:
        xgb_prob = xgb_out[1][:,1].astype(np.float32)
    elif len(xgb_out)==2 and xgb_out[1].ndim==1:
        xgb_prob = xgb_out[1].astype(np.float32)
    else:
        raw=xgb_out[0].flatten()
        xgb_prob=(1/(1+np.exp(-raw))).astype(np.float32)
    ae_recon = _ae_sess.run(None,{"features":X})[0]
    ae_err   = np.mean((X-ae_recon)**2,axis=1)
    ae_score = np.clip(ae_err/(_ae_thr+1e-9),0,1).astype(np.float32)
    if rule_score is None:
        rule_score = np.zeros(X.shape[0], dtype=np.float32)
    if critical is None:
        critical = np.zeros(X.shape[0], dtype=bool)
    trs = (_w_xgb*xgb_prob + _w_ae*ae_score + _w_rules*rule_score)*100
    trs = np.where(critical, np.maximum(trs, _critical_override_score), trs)
    trs = np.clip(trs,0,100).astype(np.float32)
    bands = np.array([_band(float(s)) for s in trs],dtype=object)
    return xgb_prob, ae_score, trs, bands

# ────────────────────────────────────────────────────────────────
# TRITON v2 HTTP PROTOCOL ENDPOINTS
# ────────────────────────────────────────────────────────────────
@app.get("/v2/health/ready")
def triton_ready():
    return {"status":"ready"}

@app.get("/v2/health/live")
def triton_live():
    return {"status":"live"}

@app.get("/v2/models/trs_scoring")
def triton_model_meta():
    return {
        "name": "trs_scoring",
        "versions": ["1"],
        "platform": "python",
        "inputs": [
            {"name":"features","datatype":"FP32","shape":[-1,41]},
            {"name":"rule_score","datatype":"FP32","shape":[-1,1],"optional":True},
            {"name":"critical_override","datatype":"FP32","shape":[-1,1],"optional":True},
        ],
        "outputs": [
            {"name":"trs_score","datatype":"FP32","shape":[-1,1]},
            {"name":"band",     "datatype":"BYTES","shape":[-1,1]},
            {"name":"xgb_prob", "datatype":"FP32","shape":[-1,1]},
            {"name":"ae_score", "datatype":"FP32","shape":[-1,1]},
        ],
    }

@app.post("/v2/models/trs_scoring/infer")
async def triton_infer(request: Request):
    """Triton KServe v2 inference endpoint — same protocol as real Triton."""
    global _reqs
    t0 = time.perf_counter()
    body = await request.json()

    # parse KServe v2 input tensors — "features" required, rule_score/
    # critical_override optional (mirrors the Triton python backend contract;
    # default to 0 when the caller hasn't run the rule engine upstream)
    inp = next(t for t in body["inputs"] if t["name"]=="features")
    shape = inp["shape"]
    data  = inp["data"]
    X = np.array(data,dtype=np.float32).reshape(shape)

    rule_in = next((t for t in body["inputs"] if t["name"]=="rule_score"), None)
    rule_score = np.array(rule_in["data"],dtype=np.float32).reshape(-1) if rule_in else None

    crit_in = next((t for t in body["inputs"] if t["name"]=="critical_override"), None)
    critical = (np.array(crit_in["data"],dtype=np.float32).reshape(-1) > 0.5) if crit_in else None

    xgb_prob, ae_score, trs, bands = _run(X, rule_score, critical)
    _reqs += X.shape[0]
    elapsed = (time.perf_counter()-t0)*1000

    # KServe v2 response format
    return {
        "model_name": "trs_scoring",
        "model_version": "1",
        "outputs": [
            {"name":"trs_score","datatype":"FP32","shape":[X.shape[0],1],
             "data": trs.reshape(-1,1).flatten().tolist()},
            {"name":"band",     "datatype":"BYTES","shape":[X.shape[0],1],
             "data": [str(b) for b in bands.flatten()]},
            {"name":"xgb_prob", "datatype":"FP32","shape":[X.shape[0],1],
             "data": xgb_prob.reshape(-1,1).flatten().tolist()},
            {"name":"ae_score", "datatype":"FP32","shape":[X.shape[0],1],
             "data": ae_score.reshape(-1,1).flatten().tolist()},
        ],
        "id": f"req-{int(time.time()*1000)}",
        "elapsed_ms": round(elapsed,2),
    }

# ────────────────────────────────────────────────────────────────
# SIMPLE /score ENDPOINT
# ────────────────────────────────────────────────────────────────
def _build_features(txn: dict) -> np.ndarray:
    amt = float(txn.get("txn_amount",1000))
    ts_str = txn.get("timestamp",datetime.utcnow().isoformat())
    try: ts=datetime.fromisoformat(ts_str)
    except: ts=datetime.utcnow()
    hour=ts.hour; is_wkd=int(ts.weekday()>=5); is_uh=int(hour>=22 or hour<=6)
    tt = str(txn.get("txn_type", "wire")).lower()
    tt_enc, is_cash = TXN_TYPE_MAP.get(tt, (0, 0))

    # Apply the StandardScaler to ALL 19 continuous columns it was fit on —
    # the model was trained on fully-scaled vectors, so scaling only
    # txn_amount and leaving the other 18 raw would skew the AE/XGBoost
    # inputs out of the distribution they were trained on.
    scaled: dict = {}
    if _scaler and _scaler_cols:
        try:
            raw = np.array([[float(txn.get(c,0)) for c in _scaler_cols]])
            vals = _scaler.transform(raw)[0]
            scaled = dict(zip(_scaler_cols, vals))
        except Exception:
            scaled = {}

    amt_s = float(scaled.get("txn_amount", amt))
    f=[
        amt_s,
        float(scaled.get("amount_log", math.log1p(amt))),
        float(scaled.get("amount_vs_avg_ratio", txn.get("amount_vs_avg_ratio",1))),
        float(scaled.get("amount_percentile", txn.get("amount_percentile",0.5))),
        int(any(amt%m==0 for m in[100000,50000,10000])),
        int(amt<CTR_THRESHOLD),int(amt>=CTR_THRESHOLD),
        int(STRUCTURING_LOW<=amt<CTR_THRESHOLD),
        hour,is_wkd,is_uh,
        float(scaled.get("days_since_last_txn", txn.get("days_since_last_txn",1))),
        float(scaled.get("txn_count_24h", txn.get("txn_count_24h",1))),
        float(scaled.get("txn_count_7d", txn.get("txn_count_7d",5))),
        float(scaled.get("txn_count_30d", txn.get("txn_count_30d",15))),
        float(scaled.get("velocity_change_ratio", txn.get("velocity_change_ratio",1))),
        int(txn.get("rapid_movement_flag",0)),
        float(scaled.get("counterparty_country_risk", txn.get("counterparty_country_risk",0))),
        int(txn.get("is_sanctioned",0)),
        int(txn.get("is_new_counterparty",0)),int(txn.get("is_cash_counterparty",0)),
        float(scaled.get("cp_diversity_ratio", txn.get("cp_diversity_ratio",0.5))),
        tt_enc,is_cash,int(txn.get("is_international",0)),
        float(scaled.get("crs_score", txn.get("crs_score",0))),
        int(txn.get("band_encoded",1)),int(txn.get("is_pep",0)),
        float(scaled.get("out_degree", txn.get("out_degree",1))),
        float(scaled.get("in_degree", txn.get("in_degree",1))),
        float(scaled.get("pagerank", txn.get("pagerank",0.001))),
        float(scaled.get("betweenness", txn.get("betweenness",0))),
        float(scaled.get("clustering", txn.get("clustering",0.3))),
        int(txn.get("cycle_flag",0)),
        float(scaled.get("high_risk_neighbours", txn.get("high_risk_neighbours",0))),
        int(txn.get("geo_mismatch",0)),int(txn.get("impossible_travel",0)),
        int(txn.get("new_device",0)),
        float(scaled.get("ip_risk", txn.get("ip_risk",0))),
        int(txn.get("vpn_flag",0)),int(txn.get("channel_switch",0)),
    ]
    return np.array(f,dtype=np.float32).reshape(1,-1)


def _rule_score_for(txn: dict) -> tuple[float, bool, list[str]]:
    """Run the real Bangladesh Bank rule engine for a transaction.

    onnx_server.py is a stateless demo/Triton-compatible server (no Redis
    customer history), so rules that depend on rolling history default to
    their not-triggered state — this still correctly applies all rules that
    depend only on the current transaction (sanctions, frozen account,
    country risk, crypto keywords, etc).
    """
    if _rule_engine is None:
        return 0.0, False, []
    results, rule_score, critical = _rule_engine.evaluate(txn, {})
    triggered = [r.rule_id for r in results if r.triggered]
    return float(rule_score), bool(critical), triggered

class TxnReq(BaseModel):
    transaction_id: str = "TXN001"; customer_id: str = "CUST001"
    txn_amount: float = Field(50000.0, gt=0)
    txn_type:   str   = "wire"
    counterparty_country_risk: float = Field(0.0,ge=0,le=1)
    is_sanctioned:      int = Field(0,ge=0,le=1)
    is_international:   int = Field(0,ge=0,le=1)
    is_pep:             int = Field(0,ge=0,le=1)
    crs_score:          float = Field(0.0,ge=0,le=1)
    is_new_counterparty:int = Field(0,ge=0,le=1)
    is_cash_counterparty:int= Field(0,ge=0,le=1)
    geo_mismatch:       int = Field(0,ge=0,le=1)
    impossible_travel:  int = Field(0,ge=0,le=1)
    new_device:         int = Field(0,ge=0,le=1)
    vpn_flag:           int = Field(0,ge=0,le=1)
    cycle_flag:         int = Field(0,ge=0,le=1)
    rapid_movement_flag:int = Field(0,ge=0,le=1)
    channel_switch:     int = Field(0,ge=0,le=1)
    ip_risk:            float = Field(0.0,ge=0,le=1)
    txn_count_24h:      float = 1.0; txn_count_7d: float = 5.0
    days_since_last_txn:float = 1.0
    timestamp:          Optional[str] = None

class BatchReq(BaseModel):
    transactions: list[TxnReq]

@app.get("/health")
def health():
    return {"status":"ok","engine":"onnxruntime","version":ort.__version__,
            "triton_protocol":"v2","uptime_since":_start,"requests_served":_reqs,
            "weights":{"xgb":_w_xgb,"ae":_w_ae,"rules":_w_rules},"ae_threshold":_ae_thr}

@app.post("/score")
def score_one(req: TxnReq):
    global _reqs
    t0=time.perf_counter()
    txn=req.model_dump(); txn.setdefault("timestamp",datetime.utcnow().isoformat())
    X=_build_features(txn)
    rule_score, critical, rules_triggered = _rule_score_for(txn)
    xgb_prob,ae_score,trs,bands=_run(X, np.array([rule_score],dtype=np.float32), np.array([critical]))
    _reqs+=1
    return {"transaction_id":req.transaction_id,"trs_score":round(float(trs[0]),2),
            "band":str(bands[0]),
            "layer_scores":{"xgboost":round(float(xgb_prob[0])*100,2),
                            "autoencoder":round(float(ae_score[0])*100,2),
                            "rules":round(rule_score*100,2)},
            "rules_triggered":rules_triggered,
            "critical_override":critical,
            "weights":{"xgb":_w_xgb,"ae":_w_ae,"rules":_w_rules},
            "elapsed_ms":round((time.perf_counter()-t0)*1000,2),"engine":"onnxruntime"}

@app.post("/score/batch")
def score_batch(req: BatchReq):
    global _reqs
    t0=time.perf_counter(); results=[]
    for r in req.transactions:
        txn=r.model_dump(); txn.setdefault("timestamp",datetime.utcnow().isoformat())
        X=_build_features(txn)
        rule_score, critical, rules_triggered = _rule_score_for(txn)
        xgb_prob,ae_score,trs,bands=_run(X, np.array([rule_score],dtype=np.float32), np.array([critical]))
        results.append({"transaction_id":r.transaction_id,"trs_score":round(float(trs[0]),2),
                        "band":str(bands[0]),
                        "layer_scores":{"xgboost":round(float(xgb_prob[0])*100,2),
                                        "autoencoder":round(float(ae_score[0])*100,2),
                                        "rules":round(rule_score*100,2)},
                        "rules_triggered":rules_triggered,
                        "critical_override":critical})
    _reqs+=len(req.transactions)
    return {"results":results,"count":len(results),
            "elapsed_ms":round((time.perf_counter()-t0)*1000,2)}

# ── Elaboration endpoint ──────────────────────────────────────────
@app.post("/score/elaborate")
def score_elaborate(req: TxnReq):
    """Returns a full step-by-step breakdown of how the TRS score was calculated."""
    global _reqs
    t0 = time.perf_counter()
    txn = req.model_dump()
    txn.setdefault("timestamp", datetime.utcnow().isoformat())
    X = _build_features(txn)
    rule_score_v, critical, rules_triggered = _rule_score_for(txn)

    # run both models; also capture raw AE reconstruction for display
    xgb_out = _xgb_sess.run(None, {_xgb_in_name: X})
    if _xgb_out_mode == "sklearn" and len(xgb_out) == 2 and xgb_out[1].ndim == 2:
        xgb_prob_v = float(xgb_out[1][0, 1])
    elif len(xgb_out) == 2 and xgb_out[1].ndim == 1:
        xgb_prob_v = float(xgb_out[1][0])
    else:
        raw = float(xgb_out[0].flatten()[0])
        xgb_prob_v = float(1 / (1 + math.exp(-raw)))

    ae_recon    = _ae_sess.run(None, {"features": X})[0]
    ae_err_raw  = float(np.mean((X - ae_recon) ** 2))
    ae_score_v  = float(np.clip(ae_err_raw / (_ae_thr + 1e-9), 0, 1))
    xgb_w       = _w_xgb   * xgb_prob_v
    ae_w        = _w_ae    * ae_score_v
    rules_w     = _w_rules * rule_score_v
    raw_sum     = xgb_w + ae_w + rules_w
    trs_score   = float(np.clip(raw_sum * 100, 0, 100))
    if critical:
        trs_score = max(trs_score, _critical_override_score)
    band        = _band(trs_score)
    amt         = float(txn.get("txn_amount", 0))

    flag_fields = {
        "is_sanctioned":       "Counterparty is on a sanctions list",
        "is_international":    "Cross-border transaction",
        "is_pep":              "Politically Exposed Person",
        "is_new_counterparty": "First-ever transaction with this counterparty",
        "geo_mismatch":        "Transaction location differs from customer's usual location",
        "impossible_travel":   "Geographically impossible travel between transactions",
        "vpn_flag":            "VPN or proxy detected on originating IP",
        "cycle_flag":          "Part of a detected circular / round-trip transaction",
        "new_device":          "New or previously unregistered device",
        "rapid_movement_flag": "Funds moved rapidly after receipt (within 24 h)",
        "channel_switch":      "Unusual switch of banking channel",
        "is_cash_counterparty":"Counterparty primarily deals in cash",
    }
    active_flags = [{"flag": k, "meaning": v} for k, v in flag_fields.items() if txn.get(k, 0)]

    cr = float(txn.get("counterparty_country_risk", 0))
    cr_level = "LOW (< 0.3)" if cr < 0.3 else ("MEDIUM (0.3 - 0.6)" if cr < 0.6 else "HIGH (>= 0.6)")

    _reqs += 1
    return {
        "transaction_id": req.transaction_id,
        "trs_score": round(trs_score, 2),
        "band": band,
        "formula": {
            "expression": "TRS = clip( (w_xgb x XGBoost_prob + w_ae x AE_score + w_rules x Rule_score) x 100,  0, 100 ); critical rule => TRS = max(TRS, 80)",
            "values": {
                "w_xgb": _w_xgb, "XGBoost_prob": round(xgb_prob_v, 6),
                "w_ae":  _w_ae,  "AE_score":     round(ae_score_v, 6),
                "w_rules": _w_rules, "Rule_score": round(rule_score_v, 6),
            },
            "steps": [
                f"Step 1  XGBoost contribution  : {_w_xgb} x {xgb_prob_v:.6f} = {xgb_w:.6f}",
                f"Step 2  AE contribution        : {_w_ae}  x {ae_score_v:.6f} = {ae_w:.6f}",
                f"Step 3  Rules contribution     : {_w_rules} x {rule_score_v:.6f} = {rules_w:.6f}",
                f"Step 4  Sum                    : {xgb_w:.6f} + {ae_w:.6f} + {rules_w:.6f} = {raw_sum:.6f}",
                f"Step 5  Scale to 0-100         : {raw_sum:.6f} x 100 = {raw_sum*100:.4f}",
                f"Step 6  Critical override      : {'YES — forced to >= ' + str(_critical_override_score) if critical else 'not triggered'}",
                f"Step 7  clip([0,100])  =>  Final TRS Score = {round(trs_score,2)}",
            ],
        },
        "components": {
            "xgboost": {
                "description": "XGBoost gradient-boosted classifier trained on labelled AML transactions",
                "model_params": "227 estimators, max_depth=7, lr=0.0514, 5-fold TimeSeriesSplit, PR-AUC objective",
                "detection_threshold": 0.0064,
                "raw_probability": round(xgb_prob_v, 6),
                "ensemble_weight": _w_xgb,
                "score_contribution_points": round(xgb_w * 100, 2),
                "interpretation": (
                    f"XGBoost assigned this transaction a {xgb_prob_v*100:.4f}% "
                    f"probability of being suspicious. "
                    f"With ensemble weight {_w_xgb}, it contributes "
                    f"{round(xgb_w*100,2)} points to the TRS score."
                ),
            },
            "autoencoder": {
                "description": "PyTorch autoencoder (41->64->32->16->8->mirror) trained on NORMAL transactions only",
                "model_params": "BatchNorm+ReLU+Dropout(0.15), CosineAnnealingLR, early-stop patience=10",
                "reconstruction_error_raw": round(ae_err_raw, 4),
                "anomaly_threshold_99th_pct": _ae_thr,
                "anomaly_score_0_to_1": round(ae_score_v, 6),
                "anomaly_score_formula": f"clip({round(ae_err_raw,4)} / {_ae_thr} , 0, 1) = {round(ae_score_v,6)}",
                "ensemble_weight": _w_ae,
                "score_contribution_points": round(ae_w * 100, 2),
                "interpretation": (
                    f"The autoencoder reconstructed this transaction with MSE error "
                    f"{round(ae_err_raw,4)}. The anomaly threshold is {_ae_thr} "
                    f"(99th percentile of reconstruction errors on normal transactions). "
                    f"Normalised anomaly score: {round(ae_score_v,4)}. "
                    f"With weight {_w_ae}, it contributes {round(ae_w*100,2)} points to TRS."
                ),
            },
            "rules": {
                "description": "Bangladesh Bank 29-indicator AML rule engine (BB01-BB29 + sanctions)",
                "rule_score_0_to_1": round(rule_score_v, 6),
                "rules_triggered": rules_triggered,
                "critical_override": critical,
                "ensemble_weight": _w_rules,
                "score_contribution_points": round(rules_w * 100, 2),
                "interpretation": (
                    (f"Rule(s) triggered: {', '.join(rules_triggered)}. " if rules_triggered else "")
                    + (
                        f"A critical rule fired, so TRS is forced to >= {_critical_override_score} "
                        "regardless of the weighted sum. "
                        if critical else ""
                    )
                    + f"With weight {_w_rules}, the rule engine contributes {round(rules_w*100,2)} points to TRS."
                ),
            },
        },
        "band_assignment": {
            "score": round(trs_score, 2),
            "band": band,
            "thresholds": {"LOW": "0-30", "MEDIUM": "31-55", "HIGH": "56-75", "CRITICAL": "76-100"},
        },
        "transaction_analysis": {
            "amount_bdt": amt,
            "below_ctr_threshold_10L": amt < 1_000_000,
            "in_structuring_band_9L_to_10L": 900_000 <= amt < 1_000_000,
            "above_ctr_threshold": amt >= 1_000_000,
            "counterparty_country_risk_level": cr_level,
        },
        "active_risk_flags": active_flags,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
        "engine": "onnxruntime",
    }

# ── Natural language explanation helper ──────────────────────────
def _nl_explain(ela: dict) -> str:
    trs   = ela["trs_score"]; band = ela["band"]; tid = ela["transaction_id"]
    xgb   = ela["components"]["xgboost"]; ae = ela["components"]["autoencoder"]
    rules = ela["components"]["rules"]
    flags = ela["active_risk_flags"]; txn = ela["transaction_analysis"]
    risk_desc = {
        "LOW":      "within normal patterns and does not indicate suspicious activity",
        "MEDIUM":   "moderately suspicious and warrants a compliance review",
        "HIGH":     "highly suspicious and requires immediate investigation",
        "CRITICAL": "critically suspicious and demands IMMEDIATE compliance action",
    }
    action = {
        "LOW":      "No action required. Transaction may proceed through normal processing.",
        "MEDIUM":   "Place in officer review queue. Verify purpose and documentation within 24 hours.",
        "HIGH":     "Escalate to investigation team immediately. Review full customer history and consider filing a Suspicious Activity Report (SAR) with Bangladesh Financial Intelligence Unit (BFIU).",
        "CRITICAL": "IMMEDIATE ACTION REQUIRED: Freeze the transaction. SAR filing with BFIU is mandatory. Escalate to Chief Compliance Officer and document all actions taken.",
    }
    flag_lines = "\n".join(
        f"  * {f['flag'].replace('_',' ').upper()}: {f['meaning']}" for f in flags
    ) if flags else "  (No individual risk flags triggered)"
    amt = txn.get("amount_bdt", 0)
    if txn.get("in_structuring_band_9L_to_10L"):
        amt_note = f"BDT {amt:,.0f} -- STRUCTURING BAND (9L-10L). Amount kept just below the BDT 10 Lakh CTR reporting threshold -- a classic structuring indicator."
    elif txn.get("above_ctr_threshold"):
        amt_note = f"BDT {amt:,.0f} -- ABOVE CTR threshold. This transaction triggers a mandatory Cash Transaction Report."
    else:
        amt_note = f"BDT {amt:,.0f} -- below the CTR reporting threshold."
    steps = "\n  ".join(ela["formula"]["steps"])
    return (
        f"TRANSACTION RISK ASSESSMENT -- {tid}\n"
        f"{'='*52}\n\n"
        f"VERDICT : {band} RISK  |  TRS Score : {trs:.2f} / 100\n\n"
        f"This transaction is assessed as {risk_desc[band]}.\n\n"
        f"HOW THE SCORE WAS CALCULATED\n"
        f"  {ela['formula']['expression']}\n\n"
        f"  {steps}\n\n"
        f"MACHINE LEARNING -- XGBoost (+{xgb['score_contribution_points']:.2f} pts, weight={xgb['ensemble_weight']})\n"
        f"  Model : 227 estimators, max_depth=7, lr=0.0514\n"
        f"  Training : 80-trial Bayesian Optuna, 5-fold TimeSeriesSplit, PR-AUC objective\n"
        f"  Calibrated detection threshold : {xgb['detection_threshold']}\n\n"
        f"  Raw suspicious probability : {xgb['raw_probability']*100:.4f}%\n"
        f"  {xgb['interpretation']}\n\n"
        f"ANOMALY DETECTION -- Autoencoder (+{ae['score_contribution_points']:.2f} pts, weight={ae['ensemble_weight']})\n"
        f"  Architecture : 41->64->32->16->8 (bottleneck)->16->32->64->41\n"
        f"  Trained on NORMAL transactions only -- high reconstruction error = suspicious\n"
        f"  Anomaly threshold : {ae['anomaly_threshold_99th_pct']} (99th percentile of normal val errors)\n\n"
        f"  Reconstruction error : {ae['reconstruction_error_raw']}\n"
        f"  Normalised anomaly score : {ae['anomaly_score_0_to_1']:.4f}\n"
        f"  {ae['interpretation']}\n\n"
        f"RULE ENGINE -- Bangladesh Bank BB01-BB29 (+{rules['score_contribution_points']:.2f} pts, weight={rules['ensemble_weight']})\n"
        f"  {rules['interpretation']}\n\n"
        f"TRANSACTION AMOUNT\n"
        f"  {amt_note}\n"
        f"  Counterparty country risk : {txn.get('counterparty_country_risk_level','N/A')}\n\n"
        f"ACTIVE RISK FLAGS ({len(flags)} triggered)\n"
        f"{flag_lines}\n\n"
        f"RISK BAND THRESHOLDS\n"
        f"  0-30   LOW       No action required\n"
        f"  31-55  MEDIUM    Officer review within 24h\n"
        f"  56-75  HIGH      Investigate + consider SAR\n"
        f"  76-100 CRITICAL  Freeze + mandatory SAR filing\n\n"
        f"RECOMMENDED ACTION\n"
        f"  {action[band]}"
    )

@app.post("/explain")
def explain_score(req: TxnReq):
    """Score a transaction and return a natural language explanation + full elaborate context."""
    ela = score_elaborate(req)
    ela["explanation"] = _nl_explain(ela)
    return ela

@app.post("/ask")
def ask_question(body: dict):
    """Answer a plain-English question about the last scored transaction."""
    q   = body.get("question", "").lower()
    ela = body.get("context")
    if ela is None:
        return {"answer": "Please score a transaction first, then I can answer questions about it."}
    xgb = ela["components"]["xgboost"]; ae = ela["components"]["autoencoder"]
    rules = ela["components"]["rules"]
    flags = ela["active_risk_flags"]; band = ela["band"]; trs = ela["trs_score"]
    txn = ela["transaction_analysis"]

    if any(w in q for w in ["formula","calculat","step","math","how is"]):
        steps = "\n".join(ela["formula"]["steps"])
        return {"answer": f"Formula:\n  {ela['formula']['expression']}\n\n{steps}"}

    if any(w in q for w in ["xgboost","machine","tree","gbm","gradient","ml model"]):
        return {"answer": (
            f"XGBoost Analysis:\n\n"
            f"  Model     : 227 estimators, max_depth=7, lr=0.0514\n"
            f"  Training  : 80-trial Bayesian Optuna, 5-fold TimeSeriesSplit\n"
            f"  Objective : PR-AUC (correct for imbalanced AML data)\n"
            f"  Threshold : {xgb['detection_threshold']} (lowest threshold giving recall >= 95%)\n\n"
            f"  For this transaction:\n"
            f"    Suspicious probability : {xgb['raw_probability']*100:.4f}%\n"
            f"    Ensemble weight        : {xgb['ensemble_weight']}\n"
            f"    Score contribution     : +{xgb['score_contribution_points']:.2f} points\n\n"
            f"  {xgb['interpretation']}"
        )}

    if any(w in q for w in ["autoencoder","ae","anomaly","neural","reconstruct"]):
        return {"answer": (
            f"Autoencoder Anomaly Detector:\n\n"
            f"  Architecture : 41->64->32->16->8 (bottleneck)->16->32->64->41\n"
            f"  Training     : Normal transactions ONLY (learns what normal looks like)\n"
            f"  Threshold    : {ae['anomaly_threshold_99th_pct']} (99th percentile of normal reconstruction errors)\n\n"
            f"  For this transaction:\n"
            f"    Reconstruction error : {ae['reconstruction_error_raw']}\n"
            f"    Anomaly score (0-1)  : {ae['anomaly_score_0_to_1']:.4f}\n"
            f"    Ensemble weight      : {ae['ensemble_weight']}\n"
            f"    Score contribution   : +{ae['score_contribution_points']:.2f} points\n\n"
            f"  {ae['interpretation']}"
        )}

    if any(w in q for w in ["rule","bb0","bb1","bb2","bb29","bangladesh","regulat"]):
        if rules["rules_triggered"]:
            return {"answer": (
                f"Rule Engine Analysis (Bangladesh Bank BB01-BB29):\n\n"
                f"  Rule(s) triggered  : {', '.join(rules['rules_triggered'])}\n"
                f"  Rule score (0-1)   : {rules['rule_score_0_to_1']:.4f}\n"
                f"  Ensemble weight    : {rules['ensemble_weight']}\n"
                f"  Score contribution : +{rules['score_contribution_points']:.2f} points\n"
                f"  Critical override  : {'YES - TRS forced >= 80' if rules['critical_override'] else 'No'}"
            )}
        return {"answer": (
            f"Rule Engine Analysis (Bangladesh Bank BB01-BB29):\n\n"
            f"  No rule was triggered for this transaction.\n"
            f"  Score contribution : +{rules['score_contribution_points']:.2f} points (weight {rules['ensemble_weight']})"
        )}

    if any(w in q for w in ["flag","risk signal","sancti","pep","vpn","geo","device","travel","active"]):
        if flags:
            flag_list = "\n".join(f"  * {f['flag'].replace('_',' ').upper()}: {f['meaning']}" for f in flags)
            return {"answer": f"{len(flags)} risk flag(s) triggered:\n\n{flag_list}\n\nThese flags correspond to Bangladesh Bank AML monitoring indicators (BB01-BB29)."}
        return {"answer": "No individual risk flags triggered. The score is driven purely by pattern recognition across all 41 model features."}

    if any(w in q for w in ["action","should","bank","sar","freeze","report","do","what to"]):
        actions = {
            "LOW":      "No action required. Transaction may proceed normally.",
            "MEDIUM":   "Place in officer review queue. Verify documentation within 24 hours.",
            "HIGH":     "Escalate to investigation team. Review full customer history. Consider SAR with BFIU.",
            "CRITICAL": "FREEZE transaction immediately. SAR with BFIU is MANDATORY. Escalate to CCO.",
        }
        return {"answer": (
            f"Recommended action for {band} band (TRS score {trs:.1f}):\n\n"
            f"  {actions[band]}\n\n"
            f"Bangladesh Bank Guidelines:\n"
            f"  56-75 HIGH     : Investigate, enhanced due diligence\n"
            f"  76-100 CRITICAL: Immediate escalation, mandatory SAR filing"
        )}

    if any(w in q for w in ["band","level","critical","medium","threshold","range","mean"]):
        return {"answer": (
            f"Risk bands are assigned by TRS score thresholds:\n\n"
            f"  0-30   LOW       Normal transaction, no action required\n"
            f"  31-55  MEDIUM    Moderately suspicious, officer review\n"
            f"  56-75  HIGH      Highly suspicious, investigate now\n"
            f"  76-100 CRITICAL  Immediate action required, mandatory SAR\n\n"
            f"  This transaction scored {trs:.2f} -> {band} band."
        )}

    if any(w in q for w in ["amount","bdt","money","ctr","structur","lakh"]):
        amt = txn.get("amount_bdt", 0)
        return {"answer": (
            f"Amount analysis for BDT {amt:,.0f}:\n\n"
            f"  Below CTR threshold (10L BDT) : {txn.get('below_ctr_threshold_10L')}\n"
            f"  In structuring band (9L-10L)  : {txn.get('in_structuring_band_9L_to_10L')}\n"
            f"  Above CTR threshold            : {txn.get('above_ctr_threshold')}\n"
            f"  Counterparty country risk      : {txn.get('counterparty_country_risk_level')}\n\n"
            f"  The Bangladesh Bank CTR threshold is BDT 10 Lakh (1,000,000 BDT).\n"
            f"  Transactions in the 9L-10L band are flagged as potential structuring."
        )}

    return {"answer": _nl_explain(ela)}

# ── Live demo HTML ────────────────────────────────────────────────
HTML="""<!DOCTYPE html><html lang="en"><head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>TRS Live — Triton v2 Protocol</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:'Segoe UI',sans-serif;background:#0f172a;color:#e2e8f0;min-height:100vh}
.hdr{background:linear-gradient(135deg,#1e3a5f,#0f2744);padding:20px 32px;border-bottom:2px solid #2563eb}
.hdr h1{font-size:1.7rem;color:#60a5fa}.hdr p{color:#94a3b8;font-size:.85rem;margin-top:3px}
.badge{display:inline-block;background:#7c3aed;color:#fff;font-size:.7rem;padding:2px 8px;border-radius:999px;margin-left:6px}
.badge2{background:#0891b2}
.wrap{max-width:1100px;margin:0 auto;padding:20px 16px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:20px}
@media(max-width:720px){.grid{grid-template-columns:1fr}}
.card{background:#1e293b;border-radius:12px;padding:18px;border:1px solid #334155}
.card h2{color:#60a5fa;font-size:.85rem;text-transform:uppercase;letter-spacing:.06em;margin-bottom:14px}
.presets{display:flex;flex-wrap:wrap;gap:7px;margin-bottom:14px}
.pb{padding:5px 13px;border-radius:6px;border:1px solid #475569;background:#334155;color:#e2e8f0;cursor:pointer;font-size:.78rem}
.pb:hover{background:#1d4ed8;border-color:#60a5fa}
.fg{display:grid;grid-template-columns:1fr 1fr;gap:9px}
.fg label{font-size:.72rem;color:#94a3b8;display:block;margin-bottom:3px}
.fg input,.fg select{width:100%;background:#0f172a;border:1px solid #334155;border-radius:5px;padding:6px 9px;color:#e2e8f0;font-size:.82rem}
.tg{display:grid;grid-template-columns:repeat(4,1fr);gap:6px;margin-top:11px}
.ti{display:flex;align-items:center;gap:5px;font-size:.75rem;color:#94a3b8}
.ti input{accent-color:#2563eb;cursor:pointer}
.btn{width:100%;margin-top:14px;padding:11px;border-radius:8px;background:#2563eb;color:#fff;font-size:.95rem;font-weight:600;border:none;cursor:pointer}
.btn:hover{background:#1d4ed8}.btn:disabled{background:#475569;cursor:not-allowed}
.snum{font-size:3.6rem;font-weight:800;text-align:center;line-height:1}
.sband{font-size:1.3rem;text-align:center;font-weight:700;margin-top:4px}
.LOW{color:#22c55e}.MEDIUM{color:#eab308}.HIGH{color:#f97316}.CRITICAL{color:#ef4444}
.bar-w{background:#0f172a;border-radius:999px;height:14px;margin:14px 0;overflow:hidden}
.bar{height:100%;border-radius:999px;transition:width .5s ease}
.lr{display:flex;justify-content:space-between;padding:6px 0;border-bottom:1px solid #334155;font-size:.83rem}
.lr:last-child{border-bottom:none}.ll{color:#94a3b8}.lv{font-weight:600;font-family:monospace}
.ela{text-align:center;color:#64748b;font-size:.75rem;margin-top:10px}
.hr{display:flex;justify-content:space-between;font-size:.8rem;padding:4px 0;border-bottom:1px solid #334155}
.hr:last-child{border-bottom:none}.gr{color:#22c55e}.pu{color:#a78bfa}
.links{text-align:center;margin-top:14px}
.links a{color:#60a5fa;text-decoration:none;margin:0 10px;font-size:.82rem}
.endpoint{background:#0f172a;border:1px solid #334155;border-radius:6px;padding:8px 12px;margin-top:8px;font-family:monospace;font-size:.75rem;color:#94a3b8}
.ep-m{color:#22c55e;margin-right:6px}.ep-p{color:#f59e0b;margin-right:6px}
.ela-panel{display:none;background:#1e293b;border:1px solid #334155;border-radius:12px;padding:22px 24px;margin-top:18px}
.ela-panel.open{display:block}
.ela-btn{width:100%;margin-top:12px;padding:8px 0;border-radius:6px;background:transparent;border:1px solid #475569;color:#60a5fa;font-size:.82rem;cursor:pointer;transition:background .2s}
.ela-btn:hover{background:#1e3a5f;border-color:#60a5fa}
.flag-tag{font-size:.72rem;padding:3px 10px;border-radius:999px}
.flag-on{background:#7f1d1d;color:#fca5a5;border:1px solid #ef4444}
.bpill{padding:5px 13px;border-radius:999px;font-size:.78rem;font-weight:600;border:1px solid}
.chat-panel{background:#1e293b;border:1px solid #334155;border-radius:12px;margin-top:18px;overflow:hidden}
.chat-hdr{display:flex;justify-content:space-between;align-items:center;padding:13px 18px;border-bottom:1px solid #334155;background:#162032}
.chat-msgs{padding:14px 18px;max-height:360px;min-height:70px;overflow-y:auto;display:flex;flex-direction:column;gap:10px}
.bot-msg{background:#0f172a;border:1px solid #334155;border-radius:10px 10px 10px 3px;padding:11px 14px;font-size:.82rem;color:#cbd5e1;line-height:1.7;white-space:pre-wrap}
.user-msg{background:#1e40af;border-radius:10px 10px 3px 10px;padding:9px 14px;font-size:.82rem;color:#fff;align-self:flex-end;max-width:75%}
.chat-quick{display:none;flex-wrap:wrap;gap:6px;padding:9px 18px;border-top:1px solid #334155;background:#162032}
.qbtn{padding:5px 13px;border-radius:999px;border:1px solid #334155;background:transparent;color:#94a3b8;font-size:.74rem;cursor:pointer}
.qbtn:hover{border-color:#60a5fa;color:#60a5fa}
.chat-row{display:flex;gap:8px;padding:11px 18px;border-top:1px solid #334155}
.chat-inp{flex:1;background:#0f172a;border:1px solid #334155;border-radius:6px;padding:8px 12px;color:#e2e8f0;font-size:.82rem;outline:none}
.chat-inp:focus{border-color:#60a5fa}
.chat-send{padding:8px 20px;background:#2563eb;color:#fff;border:none;border-radius:6px;cursor:pointer;font-size:.82rem;font-weight:600}
.chat-send:hover{background:#1d4ed8}
</style></head><body>
<div class="hdr">
  <h1>TRS <span class="badge">Triton v2 Protocol</span><span class="badge badge2">ONNX Runtime</span></h1>
  <p>AML Transaction Risk Scoring &mdash; KServe v2 HTTP API &bull; XGBoost + Autoencoder + Rules Ensemble</p>
</div>
<div class="wrap"><div class="grid">
<div class="card">
  <h2>Score a Transaction</h2>
  <div class="presets">
    <button class="pb" onclick="load('normal')">Normal Salary</button>
    <button class="pb" onclick="load('structuring')">Structuring</button>
    <button class="pb" onclick="load('sanctioned')">Sanctioned Wire</button>
    <button class="pb" onclick="load('pep')">PEP High-Risk</button>
  </div>
  <div class="fg">
    <div style="grid-column:span 2">
      <label>Transaction Amount (BDT)</label>
      <input type="number" id="amt" value="50000" min="1">
    </div>
    <div><label>Transaction Type</label>
      <select id="tt">
        <option value="wire">wire (cross-border)</option>
        <option value="deposit">deposit (electronic)</option>
        <option value="ach">ach (clearing)</option>
        <option value="transfer">transfer (internal)</option>
        <option value="withdrawal">withdrawal [CASH]</option>
        <option value="cash_in">cash_in [CASH]</option>
        <option value="cash_out">cash_out [CASH]</option>
        <option value="atm">atm [CASH]</option>
      </select></div>
    <div><label>Country Risk (0-1)</label><input type="number" id="cr" value="0.1" min="0" max="1" step="0.05"></div>
    <div><label>CRS Score (0-1)</label><input type="number" id="crs" value="0.0" min="0" max="1" step="0.05"></div>
    <div><label>IP Risk (0-1)</label><input type="number" id="ip" value="0.0" min="0" max="1" step="0.05"></div>
    <div><label>Txn Count 24h</label><input type="number" id="t24" value="1" min="0"></div>
    <div><label>Txn Count 7d</label><input type="number" id="t7" value="5" min="0"></div>
  </div>
  <div class="tg">
    <label class="ti"><input type="checkbox" id="sanc"> Sanctioned</label>
    <label class="ti"><input type="checkbox" id="intl"> International</label>
    <label class="ti"><input type="checkbox" id="pep"> PEP</label>
    <label class="ti"><input type="checkbox" id="ncp"> New CP</label>
    <label class="ti"><input type="checkbox" id="geo"> Geo Mismatch</label>
    <label class="ti"><input type="checkbox" id="vpn"> VPN</label>
    <label class="ti"><input type="checkbox" id="cyc"> Cycle</label>
    <label class="ti"><input type="checkbox" id="dev"> New Device</label>
    <label class="ti"><input type="checkbox" id="rap"> Rapid Move</label>
    <label class="ti"><input type="checkbox" id="imp"> Imp Travel</label>
    <label class="ti"><input type="checkbox" id="chsw"> Ch. Switch</label>
    <label class="ti"><input type="checkbox" id="ccp"> Cash CP</label>
  </div>
  <button class="btn" id="btn" onclick="doScore()">Score via Triton v2 API</button>
  <div class="endpoint">
    <span class="ep-p">POST</span>/v2/models/trs_scoring/infer<br>
    <span class="ep-m">GET</span>/v2/health/ready
  </div>
</div>
<div>
  <div class="card" style="margin-bottom:16px">
    <h2>Risk Result</h2>
    <div id="res"><p style="color:#64748b;text-align:center;padding:28px 0">Select a preset and click Score</p></div>
  </div>
  <div class="card" style="margin-bottom:16px">
    <h2>Server Health</h2>
    <div id="hlth"><p style="color:#64748b;font-size:.82rem">Loading...</p></div>
  </div>
  <div class="links">
    <a href="/docs" target="_blank">Swagger UI</a>
    <a href="/v2/health/ready" target="_blank">Triton Health</a>
    <a href="/v2/models/trs_scoring" target="_blank">Model Metadata</a>
  </div>
</div>
</div>
<div class="ela-panel" id="elapanel"><div id="ela-content"></div></div>
<div class="chat-panel">
  <div class="chat-hdr">
    <div style="display:flex;align-items:center;gap:10px">
      <span style="font-size:1.4rem">&#129302;</span>
      <div>
        <div style="color:#60a5fa;font-weight:700;font-size:.9rem">Score Analyst</div>
        <div style="color:#64748b;font-size:.72rem">Ask me anything about the risk score</div>
      </div>
    </div>
    <span id="chat-status" style="font-size:.73rem;color:#64748b;background:#0f172a;padding:3px 11px;border-radius:999px;border:1px solid #334155">awaiting score</span>
  </div>
  <div class="chat-msgs" id="chatmsgs">
    <div class="bot-msg">&#128075; Hi! I am the TRS Score Analyst. Score any transaction using the form above and I will automatically explain the result in plain English — what each model found, why the score is what it is, and what the bank should do next. You can also type follow-up questions or click the quick buttons below.</div>
  </div>
  <div class="chat-quick" id="chat-quick">
    <button class="qbtn" onclick="ask('Why is this score at this level?')">Why this score?</button>
    <button class="qbtn" onclick="ask('Show me the formula calculation step by step')">Formula steps</button>
    <button class="qbtn" onclick="ask('What did the XGBoost model detect?')">XGBoost</button>
    <button class="qbtn" onclick="ask('What does the autoencoder anomaly score mean?')">Autoencoder</button>
    <button class="qbtn" onclick="ask('What risk flags are active for this transaction?')">Risk Flags</button>
    <button class="qbtn" onclick="ask('What action should the bank take?')">Bank Action</button>
    <button class="qbtn" onclick="ask('Explain the band thresholds')">Risk Bands</button>
    <button class="qbtn" onclick="ask('Explain everything about this transaction')">Full Explanation</button>
  </div>
  <div class="chat-row">
    <input type="text" class="chat-inp" id="chat-inp" placeholder="Ask: why is this CRITICAL? / what is XGBoost? / what should the bank do?" onkeypress="if(event.key==='Enter')ask()">
    <button class="chat-send" onclick="ask()">Send</button>
  </div>
</div>
</div>
<script>
const P={
  normal:{amt:50000,tt:"deposit",cr:0.05,crs:0.1,ip:0,t24:1,t7:5,sanc:0,intl:0,pep:0,ncp:0,geo:0,vpn:0,cyc:0,dev:0,rap:0,imp:0,chsw:0,ccp:0},
  structuring:{amt:960000,tt:"cash_out",cr:0.3,crs:0.4,ip:0.2,t24:6,t7:18,sanc:0,intl:0,pep:0,ncp:1,geo:0,vpn:1,cyc:0,dev:1,rap:1,imp:0,chsw:1,ccp:1},
  sanctioned:{amt:5000000,tt:"wire",cr:0.95,crs:0.9,ip:0.8,t24:2,t7:4,sanc:1,intl:1,pep:1,ncp:1,geo:1,vpn:1,cyc:0,dev:1,rap:0,imp:1,chsw:1,ccp:0},
  pep:{amt:3200000,tt:"transfer",cr:0.75,crs:0.85,ip:0.5,t24:3,t7:10,sanc:0,intl:1,pep:1,ncp:1,geo:1,vpn:0,cyc:1,dev:0,rap:1,imp:0,chsw:0,ccp:0}
};
function load(n){const p=P[n];
  document.getElementById('amt').value=p.amt;
  document.getElementById('tt').value=p.tt;
  document.getElementById('cr').value=p.cr;
  document.getElementById('crs').value=p.crs;
  document.getElementById('ip').value=p.ip;
  document.getElementById('t24').value=p.t24;
  document.getElementById('t7').value=p.t7;
  ['sanc','intl','pep','ncp','geo','vpn','cyc','dev','rap','imp','chsw','ccp'].forEach(id=>{
    document.getElementById(id).checked=!!p[id];
  });
}
function gi(id){return document.getElementById(id).checked?1:0}
async function doScore(){
  const btn=document.getElementById('btn');
  btn.disabled=true;btn.textContent='Scoring via Triton v2...';
  const body={transaction_id:'TXN-'+Date.now(),customer_id:'DEMO',
    txn_amount:parseFloat(document.getElementById('amt').value),
    txn_type:document.getElementById('tt').value,
    counterparty_country_risk:parseFloat(document.getElementById('cr').value),
    crs_score:parseFloat(document.getElementById('crs').value),
    ip_risk:parseFloat(document.getElementById('ip').value),
    txn_count_24h:parseFloat(document.getElementById('t24').value),
    txn_count_7d:parseFloat(document.getElementById('t7').value),
    is_sanctioned:gi('sanc'),is_international:gi('intl'),is_pep:gi('pep'),
    is_new_counterparty:gi('ncp'),geo_mismatch:gi('geo'),vpn_flag:gi('vpn'),
    cycle_flag:gi('cyc'),new_device:gi('dev'),rapid_movement_flag:gi('rap'),
    impossible_travel:gi('imp'),channel_switch:gi('chsw'),is_cash_counterparty:gi('ccp')};
  _lastReq=body;
  try{
    const r=await fetch('/score',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
    if(!r.ok)throw new Error(await r.text());
    render(await r.json());
  }catch(e){document.getElementById('res').innerHTML='<div style="color:#ef4444;padding:10px">'+e.message+'</div>';}
  btn.disabled=false;btn.textContent='Score via Triton v2 API';
}
function render(d){
  const c={LOW:'#22c55e',MEDIUM:'#eab308',HIGH:'#f97316',CRITICAL:'#ef4444'}[d.band]||'#60a5fa';
  document.getElementById('res').innerHTML=`
    <div class="snum ${d.band}">${d.trs_score.toFixed(1)}</div>
    <div class="sband ${d.band}">${d.band}</div>
    <div class="bar-w"><div class="bar" style="width:${d.trs_score}%;background:${c}"></div></div>
    <div class="lr"><span class="ll">XGBoost (w=${d.weights.xgb})</span><span class="lv" style="color:#60a5fa">${d.layer_scores.xgboost.toFixed(1)}</span></div>
    <div class="lr"><span class="ll">Autoencoder (w=${d.weights.ae})</span><span class="lv" style="color:#a78bfa">${d.layer_scores.autoencoder.toFixed(1)}</span></div>
    <div class="lr"><span class="ll">Rules (w=${d.weights.rules})${d.critical_override?' <span style="color:#ef4444">[CRITICAL]</span>':''}</span><span class="lv" style="color:#f59e0b">${d.layer_scores.rules.toFixed(1)}</span></div>
    <div class="lr"><span class="ll">Protocol</span><span class="lv pu">Triton v2 / KServe</span></div>
    <div class="lr"><span class="ll">Engine</span><span class="lv gr">ONNX Runtime ${d.engine||''}</span></div>
    <div class="ela">Inference: ${d.elapsed_ms.toFixed(1)} ms</div>
    <button class="ela-btn" onclick="elaborate()">&#9654; Explain this Score in Detail</button>`;
  autoExplain();
}
async function loadHealth(){
  try{const r=await fetch('/health');const d=await r.json();
    document.getElementById('hlth').innerHTML=`
      <div class="hr"><span>Status</span><span class="gr">${d.status.toUpperCase()}</span></div>
      <div class="hr"><span>Protocol</span><span class="pu">Triton KServe v2</span></div>
      <div class="hr"><span>Engine</span><span>${d.engine} v${d.version}</span></div>
      <div class="hr"><span>Requests served</span><span>${d.requests_served}</span></div>
      <div class="hr"><span>Weights xgb/ae/rules</span><span>${d.weights.xgb}/${d.weights.ae}/${d.weights.rules}</span></div>
      <div class="hr"><span>AE threshold</span><span>${d.ae_threshold.toFixed(3)}</span></div>`;
  }catch(e){document.getElementById('hlth').innerHTML='<p style="color:#ef4444">Cannot reach /health</p>';}
}
loadHealth();setInterval(loadHealth,4000);
load('normal');
let _lastReq=null;
async function elaborate(){
  if(!_lastReq)return;
  const p=document.getElementById('elapanel');
  p.classList.add('open');
  document.getElementById('ela-content').innerHTML='<p style="color:#64748b;text-align:center;padding:24px">Calculating elaboration...</p>';
  try{
    const r=await fetch('/score/elaborate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(_lastReq)});
    if(!r.ok)throw new Error(await r.text());
    renderElaborate(await r.json());
    p.scrollIntoView({behavior:'smooth',block:'start'});
  }catch(e){document.getElementById('ela-content').innerHTML='<p style="color:#ef4444;padding:10px">'+e.message+'</p>';}
}
function renderElaborate(d){
  const bc={LOW:'#22c55e',MEDIUM:'#eab308',HIGH:'#f97316',CRITICAL:'#ef4444'};
  const ranges={LOW:'0-30',MEDIUM:'31-55',HIGH:'56-75',CRITICAL:'76-100'};
  const steps=d.formula.steps.map((s,i)=>{
    const last=i===d.formula.steps.length-1;
    return `<li style="font-family:monospace;font-size:.79rem;padding:4px 0;border-bottom:1px solid #1e293b;color:${last?'#f59e0b':'#94a3b8'};font-weight:${last?700:400}">${s}</li>`;
  }).join('');
  const flags=d.active_risk_flags.length
    ?d.active_risk_flags.map(f=>`<span class="flag-tag flag-on" title="${f.meaning}">&#9873; ${f.flag.replace(/_/g,' ')}</span>`).join('')
    :'<span style="color:#64748b;font-size:.8rem">No risk flags active for this transaction</span>';
  const bands=['LOW','MEDIUM','HIGH','CRITICAL'].map(b=>{
    const active=b===d.band;
    return `<span class="bpill" style="background:${active?bc[b]+'22':'transparent'};color:${bc[b]};border-color:${bc[b]};opacity:${active?1:0.4};font-weight:${active?800:400}">${b}&nbsp;${ranges[b]}${active?' &#8592;&nbsp;'+d.trs_score.toFixed(1):''}</span>`;
  }).join('');
  document.getElementById('ela-content').innerHTML=`
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:16px">
      <div style="color:#60a5fa;font-size:.9rem;font-weight:700">Score Elaboration &mdash; ${d.transaction_id}</div>
      <button onclick="document.getElementById('elapanel').classList.remove('open')" style="background:none;border:none;color:#64748b;cursor:pointer;font-size:1.2rem;line-height:1">&#x2715;</button>
    </div>
    <div style="color:#94a3b8;font-size:.78rem;text-transform:uppercase;letter-spacing:.06em;margin-bottom:6px">Formula &amp; Step-by-Step Calculation</div>
    <div style="background:#0f172a;border-radius:7px;padding:10px 14px;font-family:monospace;font-size:.79rem;color:#f59e0b;margin-bottom:8px">${d.formula.expression}</div>
    <ul style="list-style:none;margin:0 0 16px;padding:0">${steps}</ul>
    <div style="color:#94a3b8;font-size:.78rem;text-transform:uppercase;letter-spacing:.06em;margin-bottom:8px">Model Components</div>
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:16px">
      <div style="background:#0f172a;border-radius:8px;padding:13px;border:1px solid #334155">
        <div style="font-size:.73rem;color:#60a5fa;text-transform:uppercase;letter-spacing:.05em;margin-bottom:9px">XGBoost Classifier</div>
        <div class="lr"><span class="ll">Raw probability</span><span class="lv" style="color:#60a5fa">${(d.components.xgboost.raw_probability*100).toFixed(4)}%</span></div>
        <div class="lr"><span class="ll">Ensemble weight</span><span class="lv">${d.components.xgboost.ensemble_weight}</span></div>
        <div class="lr"><span class="ll">Score contribution</span><span class="lv" style="color:#f59e0b">+${d.components.xgboost.score_contribution_points.toFixed(2)} pts</span></div>
        <div class="lr"><span class="ll">Detection threshold</span><span class="lv">${d.components.xgboost.detection_threshold}</span></div>
        <div style="font-size:.76rem;color:#94a3b8;line-height:1.6;margin-top:8px;border-top:1px solid #334155;padding-top:7px">${d.components.xgboost.interpretation}</div>
      </div>
      <div style="background:#0f172a;border-radius:8px;padding:13px;border:1px solid #334155">
        <div style="font-size:.73rem;color:#a78bfa;text-transform:uppercase;letter-spacing:.05em;margin-bottom:9px">Autoencoder Anomaly</div>
        <div class="lr"><span class="ll">Reconstruction error</span><span class="lv" style="color:#a78bfa">${d.components.autoencoder.reconstruction_error_raw}</span></div>
        <div class="lr"><span class="ll">Anomaly threshold (99th pct)</span><span class="lv">${d.components.autoencoder.anomaly_threshold_99th_pct}</span></div>
        <div class="lr"><span class="ll">Anomaly score (0-1)</span><span class="lv" style="color:#a78bfa">${d.components.autoencoder.anomaly_score_0_to_1.toFixed(4)}</span></div>
        <div class="lr"><span class="ll">Score contribution</span><span class="lv" style="color:#f59e0b">+${d.components.autoencoder.score_contribution_points.toFixed(2)} pts</span></div>
        <div style="font-size:.76rem;color:#94a3b8;line-height:1.6;margin-top:8px;border-top:1px solid #334155;padding-top:7px">${d.components.autoencoder.interpretation}</div>
      </div>
    </div>
    <div style="color:#94a3b8;font-size:.78rem;text-transform:uppercase;letter-spacing:.06em;margin-bottom:8px">Band Assignment</div>
    <div style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:16px">${bands}</div>
    <div style="color:#94a3b8;font-size:.78rem;text-transform:uppercase;letter-spacing:.06em;margin-bottom:8px">Active Risk Flags (${d.active_risk_flags.length})</div>
    <div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:16px">${flags}</div>
    <div style="color:#94a3b8;font-size:.78rem;text-transform:uppercase;letter-spacing:.06em;margin-bottom:8px">Transaction Analysis</div>
    <div class="lr"><span class="ll">Amount (BDT)</span><span class="lv">${d.transaction_analysis.amount_bdt.toLocaleString()}</span></div>
    <div class="lr"><span class="ll">Below CTR threshold (10L BDT)</span><span class="lv">${d.transaction_analysis.below_ctr_threshold_10L?'<span style="color:#22c55e">Yes</span>':'<span style="color:#ef4444">No &mdash; above 10L</span>'}</span></div>
    <div class="lr"><span class="ll">In structuring band (9L&ndash;10L)</span><span class="lv">${d.transaction_analysis.in_structuring_band_9L_to_10L?'<span style="color:#f97316">Yes &mdash; structuring risk</span>':'No'}</span></div>
    <div class="lr"><span class="ll">Counterparty risk level</span><span class="lv">${d.transaction_analysis.counterparty_country_risk_level}</span></div>
    <div style="color:#475569;font-size:.72rem;margin-top:12px;text-align:right">Elaborated in ${d.elapsed_ms} ms &bull; ONNX Runtime</div>`;
}
let _elaCtx=null;
function addMsg(text,type){
  const el=document.createElement('div');
  el.className=type==='user'?'user-msg':'bot-msg';
  el.textContent=text;
  const msgs=document.getElementById('chatmsgs');
  msgs.appendChild(el);
  msgs.scrollTop=msgs.scrollHeight;
  return el;
}
async function autoExplain(){
  if(!_lastReq)return;
  document.getElementById('chat-status').textContent='analyzing...';
  document.getElementById('chat-status').style.color='#f59e0b';
  const bubble=addMsg('Analyzing this transaction — please wait...','bot');
  try{
    const r=await fetch('/explain',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(_lastReq)});
    if(!r.ok)throw new Error(await r.text());
    const d=await r.json();
    _elaCtx=d;
    bubble.textContent=d.explanation;
    document.getElementById('chat-status').textContent='ready';
    document.getElementById('chat-status').style.color='#22c55e';
    document.getElementById('chat-quick').style.display='flex';
  }catch(e){
    bubble.textContent='Could not generate explanation: '+e.message;
    document.getElementById('chat-status').textContent='error';
    document.getElementById('chat-status').style.color='#ef4444';
  }
}
async function ask(preset){
  const inp=document.getElementById('chat-inp');
  const q=preset||inp.value.trim();
  if(!q)return;
  inp.value='';
  addMsg(q,'user');
  const bubble=addMsg('...','bot');
  if(!_elaCtx){bubble.textContent='Please score a transaction first, then I can answer your question.';return;}
  try{
    const r=await fetch('/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:q,context:_elaCtx})});
    if(!r.ok)throw new Error(await r.text());
    bubble.textContent=(await r.json()).answer;
  }catch(e){bubble.textContent='Error: '+e.message;}
  document.getElementById('chatmsgs').scrollTop=document.getElementById('chatmsgs').scrollHeight;
}
</script></body></html>"""

@app.get("/",response_class=HTMLResponse)
def demo(): return HTML

if __name__=="__main__":
    import uvicorn
    uvicorn.run(app,host="0.0.0.0",port=8001,log_level="warning")
