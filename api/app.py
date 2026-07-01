"""
FastAPI REST API for TRS scoring.
Endpoints:
  POST /score          — score a single transaction
  POST /score/batch    — score multiple transactions
  GET  /health         — liveness + model info
  POST /feedback       — submit officer case outcome
  GET  /drift/check    — run PSI drift check on recent data
"""
import sys
import yaml
import numpy as np
from pathlib import Path
from typing import Any
from datetime import datetime
from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.serving.score_transaction import TransactionScorer
from src.monitoring.drift import DriftMonitor
from src.monitoring.fairness import FairnessAuditor

app = FastAPI(
    title="TRS — Transaction Risk Scoring API",
    description="AML/financial crime risk scoring: XGBoost + Autoencoder + 9-rule engine ensemble",
    version="1.0.0",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# ---------------------------------------------------------------------------
# Globals — loaded once at startup
# ---------------------------------------------------------------------------
_scorer: TransactionScorer | None = None
_drift_monitor: DriftMonitor | None = None
_fairness_auditor: FairnessAuditor | None = None
_cfg: dict = {}


@app.on_event("startup")
async def startup_event():
    global _scorer, _drift_monitor, _fairness_auditor, _cfg
    cfg_path = "config.yaml"
    with open(cfg_path) as f:
        _cfg = yaml.safe_load(f)
    try:
        _scorer = TransactionScorer.from_saved_models(_cfg)
        logger.success("TransactionScorer loaded")
    except Exception as e:
        logger.error(f"Model load failed: {e}. /score endpoints will return 503.")
        _scorer = None
    _drift_monitor = DriftMonitor(_cfg)
    _fairness_auditor = FairnessAuditor(_cfg)


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------
class TransactionRequest(BaseModel):
    transaction_id: str = Field(..., example="TXN000000001")
    customer_id: str = Field(..., example="CUST12345")
    counterparty_id: str = Field(..., example="CP98765")
    txn_amount: float = Field(..., gt=0, example=9500.00)
    txn_type: str = Field(..., example="wire")
    counterparty_country: str = Field(..., example="RU")
    counterparty_country_risk: float = Field(0.0, ge=0, le=1)
    is_sanctioned: int = Field(0, ge=0, le=1)
    is_international: int = Field(0, ge=0, le=1)
    is_pep: int = Field(0, ge=0, le=1)
    crs_score: float = Field(0.0, ge=0, le=1)
    timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat())
    # geo/device — optional
    geo_mismatch: int = Field(0, ge=0, le=1)
    impossible_travel: int = Field(0, ge=0, le=1)
    new_device: int = Field(0, ge=0, le=1)
    ip_risk: float = Field(0.0, ge=0, le=1)
    vpn_flag: int = Field(0, ge=0, le=1)
    channel_switch: int = Field(0, ge=0, le=1)
    cycle_flag: int = Field(0, ge=0, le=1)
    is_new_counterparty: int = Field(0, ge=0, le=1)
    # Optional KYC demographic field — populates trs_scores.nationality so the
    # monthly fairness audit (/fairness/check) has a group_col to disaggregate by.
    nationality: str | None = Field(None, example="BD")


class BatchScoreRequest(BaseModel):
    transactions: list[TransactionRequest]


class FeedbackRequest(BaseModel):
    case_id: int
    officer_id: str
    outcome: str = Field(..., pattern="^(true_positive|false_positive|sar_filed)$")
    notes: str = ""


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": _scorer is not None,
        "timestamp": datetime.utcnow().isoformat(),
    }


@app.post("/score")
def score_transaction(req: TransactionRequest):
    if _scorer is None:
        raise HTTPException(503, "Models not loaded")
    txn = req.model_dump()
    try:
        result = _scorer.score_transaction(txn)
        return result.to_dict()
    except Exception as e:
        logger.error(f"Scoring error: {e}")
        raise HTTPException(500, f"Scoring failed: {e}")


@app.post("/score/batch")
def score_batch(req: BatchScoreRequest):
    if _scorer is None:
        raise HTTPException(503, "Models not loaded")
    results = []
    for txn_req in req.transactions:
        txn = txn_req.model_dump()
        result = _scorer.score_transaction(txn)
        results.append(result.to_dict())
    return {"results": results, "count": len(results)}


@app.post("/feedback")
def submit_feedback(req: FeedbackRequest, background_tasks: BackgroundTasks):
    """Officer submits case outcome. Triggers incremental retrain check in background."""
    try:
        import psycopg2
        conn = psycopg2.connect(_cfg["serving"]["postgres_url"])
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO officer_feedback (case_id, officer_id, outcome, notes) VALUES (%s,%s,%s,%s)",
                (req.case_id, req.officer_id, req.outcome, req.notes)
            )
            cur.execute("SELECT COUNT(*) FROM officer_feedback")
            total = cur.fetchone()[0]
        conn.commit()
        conn.close()
    except Exception as e:
        logger.warning(f"Could not write feedback to DB: {e}")
        total = 0

    trigger = _cfg["monitoring"]["retrain_decision_trigger"]
    if total > 0 and total % trigger == 0:
        background_tasks.add_task(_trigger_retrain)

    return {"status": "accepted", "total_feedback": total}


def _trigger_retrain():
    logger.info("Background retrain check triggered")
    try:
        from training.retrain import incremental_retrain
        promoted = incremental_retrain()
        logger.info(f"Retrain result: promoted={promoted}")
    except Exception as e:
        logger.error(f"Retrain failed: {e}")


@app.get("/drift/check")
def drift_check():
    """Run PSI drift check. Returns per-feature PSI and drift_triggered flag."""
    if _drift_monitor is None:
        raise HTTPException(503, "Drift monitor not initialised")
    try:
        import pandas as pd
        from src.data.splitter import TemporalSplitter
        _, val_df, _ = TemporalSplitter.load_splits(_cfg)
        if _drift_monitor.reference_df is None:
            from src.data.splitter import TemporalSplitter as TS2
            train_df, _, _ = TS2.load_splits(_cfg)
            _drift_monitor.set_reference(train_df)
        return _drift_monitor.check(val_df)
    except Exception as e:
        raise HTTPException(500, f"Drift check failed: {e}")


@app.get("/fairness/check")
def fairness_check():
    """
    FPR-disparity fairness audit, grouped by nationality.
    Uses the labelled validation split (ground-truth label required) with
    XGBoost's calibrated threshold standing in for the flagged/not-flagged
    decision. Requires the dataset to carry a 'nationality' column (from KYC
    data) — without it, this endpoint cannot run (this was previously always
    true; see BANK_DEPLOYMENT_AUDIT.txt BLUE-2).
    """
    if _fairness_auditor is None or _scorer is None:
        raise HTTPException(503, "Fairness auditor or scorer not initialised")
    try:
        from src.data.splitter import TemporalSplitter
        from src.features.engineer import FeatureEngineer, get_feature_matrix

        _, val_df, _ = TemporalSplitter.load_splits(_cfg)
        if "nationality" not in val_df.columns:
            raise HTTPException(
                400,
                "Validation set has no 'nationality' column — fairness audit "
                "requires a demographic field sourced from KYC data to be "
                "present in the dataset before this check can run.",
            )

        fe = FeatureEngineer()
        val_fe = fe.build_features(val_df)
        X_val = get_feature_matrix(val_fe)
        proba = _scorer.xgb.predict_proba(X_val)
        predicted_label = (proba >= _scorer.xgb.threshold).astype(int)

        audit_df = val_df[["label", "nationality"]].copy()
        audit_df["predicted_label"] = predicted_label

        report = _fairness_auditor.audit(audit_df, group_col="nationality")
        return {
            "fpr_by_group": report.fpr_by_group,
            "disparity_ratio": report.disparity_ratio,
            "max_group": report.max_group,
            "min_group": report.min_group,
            "status": report.status,
            "message": report.message,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"Fairness check failed: {e}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.app:app", host="0.0.0.0", port=8000, reload=False)
