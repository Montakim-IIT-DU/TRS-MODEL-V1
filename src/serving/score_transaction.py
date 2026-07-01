"""
Main scoring function — entry point for every transaction.
Orchestrates: feature engineering → XGBoost → Autoencoder → Rules → Ensemble
Target: end-to-end < 100ms per transaction.
"""
import time
import numpy as np
from typing import Any
from loguru import logger

from src.features.engineer import FeatureEngineer
from src.models.xgboost_model import XGBoostTRSModel
from src.models.autoencoder import AutoencoderAnomalyDetector
from src.rules.engine import RuleEngine
from src.ensemble.scorer import EnsembleScorer, TRSResult
from src.serving.redis_cache import CustomerHistoryCache


class TransactionScorer:
    """
    Loaded once at startup; score_transaction() called per-message.
    Thread-safe reads (models are inference-only after load).
    """

    def __init__(self, cfg: dict,
                 xgb_model: XGBoostTRSModel,
                 ae_model: AutoencoderAnomalyDetector,
                 ensemble: EnsembleScorer,
                 cache: CustomerHistoryCache,
                 scaler=None,
                 scaler_cols: list[str] | None = None):
        self.cfg = cfg
        self.xgb = xgb_model
        self.ae = ae_model
        self.ensemble = ensemble
        self.cache = cache
        self.fe = FeatureEngineer()
        self.rule_engine = RuleEngine(cfg)
        self.scaler = scaler
        self.scaler_cols: list[str] = scaler_cols or []

    def score_transaction(self, txn: dict[str, Any]) -> TRSResult:
        t0 = time.perf_counter()
        customer_id = str(txn.get("customer_id", ""))

        # 1. Fetch customer history from Redis (<5ms)
        history = self.cache.get(customer_id)

        # 2. Scale raw input fields (same transform applied during training Stage 2)
        if self.scaler is not None and self.scaler_cols:
            txn = dict(txn)   # avoid mutating caller's dict
            raw_vals = np.array([[float(txn.get(c, 0.0)) for c in self.scaler_cols]])
            scaled_vals = self.scaler.transform(raw_vals)[0]
            for col, val in zip(self.scaler_cols, scaled_vals):
                txn[col] = float(val)

        # 3. Build 41-feature vector from (scaled) raw fields
        feature_vec = self.fe.build_single(txn, history)
        X = feature_vec.reshape(1, -1)

        # 3. XGBoost score
        xgb_score = float(self.xgb.predict_proba(X)[0])

        # 4. SHAP top-5 explanation
        shap_exp = self.xgb.explain(X, top_k=5)[0]

        # 5. Autoencoder anomaly score
        ae_score = float(self.ae.score(X)[0])

        # 6. Rule engine
        rule_results, rule_score, critical_override = self.rule_engine.evaluate(txn, history)
        rules_triggered = [r.rule_id for r in rule_results if r.triggered]

        # 7. Ensemble
        result = self.ensemble.compute_trs(
            xgb_score=xgb_score,
            ae_score=ae_score,
            rule_score=rule_score,
            critical_override=critical_override,
            rules_triggered=rules_triggered,
            shap_explanation=shap_exp,
            elapsed_ms=0.0,
        )

        elapsed = (time.perf_counter() - t0) * 1000
        result.elapsed_ms = round(elapsed, 2)

        if elapsed > self.cfg["serving"]["score_timeout_ms"]:
            logger.warning(f"Scoring took {elapsed:.1f}ms > {self.cfg['serving']['score_timeout_ms']}ms target")

        # 8. Update Redis cache
        self.cache.update(customer_id, txn, result.trs_score)

        logger.debug(f"TXN {txn.get('transaction_id', '?')} → "
                     f"TRS={result.trs_score:.1f} [{result.band}] in {elapsed:.1f}ms")
        return result

    @classmethod
    def from_saved_models(cls, cfg: dict) -> "TransactionScorer":
        """Load all models from disk and return a ready scorer."""
        import joblib
        from pathlib import Path

        scaler, scaler_cols = None, []
        scaler_path = Path(cfg["paths"]["models_dir"]) / "scaler.pkl"
        if scaler_path.exists():
            raw = joblib.load(scaler_path)
            if isinstance(raw, dict):
                scaler = raw["scaler"]
                scaler_cols = raw.get("scaler_cols", [])
            else:
                scaler = raw   # legacy pkl — plain scaler, no col list

        xgb_model = XGBoostTRSModel.load(cfg)
        ae_model = AutoencoderAnomalyDetector.load(cfg)
        ensemble = EnsembleScorer(cfg)
        try:
            ensemble.load()
        except Exception:
            logger.warning("No saved ensemble weights — using initial weights")

        cache = CustomerHistoryCache(cfg)
        return cls(cfg, xgb_model, ae_model, ensemble, cache, scaler, scaler_cols)
