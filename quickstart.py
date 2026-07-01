"""
TRS Model Quick-Start
Run this first to generate sample data and verify the full pipeline works end-to-end.

Usage:
    python quickstart.py                    # full run
    python quickstart.py --skip-ctgan       # skip CTGAN (faster dev cycle)
    python quickstart.py --skip-optuna      # skip 80-trial search (use defaults)
    python quickstart.py --demo-only        # skip training, just show a scored transaction
"""
import sys
import yaml
import argparse
import numpy as np
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--skip-ctgan", action="store_true")
    p.add_argument("--skip-optuna", action="store_true")
    p.add_argument("--demo-only", action="store_true", help="Skip training; score a sample transaction")
    p.add_argument("--config", default="config.yaml")
    args = p.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.demo_only:
        _demo_score(cfg)
        return

    # ---- Step 1: generate sample data if not present ----
    raw_path = Path(cfg["paths"]["raw_data"])
    if not raw_path.exists():
        print(f"\n[1/5] Generating 2,000,000-row sample dataset → {raw_path}")
        from src.data.generator import generate_dataset
        generate_dataset(
            n_rows=cfg["data"]["total_rows"],
            suspicious_ratio=0.0005,
            seed=cfg["data"]["random_seed"],
            output_path=str(raw_path),
        )
    else:
        print(f"\n[1/5] Raw data already exists: {raw_path}")

    # ---- Step 2: run full training pipeline ----
    print("\n[2/5] Running training pipeline (Stages 1-7)...")
    from training.train_pipeline import run
    run(cfg_path=args.config, skip_ctgan=args.skip_ctgan, skip_optuna=args.skip_optuna)

    # ---- Step 3: verify models saved ----
    models_dir = Path(cfg["paths"]["models_dir"])
    expected_files = ["xgboost_model.pkl", "autoencoder.pt", "scaler.pkl", "ensemble_weights.pkl"]
    print("\n[3/5] Checking saved model files:")
    for fname in expected_files:
        p2 = models_dir / fname
        status = "OK" if p2.exists() else "MISSING"
        print(f"  [{status}] {p2}")

    # ---- Step 4: score a sample transaction ----
    print("\n[4/5] Scoring a sample high-risk transaction...")
    _demo_score(cfg)

    # ---- Step 5: run fairness + drift checks ----
    print("\n[5/5] Running drift and fairness checks...")
    _run_checks(cfg)

    print("\n=== TRS Model quick-start complete ===")
    print("Start the API:  python -m uvicorn api.app:app --host 0.0.0.0 --port 8000")
    print("Retrain:        python -m training.retrain --mode incremental")
    print("Generate data:  python -m src.data.generator")


def _demo_score(cfg: dict) -> None:
    from src.serving.score_transaction import TransactionScorer
    try:
        scorer = TransactionScorer.from_saved_models(cfg)
    except Exception as e:
        print(f"  Could not load models ({e}). Run training first.")
        return

    # High-risk demo: structuring below 10L BDT CTR threshold, sanctioned country
    sample_txn = {
        "transaction_id": "TXN_DEMO_001",
        "customer_id": "CUST_DEMO",
        "counterparty_id": "CP_IR_001",
        # BDT 9.8 Lakh — in the structuring band (9L-9.99L BDT)
        "txn_amount": 980_000.00,
        "txn_type": "cash_deposit",
        "counterparty_country": "IR",
        "counterparty_country_risk": 0.95,
        "is_sanctioned": 1,
        "is_international": 1,
        "is_pep": 0,
        "crs_score": 0.85,
        "timestamp": "2024-01-15T23:30:00",   # late-night — BB07
        "geo_mismatch": 1,
        "impossible_travel": 0,
        "new_device": 1,
        "ip_risk": 0.8,
        "vpn_flag": 1,
        "channel_switch": 0,
        "cycle_flag": 0,
        "is_new_counterparty": 1,
        "structuring_pattern": 1,
        "rapid_movement_flag": 1,
        # BB-specific fields
        "account_type": "individual",
        "account_age_days": 25,              # BB09: new account
        "is_dormant": 0,
        "is_frozen": 0,
        "tp_monthly_limit": 500_000,         # BB13: this txn > 3× TP limit
        "is_charity_donation": 0,
        "is_precious_metal_dealer": 0,
        "is_staff_account": 0,
        "is_pay_order": 0,
        "annual_turnover": 2_000_000,
        "product_risk_level": 0.3,
        "has_crypto_keyword": 0,
        "hour_of_day": 23,
        "amount_return_ratio": 0.0,
    }

    result = scorer.score_transaction(sample_txn)
    d = result.to_dict()
    print(f"  TRS Score:      {d['trs_score']}")
    print(f"  Band:           {d['band']}")
    print(f"  Layer scores:   {d['layer_scores']}")
    print(f"  Rules fired:    {d['rules_triggered']}")
    print(f"  Critical override: {d['critical_override']}")
    print(f"  SHAP top-5:     {d['shap_explanation']}")
    print(f"  Elapsed:        {d['elapsed_ms']}ms")


def _run_checks(cfg: dict) -> None:
    from src.monitoring.drift import DriftMonitor
    from src.monitoring.fairness import FairnessAuditor
    from src.data.splitter import TemporalSplitter

    try:
        train_df, val_df, test_df = TemporalSplitter.load_splits(cfg)
    except Exception as e:
        print(f"  Could not load splits for checks: {e}")
        return

    # Drift
    dm = DriftMonitor(cfg)
    dm.set_reference(train_df)
    drift_report = dm.check(val_df)
    print(f"  Drift — features drifted: {drift_report['n_drifted']}, alert: {drift_report['drift_triggered']}")

    # Fairness
    if "label" in test_df.columns and "nationality" in test_df.columns:
        from src.models.xgboost_model import XGBoostTRSModel
        from src.features.engineer import get_feature_matrix, FeatureEngineer
        fe = FeatureEngineer()
        test_fe = fe.build_features(test_df)
        try:
            xgb = XGBoostTRSModel.load(cfg)
            from src.features.engineer import get_feature_matrix
            X_test = get_feature_matrix(test_fe)
            proba = xgb.predict_proba(X_test)
            test_fe["predicted_label"] = (proba >= xgb.threshold).astype(int)
            fa = FairnessAuditor(cfg)
            report = fa.audit(test_fe)
            print(f"  Fairness — disparity ratio: {report.disparity_ratio:.2f}, status: {report.status}")
        except Exception as e:
            print(f"  Fairness check error: {e}")


if __name__ == "__main__":
    main()
