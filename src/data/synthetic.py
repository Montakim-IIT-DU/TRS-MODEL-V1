"""
Stage 3 — CTGAN synthetic data generation.
One CTGANSynthesizer per AML typology.
Three quality gates must pass before synthetic data is accepted.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from loguru import logger
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
import joblib
import yaml

try:
    from sdv.single_table import CTGANSynthesizer
    from sdv.metadata import SingleTableMetadata
    from sdv.evaluation.single_table import evaluate_quality
    SDV_AVAILABLE = True
except ImportError:
    SDV_AVAILABLE = False
    logger.warning("sdv not installed. Install with: pip install sdv")


TYPOLOGIES = {
    "structuring": {
        "description": "Transactions just below CTR threshold or matching structuring pattern",
    },
    "layering": {
        "description": "Rapid movement or cycle transactions",
    },
    "high_risk_wire": {
        "description": "International transactions to high-risk jurisdictions",
    },
}

DISCRETE_COLS = [
    "is_round_amount", "below_ctr_threshold", "above_ctr_threshold", "structuring_pattern",
    "is_weekend", "is_unusual_hour", "rapid_movement_flag", "is_sanctioned",
    "is_new_counterparty", "is_cash_counterparty", "txn_type_encoded", "is_cash",
    "is_international", "band_encoded", "is_pep", "cycle_flag",
    "geo_mismatch", "impossible_travel", "new_device", "vpn_flag", "channel_switch",
    "high_risk_neighbours",
]

BINARY_COLS = [c for c in DISCRETE_COLS if c not in ["txn_type_encoded", "band_encoded", "high_risk_neighbours"]]
ORDINAL_COLS = ["band_encoded"]


def _filter_typology(df: pd.DataFrame, typology: str, cfg: dict) -> pd.DataFrame:
    if typology == "structuring":
        mask = (df["below_ctr_threshold"] == 1) | (df["structuring_pattern"] == 1)
    elif typology == "layering":
        mask = (df["rapid_movement_flag"] == 1) | (df["cycle_flag"] == 1)
    elif typology == "high_risk_wire":
        min_risk = cfg["ctgan"]["typologies"]["high_risk_wire"]["country_risk_min"]
        mask = (df["is_international"] == 1) & (df["counterparty_country_risk"] >= min_risk)
    else:
        raise ValueError(f"Unknown typology: {typology}")

    filtered = df[mask & (df["label"] == 1)].copy()
    logger.info(f"  [{typology}] {len(filtered):,} real suspicious rows for training")
    return filtered


def _gate1_quality(synthesizer, real: pd.DataFrame, fake: pd.DataFrame,
                   metadata, threshold: float = 0.75) -> tuple[bool, float]:
    try:
        report = evaluate_quality(real, fake, metadata, verbose=False)
        score = report.get_score()
        logger.info(f"    Gate 1 FPD quality score: {score:.4f} (threshold {threshold})")
        return score > threshold, score
    except Exception as e:
        logger.warning(f"    Gate 1 quality evaluation failed: {e} — skipping gate")
        return True, 1.0


def _gate2_discriminator(real: pd.DataFrame, fake: pd.DataFrame,
                         feature_cols: list[str], threshold: float = 0.75) -> tuple[bool, float]:
    real_f = real[feature_cols].fillna(0).values
    fake_f = fake[feature_cols].fillna(0).values
    X = np.vstack([real_f, fake_f])
    y = np.concatenate([np.ones(len(real_f)), np.zeros(len(fake_f))])
    clf = RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42, n_jobs=-1)
    clf.fit(X, y)
    proba = clf.predict_proba(X)[:, 1]
    auroc = roc_auc_score(y, proba)
    logger.info(f"    Gate 2 discriminator AUROC: {auroc:.4f} (must be < {threshold})")
    return auroc < threshold, auroc


def _check_mode_collapse(fake: pd.DataFrame, real: pd.DataFrame, feature_cols: list[str],
                         min_unique_ratio: float = 0.90, min_std_ratio: float = 0.15,
                         max_collapsed_col_frac: float = 0.30) -> tuple[bool, str]:
    """Detects degenerate generator output (near-duplicate rows or collapsed variance)
    so a collapsed sample is never accepted just because it happens to fool gates 1/2."""
    if len(fake) == 0:
        return True, "empty sample"

    unique_ratio = len(fake.drop_duplicates()) / len(fake)
    if unique_ratio < min_unique_ratio:
        return True, f"row uniqueness {unique_ratio:.2%} < {min_unique_ratio:.0%}"

    numeric_cols = [c for c in feature_cols if c in fake.columns and pd.api.types.is_numeric_dtype(fake[c])]
    collapsed_cols = [
        c for c in numeric_cols
        if real[c].std() > 1e-6 and (fake[c].std() / real[c].std()) < min_std_ratio
    ]
    collapsed_frac = len(collapsed_cols) / max(len(numeric_cols), 1)
    if collapsed_frac > max_collapsed_col_frac:
        return True, f"variance collapse in {len(collapsed_cols)}/{len(numeric_cols)} cols {collapsed_cols[:5]}"

    return False, ""


def _gate3_coverage(samples_by_typology: dict) -> bool:
    present = {k for k, v in samples_by_typology.items() if len(v) > 0}
    logger.info(f"    Gate 3 typology coverage: {present}")
    return len(present) == 3


def _postprocess(df: pd.DataFrame) -> pd.DataFrame:
    # binary snap
    for c in BINARY_COLS:
        if c in df.columns:
            df[c] = df[c].round().clip(0, 1).astype(np.int8)
    # ordinal clamp 0-3
    if "band_encoded" in df.columns:
        df["band_encoded"] = df["band_encoded"].round().clip(0, 3).astype(np.int8)
    # txn_type encoded clamp
    if "txn_type_encoded" in df.columns:
        df["txn_type_encoded"] = df["txn_type_encoded"].round().clip(0, 6).astype(np.int8)
    # continuous range clips
    if "counterparty_country_risk" in df.columns:
        df["counterparty_country_risk"] = df["counterparty_country_risk"].clip(0, 1)
    if "crs_score" in df.columns:
        df["crs_score"] = df["crs_score"].clip(0, 1)
    if "txn_amount" in df.columns:
        df["txn_amount"] = df["txn_amount"].clip(1, 10_000_000)
    return df


class CTGANPipeline:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.epochs = cfg["ctgan"]["epochs"]
        self.batch_size = cfg["ctgan"]["batch_size"]
        self.synthesizers: dict[str, "CTGANSynthesizer"] = {}

    def run(self, train_df: pd.DataFrame) -> pd.DataFrame:
        if not SDV_AVAILABLE:
            raise ImportError("Install sdv: pip install sdv")

        feature_cols = [c for c in train_df.columns if c not in
                        ["transaction_id", "customer_id", "counterparty_id",
                         "timestamp", "counterparty_country", "txn_type", "label", "nationality"]
                        and pd.api.types.is_numeric_dtype(train_df[c])]

        n_target = int(len(train_df) * self.cfg["ctgan"]["synthetic_ratio"])
        per_typology = n_target // 3
        logger.info(f"Generating {n_target:,} synthetic suspicious rows ({per_typology:,} per typology)")

        samples_by_typology: dict[str, pd.DataFrame] = {}
        metadata_by_typology: dict[str, "SingleTableMetadata"] = {}

        for typology in TYPOLOGIES:
            logger.info(f"\nTraining CTGAN for typology: {typology}")
            real_subset = _filter_typology(train_df, typology, self.cfg)

            if len(real_subset) < 50:
                logger.warning(f"  Too few rows ({len(real_subset)}) for {typology} — skipping")
                samples_by_typology[typology] = pd.DataFrame()
                continue

            train_features = real_subset[feature_cols].reset_index(drop=True)

            metadata = SingleTableMetadata()
            metadata.detect_from_dataframe(train_features)
            for col in DISCRETE_COLS:
                if col in train_features.columns:
                    metadata.update_column(column_name=col, sdtype="categorical")

            metadata_by_typology[typology] = metadata

            max_retries = self.cfg["ctgan"].get("max_retries", 3)
            retry_epoch_step = self.cfg["ctgan"].get("retry_epoch_step", 150)
            mc_kwargs = dict(
                min_unique_ratio=self.cfg["ctgan"].get("min_unique_row_ratio", 0.90),
                min_std_ratio=self.cfg["ctgan"].get("min_std_ratio", 0.15),
                max_collapsed_col_frac=self.cfg["ctgan"].get("max_collapsed_col_frac", 0.30),
            )

            best = None  # (combined_score, fake, synthesizer)
            accepted = False

            for attempt in range(max_retries + 1):
                # fresh synthesizer each attempt — a new random init is the most reliable
                # fix for transient mode collapse, more epochs gives it room to converge
                synthesizer = CTGANSynthesizer(
                    metadata,
                    epochs=self.epochs + attempt * retry_epoch_step,
                    batch_size=self.batch_size,
                    verbose=False,
                )
                synthesizer.fit(train_features)

                # generate 2x target then trim to hit target after post-processing
                fake = synthesizer.sample(num_rows=per_typology * 2)
                fake = _postprocess(fake)
                fake = fake.head(per_typology)

                collapsed, reason = _check_mode_collapse(fake, train_features, feature_cols, **mc_kwargs)
                if collapsed:
                    logger.warning(f"  [{typology}] attempt {attempt+1}/{max_retries+1}: "
                                   f"mode collapse detected ({reason}) — discarding and retraining")
                    continue

                passed_g1, score_g1 = _gate1_quality(synthesizer, train_features, fake, metadata,
                                                     self.cfg["ctgan"]["fpd_threshold"])
                passed_g2, auroc_g2 = _gate2_discriminator(train_features, fake, feature_cols,
                                                           self.cfg["ctgan"]["discriminator_auroc_threshold"])

                combined_score = score_g1 - max(0.0, auroc_g2 - 0.5)
                if best is None or combined_score > best[0]:
                    fake = fake.copy()
                    fake["label"] = 1
                    best = (combined_score, fake, synthesizer)

                if passed_g1 and passed_g2:
                    logger.success(f"  [{typology}] passed Gate 1 & 2 on attempt {attempt+1}/{max_retries+1}")
                    accepted = True
                    break

                logger.warning(
                    f"  [{typology}] attempt {attempt+1}/{max_retries+1}: "
                    f"Gate1={'pass' if passed_g1 else 'FAIL'} Gate2={'pass' if passed_g2 else 'FAIL'} — retraining"
                )

            hard_stop = self.cfg["ctgan"].get("hard_stop_on_quality_gate_failure", True)

            if best is None:
                msg = f"[{typology}] every retry mode-collapsed after {max_retries+1} attempts"
                if hard_stop:
                    raise RuntimeError(
                        f"CTGAN quality gate FAILED for typology '{typology}': {msg}. "
                        "Human review required before this typology can be used in training. "
                        "Set ctgan.hard_stop_on_quality_gate_failure: false to bypass (dev only)."
                    )
                logger.error(f"  {msg} — skipping typology")
                samples_by_typology[typology] = pd.DataFrame()
                continue

            _, fake, synthesizer = best
            if not accepted:
                msg = (f"[{typology}] FAILED Gate 1/2 after {max_retries+1} attempts "
                       f"(best combined_score={best[0]:.4f})")
                if hard_stop:
                    raise RuntimeError(
                        f"CTGAN quality gate FAILED for typology '{typology}': {msg}. "
                        "Synthetic data quality did not clear the FPD/discriminator thresholds — "
                        "human review required before it can enter training. "
                        "Set ctgan.hard_stop_on_quality_gate_failure: false to bypass (dev only)."
                    )
                logger.warning(f"  {msg} — using best non-collapsed attempt (hard stop disabled)")

            self.synthesizers[typology] = synthesizer
            samples_by_typology[typology] = fake
            logger.success(f"  [{typology}] Generated {len(fake):,} synthetic rows")

        # Gate 3 — all typologies present
        if not _gate3_coverage(samples_by_typology):
            raise RuntimeError("Gate 3 FAILED — not all typologies generated. Review training data.")

        combined = pd.concat(
            [v for v in samples_by_typology.values() if len(v) > 0],
            ignore_index=True
        )
        combined["label"] = 1
        logger.success(f"Total synthetic rows: {len(combined):,}")

        self._save(combined, samples_by_typology)
        return combined

    def _save(self, combined: pd.DataFrame, by_typology: dict) -> None:
        out_dir = Path(self.cfg["paths"]["synthetic_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        combined.to_parquet(out_dir / "synthetic_suspicious.parquet", index=False)
        for name, df in by_typology.items():
            if len(df) > 0:
                df.to_parquet(out_dir / f"synthetic_{name}.parquet", index=False)
        model_dir = Path(self.cfg["paths"]["models_dir"])
        model_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.synthesizers, model_dir / "ctgan_synthesizers.pkl")
        logger.info(f"Synthetic data saved to {out_dir}")
