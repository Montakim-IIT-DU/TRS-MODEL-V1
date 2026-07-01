"""Temporary validation script — confirms sdv install + CTGANPipeline + 3 gates work end-to-end.
Not part of the production pipeline; safe to delete after use."""
import sys, time
sys.path.insert(0, ".")
import yaml
from loguru import logger

from src.data.generator import generate_dataset
from src.data.synthetic import CTGANPipeline

with open("config.yaml") as f:
    cfg = yaml.safe_load(f)

# Reduced settings so the validation finishes in a few minutes instead of hours.
cfg["ctgan"]["epochs"] = 25
cfg["ctgan"]["batch_size"] = 100
cfg["ctgan"]["max_retries"] = 2
cfg["ctgan"]["retry_epoch_step"] = 15

logger.info("Generating small synthetic raw dataset for validation...")
df = generate_dataset(n_rows=60_000, suspicious_ratio=0.015, seed=42)
sus = df[df["label"] == 1]
logger.info(f"Suspicious rows: {len(sus)}")
for typ, mask in [
    ("structuring", (sus["below_ctr_threshold"] == 1) | (sus["structuring_pattern"] == 1)),
    ("layering", (sus["rapid_movement_flag"] == 1) | (sus["cycle_flag"] == 1)),
    ("high_risk_wire", (sus["is_international"] == 1) & (sus["counterparty_country_risk"] >= 0.7)),
]:
    logger.info(f"  {typ}: {mask.sum()} real rows")

t0 = time.time()
pipeline = CTGANPipeline(cfg)
synthetic_df = pipeline.run(df)
elapsed = time.time() - t0

logger.success(f"DONE in {elapsed:.1f}s — synthetic rows: {len(synthetic_df)}")
logger.success(f"Columns: {list(synthetic_df.columns)[:8]}...")
