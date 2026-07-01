"""
Stage 8 — Nightly graph feature cache refresh.
Rebuilds the customer transaction graph and pushes out_degree/in_degree/
pagerank/betweenness/clustering into Redis for CustomerHistoryCache to serve.

Run on a schedule (e.g. nightly cron):
    python -m training.graph_refresh
"""
import sys
import yaml
from pathlib import Path
from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.serving.graph_features import refresh_graph_cache


def load_cfg(path: str = "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def main(cfg_path: str = "config.yaml") -> None:
    cfg = load_cfg(cfg_path)
    n = refresh_graph_cache(cfg)
    logger.success(f"Graph refresh complete — {n:,} customers cached")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml")
    args = p.parse_args()
    main(args.config)
