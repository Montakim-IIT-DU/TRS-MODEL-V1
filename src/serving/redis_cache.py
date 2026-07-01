"""
Redis cache for 90-day rolling customer history.
Updated after every scored transaction. Lookup < 5ms target.
"""
import json
import time
from datetime import datetime, timedelta
from typing import Any
from loguru import logger

try:
    import redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False


class CustomerHistoryCache:
    """
    Stores per-customer rolling aggregates in Redis.
    Falls back to an in-memory dict when Redis is unavailable (dev mode).
    """
    TTL_SECONDS = 90 * 24 * 3600        # 90 days
    GRAPH_TTL_SECONDS = 7 * 24 * 3600   # graph cache refreshed nightly; generous
                                          # TTL so one missed refresh doesn't wipe it

    def __init__(self, cfg: dict):
        srv = cfg["serving"]
        self._redis: "redis.Redis | None" = None
        self._memory: dict[str, dict] = {}   # fallback
        self._use_redis = False

        if REDIS_AVAILABLE:
            try:
                self._redis = redis.Redis(
                    host=srv["redis_host"],
                    port=srv["redis_port"],
                    db=srv["redis_db"],
                    decode_responses=True,
                    socket_connect_timeout=2,
                )
                self._redis.ping()
                self._use_redis = True
                logger.info(f"Redis connected: {srv['redis_host']}:{srv['redis_port']}")
            except Exception as e:
                logger.warning(f"Redis unavailable ({e}) — using in-memory fallback")
        else:
            logger.warning("redis-py not installed — using in-memory fallback")

    def get(self, customer_id: str) -> dict:
        key = f"trs:cust:{customer_id}"
        if self._use_redis:
            raw = self._redis.get(key)
            history = json.loads(raw) if raw else self._default_history()
        else:
            history = self._memory.get(key, self._default_history())
        return self._overlay_graph_features(customer_id, history)

    def _overlay_graph_features(self, customer_id: str, history: dict) -> dict:
        """Merge cached graph-batch features (see src/serving/graph_features.py)
        on top of the rolling history dict, so out_degree/in_degree/pagerank/
        betweenness/clustering reflect real topology instead of staying at
        their cold-start defaults of 0. high_risk_neighbours is tracked live
        in update() below — only backfilled from the batch job if this
        customer has no live count yet."""
        graph_feats = self.get_graph_features(customer_id)
        if not graph_feats:
            return history
        history = dict(history)
        for k in ("out_degree", "in_degree", "pagerank", "betweenness", "clustering"):
            if k in graph_feats:
                history[k] = graph_feats[k]
        if graph_feats.get("high_risk_neighbours") and not history.get("high_risk_neighbours"):
            history["high_risk_neighbours"] = graph_feats["high_risk_neighbours"]
        return history

    def _graph_key(self, customer_id: str) -> str:
        return f"trs:graph:{customer_id}"

    def get_graph_features(self, customer_id: str) -> dict | None:
        """Read this customer's cached graph-batch features, if any (populated
        by src/serving/graph_features.py:refresh_graph_cache)."""
        key = self._graph_key(customer_id)
        if self._use_redis:
            raw = self._redis.get(key)
            return json.loads(raw) if raw else None
        return self._memory.get(key)

    def set_graph_features(self, customer_id: str, features: dict[str, float]) -> None:
        """Write this customer's graph-batch features. Called by the nightly
        refresh job, never by per-transaction scoring."""
        key = self._graph_key(customer_id)
        if self._use_redis:
            self._redis.setex(key, self.GRAPH_TTL_SECONDS, json.dumps(features))
        else:
            self._memory[key] = features

    def update(self, customer_id: str, txn: dict[str, Any], trs_score: float) -> None:
        key = f"trs:cust:{customer_id}"
        history = self.get(customer_id)

        now = datetime.utcnow()
        amount = float(txn.get("txn_amount", 0))
        cp_id = str(txn.get("counterparty_id", ""))
        cp_risk = float(txn.get("counterparty_country_risk", 0.0))

        # rolling counts — push timestamp then prune old entries
        history["txn_timestamps"].append(now.isoformat())
        history["txn_timestamps"] = self._prune_older_than(history["txn_timestamps"], now, days=30)

        history["txn_count_24h"] = self._count_within(history["txn_timestamps"], now, hours=24)
        history["txn_count_7d"] = self._count_within(history["txn_timestamps"], now, days=7)
        history["txn_count_30d"] = len(history["txn_timestamps"])

        # rolling average amount (exponential moving average)
        alpha = 0.05
        history["avg_amount"] = (1 - alpha) * history.get("avg_amount", amount) + alpha * amount

        # days since last txn
        if history.get("last_txn_ts"):
            last = datetime.fromisoformat(history["last_txn_ts"])
            history["days_since_last_txn"] = (now - last).total_seconds() / 86400
        else:
            history["days_since_last_txn"] = 30.0
        history["last_txn_ts"] = now.isoformat()

        # counterparty diversity
        cps = set(history.get("counterparty_set", []))
        cps.add(cp_id)
        if len(cps) > 500:
            cps = set(list(cps)[-500:])   # cap memory
        history["counterparty_set"] = list(cps)
        history["cp_diversity_ratio"] = min(1.0, len(cps) / 100)
        history["is_new_counterparty"] = int(len(cps) == 1)

        # high-risk neighbour count
        hrn = history.get("high_risk_neighbours", 0)
        if cp_risk >= 0.7:
            hrn += 1
        history["high_risk_neighbours"] = hrn

        # structuring — rolling window counts (BB01: monthly, legacy: 3-day)
        if txn.get("structuring_pattern", 0):
            history["structuring_events"].append(now.isoformat())
        history["structuring_events"] = self._prune_older_than(
            history["structuring_events"], now, days=30
        )
        history["structuring_count_3d"] = self._count_within(
            history["structuring_events"], now, days=3
        )
        history["structuring_count_month"] = len(history["structuring_events"])

        # BB02 — high-value tracking
        history["max_txn_6m"] = max(history.get("max_txn_6m", 0.0), amount)
        history["txn_count_1d"] = history["txn_count_24h"]
        history["weekly_total_bdt"] = float(history.get("weekly_total_bdt", 0)) + amount
        history["monthly_total_bdt"] = float(history.get("monthly_total_bdt", 0)) + amount
        history["daily_total_bdt"] = float(history.get("daily_total_bdt", 0)) + amount

        # BB05 — quick withdrawal pattern
        is_withdrawal = txn.get("txn_type", "") in ("cash_withdrawal", "atm", "wire")
        if is_withdrawal:
            history["withdrawal_events"].append(now.isoformat())
        history["withdrawal_events"] = self._prune_older_than(
            history["withdrawal_events"], now, days=10
        )
        history["same_day_withdrawal_count_week"] = self._count_within(
            history["withdrawal_events"], now, days=7
        )

        # BB06 — fragmented multi-branch deposits
        is_cash_dep = txn.get("txn_type", "") == "cash_deposit"
        if is_cash_dep and amount > 100_000:
            history["fragmented_cash_deposits_1d"] = history.get("fragmented_cash_deposits_1d", 0) + 1

        # BB07 — late-night count
        hour = int(txn.get("hour_of_day", 12))
        if hour >= 22 or hour < 6:
            history["late_night_txn_count_1d"] = history.get("late_night_txn_count_1d", 0) + 1

        # BB14 — unique senders in 5 days (track unique counterparties who sent to this customer)
        if not is_withdrawal and cp_id:
            senders_5d = set(history.get("senders_5d_set", []))
            senders_5d.add(cp_id)
            if len(senders_5d) > 200:
                senders_5d = set(list(senders_5d)[-200:])
            history["senders_5d_set"] = list(senders_5d)
            history["sender_count_5d"] = len(senders_5d)

        # BB15/BB18 — recipient count today
        if is_withdrawal or txn.get("txn_type", "") in ("wire", "ach", "internal_transfer"):
            recip_set = set(history.get("recipients_1d_set", []))
            recip_set.add(cp_id)
            history["recipients_1d_set"] = list(recip_set)
            history["recipient_count_1d"] = len(recip_set)

        # BB16 — low cash count in 30 days
        is_cash = bool(txn.get("is_cash", 0))
        if is_cash and amount <= 100_000:
            history["low_cash_count_30d"] = history.get("low_cash_count_30d", 0) + 1

        # BB19 — small cash count in 3 days
        if is_cash and 5_000 <= amount <= 50_000:
            history["small_cash_count_3d"] = history.get("small_cash_count_3d", 0) + 1

        # BB24/25 — cash totals
        if is_cash:
            history["monthly_cash_total"] = float(history.get("monthly_cash_total", 0)) + amount
        if is_cash_dep and txn.get("is_staff_account", 0):
            history["cash_deposit_30d"] = float(history.get("cash_deposit_30d", 0)) + amount

        # BB29 — amount return ratio tracking
        history["amount_return_ratio"] = float(txn.get("amount_return_ratio", 0.0))
        history["cycle_flag"] = int(txn.get("cycle_flag", 0))

        # BB13 — TP violation
        tp_limit = float(txn.get("tp_monthly_limit", 0))
        if tp_limit > 0 and amount > 3 * tp_limit:
            history["tp_violation_count_month"] = history.get("tp_violation_count_month", 0) + 1

        # band
        history["band_encoded"] = self._score_to_band(trs_score)

        if self._use_redis:
            self._redis.setex(key, self.TTL_SECONDS, json.dumps(history))
        else:
            self._memory[key] = history

    def _default_history(self) -> dict:
        return {
            # Core rolling counts
            "txn_timestamps": [],
            "txn_count_24h": 0,
            "txn_count_7d": 0,
            "txn_count_30d": 0,
            "txn_count_1d": 0,
            "avg_amount": 0.0,
            "last_txn_ts": None,
            "days_since_last_txn": 30.0,
            # Counterparty
            "counterparty_set": [],
            "cp_diversity_ratio": 0.0,
            "is_new_counterparty": 1,
            "high_risk_neighbours": 0,
            # Graph
            "out_degree": 0,
            "in_degree": 0,
            "pagerank": 0.0,
            "betweenness": 0.0,
            "clustering": 0.0,
            "cycle_flag": 0,
            "layering_hops": 0,
            "amount_percentile": 0.5,
            # BB01 — structuring
            "structuring_events": [],
            "structuring_count_3d": 0,
            "structuring_count_month": 0,
            # BB02 — high-value
            "max_txn_6m": 0.0,
            "weekly_total_bdt": 0.0,
            "monthly_total_bdt": 0.0,
            "daily_total_bdt": 0.0,
            "txn_count_6m_avg_monthly": 0.0,
            # BB05 — quick withdrawal
            "withdrawal_events": [],
            "same_day_withdrawal_count_week": 0,
            "withdrawal_pct_next_day": 0.0,
            "rapid_withdrawal_count_10d": 0,
            # BB06 — smurfing
            "fragmented_cash_deposits_1d": 0,
            # BB07 — late night
            "late_night_txn_count_1d": 0,
            # BB13 — TP
            "tp_violation_count_month": 0,
            "tp_breach_count_3m": 0,
            # BB14 — unrelated senders
            "senders_5d_set": [],
            "sender_count_5d": 0,
            "sender_count_30d": 0,
            "withdrawal_pct_5d": 0.0,
            # BB16/17 — low cash
            "low_cash_count_30d": 0,
            # BB18 — recipients
            "recipients_1d_set": [],
            "recipient_count_1d": 0,
            # BB19 — small cash
            "small_cash_count_3d": 0,
            # BB24/25 — cash totals
            "monthly_cash_total": 0.0,
            "cash_deposit_30d": 0.0,
            # BB26 — pay order
            "parked_po_count": 0,
            # BB29 — round-trip
            "amount_return_ratio": 0.0,
            # Scoring
            "band_encoded": 0,
        }

    @staticmethod
    def _prune_older_than(timestamps: list[str], now: datetime, days: int = 30, hours: int = 0) -> list[str]:
        cutoff = now - timedelta(days=days, hours=hours)
        return [ts for ts in timestamps if datetime.fromisoformat(ts) >= cutoff]

    @staticmethod
    def _count_within(timestamps: list[str], now: datetime, days: int = 0, hours: int = 0) -> int:
        cutoff = now - timedelta(days=days, hours=hours)
        return sum(1 for ts in timestamps if datetime.fromisoformat(ts) >= cutoff)

    @staticmethod
    def _score_to_band(score: float) -> int:
        if score <= 30:
            return 0
        elif score <= 55:
            return 1
        elif score <= 75:
            return 2
        return 3
