"""
Bangladesh Bank (BB) AML Monitoring — 29-indicator rule engine.
Aligned with BB_Monitoring_indicators_V4 (Southeast Bank PLC.).
All monetary thresholds in BDT (Bangladeshi Taka).

Critical rules force ensemble TRS score >= 80:
  BB01  — Structuring (sub-10L monthly accumulation)
  BB11  — Transaction in frozen/suspended account
  BB29  — Round-tripping / circular funds
  BB_SANCTIONS — Sanctioned entity/jurisdiction

Rule score = min(1.0, sum(triggered contributions) / 2.0)
"""
from dataclasses import dataclass
from typing import Any
from loguru import logger


@dataclass
class RuleResult:
    rule_id: str
    triggered: bool
    severity: str          # "critical" | "high" | "medium" | "low"
    description: str
    score_contribution: float = 0.0


class RuleEngine:
    def __init__(self, cfg: dict):
        r = cfg["rules"]
        # Core BDT thresholds
        self.ctr_bdt = float(r.get("CTR_threshold_bdt", 1_000_000))
        self.struct_low_bdt = float(r.get("structuring_low_bdt", 900_000))

        # BB01
        self.BB01_count_month = int(r.get("BB01_count_month", 3))

        # BB02
        self.BB02_max_mult = float(r.get("BB02_max_txn_multiplier", 2.0))
        self.BB02_min_hvt = float(r.get("BB02_min_hvt_amount_bdt", 2_000_000))
        self.BB02_count_1d = int(r.get("BB02_count_1d", 30))
        self.BB02_count_7d = int(r.get("BB02_count_7d", 30))
        self.BB02_weekly_amt = float(r.get("BB02_weekly_amount_bdt", 2_000_000))
        self.BB02_vel_pct = float(r.get("BB02_velocity_pct", 2.0))
        self.BB02_vel_min = int(r.get("BB02_velocity_min_count", 20))

        # BB03
        self.BB03_monthly = float(r.get("BB03_monthly_bdt", 2_000_000))
        self.BB03_count = int(r.get("BB03_count", 5))

        # BB04
        self.BB04_amount = float(r.get("BB04_amount_bdt", 10_000))
        self.BB04_cp_count = int(r.get("BB04_counterparty_count", 10))

        # BB05
        self.BB05a_weekly = int(r.get("BB05a_same_day_weekly_count", 5))
        self.BB05b_pct = float(r.get("BB05b_withdrawal_pct", 0.90))
        self.BB05b_count = int(r.get("BB05b_count_in_10d", 5))

        # BB06
        self.BB06_min = float(r.get("BB06_deposit_min_bdt", 100_000))
        self.BB06_count = int(r.get("BB06_count_1d", 5))

        # BB07
        self.BB07_start = int(r.get("BB07_late_start", 22))
        self.BB07_end = int(r.get("BB07_late_end", 6))
        self.BB07_count = int(r.get("BB07_count_1d", 5))

        # BB08 keywords stored as set for O(1) lookup
        self.BB08_keywords = set(r.get("BB08_keywords", [
            "crypto", "bitcoin", "btc", "ethereum", "eth", "usdt", "tether",
            "binance", "coinbase", "blockchain", "wallet", "defi", "nft",
        ]))

        # BB09
        self.BB09_days = int(r.get("BB09_new_account_days", 30))
        self.BB09_single = float(r.get("BB09_single_txn_bdt", 1_000_000))
        self.BB09_agg = float(r.get("BB09_aggregate_bdt", 2_000_000))
        self.BB09_min_cnt = int(r.get("BB09_min_count", 10))

        # BB10
        self.BB10_bounce = int(r.get("BB10_bounce_count_1d", 5))

        # BB12
        self.BB12_count = int(r.get("BB12_count_1d", 30))
        self.BB12_daily = float(r.get("BB12_daily_amount_bdt", 2_000_000))

        # BB13
        self.BB13a_mult = float(r.get("BB13a_multiplier", 3.0))
        self.BB13a_cnt = int(r.get("BB13a_count_month", 2))
        self.BB13b_mult = float(r.get("BB13b_multiplier", 2.0))
        self.BB13b_cnt = int(r.get("BB13b_count_3m", 2))

        # BB14
        self.BB14_senders = int(r.get("BB14_sender_count_5d", 20))
        self.BB14_wpct = float(r.get("BB14_withdrawal_pct", 0.80))

        # BB15
        self.BB15_ind_min = float(r.get("BB15_individual_min_bdt", 500_000))
        self.BB15_nonind_min = float(r.get("BB15_non_individual_min_bdt", 1_000_000))
        self.BB15_risk = float(r.get("BB15_country_risk_min", 0.7))

        # BB16
        self.BB16_max = float(r.get("BB16_max_amount_bdt", 100_000))
        self.BB16_cnt = int(r.get("BB16_count_30d", 20))

        # BB17
        self.BB17_max = float(r.get("BB17_max_amount_bdt", 100_000))
        self.BB17_cnt = int(r.get("BB17_count_30d", 20))

        # BB18
        self.BB18_recip = int(r.get("BB18_recipient_count", 5))
        self.BB18_ind = float(r.get("BB18_individual_min_bdt", 500_000))
        self.BB18_prop = float(r.get("BB18_proprietor_min_bdt", 1_000_000))

        # BB19
        self.BB19_min = float(r.get("BB19_min_bdt", 5_000))
        self.BB19_max = float(r.get("BB19_max_bdt", 50_000))
        self.BB19_cnt = int(r.get("BB19_count_3d", 5))

        # BB20
        self.BB20_monthly = float(r.get("BB20_monthly_bdt", 50_000_000))

        # BB21
        self.BB21_cash_min = float(r.get("BB21_cash_min_bdt", 2_000_000))

        # BB22
        self.BB22_ind_min = float(r.get("BB22_individual_min_bdt", 500_000))
        self.BB22_nonind_min = float(r.get("BB22_non_individual_min_bdt", 1_000_000))
        self.BB22_prod_risk = float(r.get("BB22_product_risk_min", 0.7))

        # BB23
        self.BB23_monthly = float(r.get("BB23_monthly_bdt", 500_000))
        self.BB23_types = set(r.get("BB23_account_types", ["student", "housewife", "farmer", "minor"]))

        # BB24
        self.BB24_monthly_cash = float(r.get("BB24_monthly_cash_bdt", 10_000_000))

        # BB25
        self.BB25_cash_30d = float(r.get("BB25_cash_30d_bdt", 500_000))

        # BB26
        self.BB26_pct = float(r.get("BB26_pct_of_turnover", 0.30))
        self.BB26_days = int(r.get("BB26_parked_days", 180))
        self.BB26_cnt = int(r.get("BB26_parked_count", 3))

        # BB27
        self.BB27_cnt = int(r.get("BB27_change_count_2m", 3))

        # BB28
        self.BB28_ind_min = float(r.get("BB28_individual_min_bdt", 500_000))
        self.BB28_prop_min = float(r.get("BB28_proprietor_min_bdt", 1_000_000))

        # BB29
        self.BB29_tol = float(r.get("BB29_tolerance", 0.10))

        self.critical_rules = set(r.get("critical_rules", ["BB01", "BB11", "BB29", "BB_SANCTIONS"]))

    # ------------------------------------------------------------------
    def evaluate(
        self, txn: dict[str, Any], history: dict[str, Any]
    ) -> tuple[list[RuleResult], float, bool]:
        """
        Returns:
            results          — list of all 30 RuleResult objects
            rule_score       — 0-1 composite rule score
            critical_override — True if any critical rule triggered (force TRS >= 80)
        """
        results = [
            self._bb_sanctions(txn, history),
            self._bb01_structuring_monthly(txn, history),
            self._bb02a_sudden_high_value(txn, history),
            self._bb02b_high_count_1d(txn, history),
            self._bb02c_high_count_7d(txn, history),
            self._bb02d_velocity_spike(txn, history),
            self._bb03_unusual_donations(txn, history),
            self._bb04_clustered_small(txn, history),
            self._bb05a_quick_withdrawal_weekly(txn, history),
            self._bb05b_next_day_withdrawal(txn, history),
            self._bb06_smurfing_multibranch(txn, history),
            self._bb07_suspicious_timing(txn, history),
            self._bb08_crypto_keywords(txn, history),
            self._bb09_early_high_transaction(txn, history),
            self._bb10_cheque_bounce(txn, history),
            self._bb11_frozen_account(txn, history),
            self._bb12_proprietorship_bulk(txn, history),
            self._bb13a_tp_violation_monthly(txn, history),
            self._bb13b_tp_violation_quarterly(txn, history),
            self._bb14_unrelated_a2a_withdrawal(txn, history),
            self._bb15_high_risk_country(txn, history),
            self._bb16_frequent_low_cash(txn, history),
            self._bb17_many_to_one(txn, history),
            self._bb18_one_to_many(txn, history),
            self._bb19_small_cash_atm_location(txn, history),
            self._bb20_high_value_high_risk_customer(txn, history),
            self._bb21_precious_metal_cash(txn, history),
            self._bb22_high_ml_risk_product(txn, history),
            self._bb23_vulnerable_account(txn, history),
            self._bb24_high_cash_volume_month(txn, history),
            self._bb25_staff_account_cash(txn, history),
            self._bb26_pay_order_anomaly(txn, history),
            self._bb27_static_data_changes(txn, history),
            self._bb28_dormant_account(txn, history),
            self._bb29_round_tripping(txn, history),
        ]

        triggered = [r for r in results if r.triggered]

        # Weighted composite: 2 critical rules max out the score
        total_contrib = sum(r.score_contribution for r in triggered)
        rule_score = min(1.0, total_contrib / 2.0)

        critical_override = any(
            r.triggered and r.rule_id in self.critical_rules for r in results
        )

        if triggered:
            logger.debug(f"BB rules triggered: {[r.rule_id for r in triggered]}")

        return results, rule_score, critical_override

    # ==================================================================
    # Sanctions (always critical — FATF/UN/OFAC/BB watchlist)
    # ==================================================================
    def _bb_sanctions(self, txn: dict, history: dict) -> RuleResult:
        sanctioned = int(txn.get("is_sanctioned", 0))
        return RuleResult(
            rule_id="BB_SANCTIONS",
            triggered=bool(sanctioned),
            severity="critical",
            description="Transaction involves a sanctioned entity or jurisdiction (FATF/UN/OFAC/BB)",
            score_contribution=1.0 if sanctioned else 0.0,
        )

    # ==================================================================
    # BB01 — Structuring / Smurfing: sub-10L cash deposits
    # Cash deposits accumulating 9L-9.99L >2 times in a month
    # ==================================================================
    def _bb01_structuring_monthly(self, txn: dict, history: dict) -> RuleResult:
        amount = float(txn.get("txn_amount", 0))
        txn_type = txn.get("txn_type", "")
        is_cash_dep = txn_type in ("cash_deposit",)
        in_band = self.struct_low_bdt <= amount < self.ctr_bdt
        struct_cnt = int(history.get("structuring_count_month", 0))

        triggered = is_cash_dep and in_band and struct_cnt >= self.BB01_count_month
        return RuleResult(
            rule_id="BB01",
            triggered=triggered,
            severity="critical",
            description=(
                f"Structuring: {struct_cnt} sub-{self.ctr_bdt/100000:.0f}L BDT cash deposits "
                f"this month; current amount={amount:,.0f} BDT"
            ),
            score_contribution=0.80 if triggered else 0.0,
        )

    # ==================================================================
    # BB02a — Sudden high-value: > 2× previous 6-month largest txn
    # ==================================================================
    def _bb02a_sudden_high_value(self, txn: dict, history: dict) -> RuleResult:
        amount = float(txn.get("txn_amount", 0))
        max6m = float(history.get("max_txn_6m", 0))
        triggered = (
            max6m > 0
            and amount > self.BB02_max_mult * max6m
            and amount >= self.BB02_min_hvt
        )
        return RuleResult(
            rule_id="BB02a",
            triggered=triggered,
            severity="high",
            description=(
                f"Sudden high-value: {amount:,.0f} BDT > {self.BB02_max_mult:.0f}× "
                f"6-month max ({max6m:,.0f} BDT)"
            ),
            score_contribution=0.55 if triggered else 0.0,
        )

    # ==================================================================
    # BB02b — > 30 transactions in a single day (all individual accounts)
    # ==================================================================
    def _bb02b_high_count_1d(self, txn: dict, history: dict) -> RuleResult:
        cnt = int(history.get("txn_count_1d", history.get("txn_count_24h", 0)))
        triggered = cnt >= self.BB02_count_1d
        return RuleResult(
            rule_id="BB02b",
            triggered=triggered,
            severity="high",
            description=f"Excessive daily transactions: {cnt} txns in one day (threshold {self.BB02_count_1d})",
            score_contribution=0.50 if triggered else 0.0,
        )

    # ==================================================================
    # BB02c — >= 30 txns in 7 days AND total >= 20 Lakh BDT
    #         (student/housewife/landlord/self-employed/retired/farmer)
    # ==================================================================
    def _bb02c_high_count_7d(self, txn: dict, history: dict) -> RuleResult:
        cnt7 = int(history.get("txn_count_7d", 0))
        weekly_total = float(history.get("weekly_total_bdt", 0))
        triggered = cnt7 >= self.BB02_count_7d and weekly_total >= self.BB02_weekly_amt
        return RuleResult(
            rule_id="BB02c",
            triggered=triggered,
            severity="medium",
            description=(
                f"7-day volume: {cnt7} txns totalling {weekly_total:,.0f} BDT "
                f"(threshold {self.BB02_count_7d} txns / {self.BB02_weekly_amt/100000:.0f}L BDT)"
            ),
            score_contribution=0.45 if triggered else 0.0,
        )

    # ==================================================================
    # BB02d — Monthly txn count > 200% of 6-month avg (min 20/day)
    # ==================================================================
    def _bb02d_velocity_spike(self, txn: dict, history: dict) -> RuleResult:
        cnt_1d = int(history.get("txn_count_1d", history.get("txn_count_24h", 0)))
        avg_monthly = float(history.get("txn_count_6m_avg_monthly", 0))
        triggered = (
            avg_monthly > 0
            and cnt_1d >= self.BB02_vel_min
            and (cnt_1d * 30) > self.BB02_vel_pct * avg_monthly
        )
        return RuleResult(
            rule_id="BB02d",
            triggered=triggered,
            severity="medium",
            description=(
                f"Velocity spike: {cnt_1d} txns/day vs 6m avg "
                f"{avg_monthly/30:.1f}/day (>{self.BB02_vel_pct*100:.0f}% of monthly avg)"
            ),
            score_contribution=0.40 if triggered else 0.0,
        )

    # ==================================================================
    # BB03 — Unusual or repetitive donations to charitable organizations
    # ==================================================================
    def _bb03_unusual_donations(self, txn: dict, history: dict) -> RuleResult:
        is_donation = bool(txn.get("is_charity_donation", 0))
        monthly_don = float(history.get("monthly_donation_total_bdt", 0))
        don_count = int(history.get("donation_count_month", 0))
        triggered = is_donation and (
            monthly_don > self.BB03_monthly or don_count > self.BB03_count
        )
        return RuleResult(
            rule_id="BB03",
            triggered=triggered,
            severity="medium",
            description=(
                f"Unusual donations: {don_count} times, "
                f"monthly total {monthly_don:,.0f} BDT (limits {self.BB03_count}/{self.BB03_monthly/100000:.0f}L BDT)"
            ),
            score_contribution=0.35 if triggered else 0.0,
        )

    # ==================================================================
    # BB04 — Clustered small transactions: >= 10 txns < 10K BDT
    #         from different counterparties in one day
    # ==================================================================
    def _bb04_clustered_small(self, txn: dict, history: dict) -> RuleResult:
        amount = float(txn.get("txn_amount", 0))
        cp_cnt = int(history.get("small_txn_counterparties_1d", 0))
        is_small = amount < self.BB04_amount
        triggered = is_small and cp_cnt >= self.BB04_cp_count
        return RuleResult(
            rule_id="BB04",
            triggered=triggered,
            severity="medium",
            description=(
                f"Clustered small txns: {cp_cnt} counterparties with sub-"
                f"{self.BB04_amount/1000:.0f}K BDT txns today"
            ),
            score_contribution=0.40 if triggered else 0.0,
        )

    # ==================================================================
    # BB05a — Funds withdrawn/transferred same day >= 5 times in a week
    # ==================================================================
    def _bb05a_quick_withdrawal_weekly(self, txn: dict, history: dict) -> RuleResult:
        same_day_w = int(history.get("same_day_withdrawal_count_week", 0))
        triggered = same_day_w >= self.BB05a_weekly
        return RuleResult(
            rule_id="BB05a",
            triggered=triggered,
            severity="medium",
            description=(
                f"Quick withdrawal pattern: {same_day_w} same-day withdrawals "
                f"this week (threshold {self.BB05a_weekly})"
            ),
            score_contribution=0.35 if triggered else 0.0,
        )

    # ==================================================================
    # BB05b — >= 90% withdrawal of credited amount next day, 5× in 10 days
    # ==================================================================
    def _bb05b_next_day_withdrawal(self, txn: dict, history: dict) -> RuleResult:
        wpct = float(history.get("withdrawal_pct_next_day", 0.0))
        w10d = int(history.get("rapid_withdrawal_count_10d", 0))
        triggered = wpct >= self.BB05b_pct and w10d >= self.BB05b_count
        return RuleResult(
            rule_id="BB05b",
            triggered=triggered,
            severity="medium",
            description=(
                f"Rapid fund movement: {wpct*100:.0f}% next-day withdrawal rate, "
                f"{w10d} occurrences in 10 days"
            ),
            score_contribution=0.40 if triggered else 0.0,
        )

    # ==================================================================
    # BB06 — Smurfing: fragmented deposits > 1L BDT from multiple branches,
    #         >= 5 times in a single day
    # ==================================================================
    def _bb06_smurfing_multibranch(self, txn: dict, history: dict) -> RuleResult:
        amount = float(txn.get("txn_amount", 0))
        frag_cnt = int(history.get("fragmented_cash_deposits_1d", 0))
        is_online_dep = txn.get("txn_type", "") in ("cash_deposit",)
        triggered = (
            is_online_dep
            and amount > self.BB06_min
            and frag_cnt >= self.BB06_count
        )
        return RuleResult(
            rule_id="BB06",
            triggered=triggered,
            severity="high",
            description=(
                f"Multi-branch smurfing: {frag_cnt} fragmented deposits "
                f"> {self.BB06_min/100000:.0f}L BDT today"
            ),
            score_contribution=0.60 if triggered else 0.0,
        )

    # ==================================================================
    # BB07 — Transactions between 10 PM and 6 AM, >= 5 times same day
    # ==================================================================
    def _bb07_suspicious_timing(self, txn: dict, history: dict) -> RuleResult:
        hour = int(txn.get("hour_of_day", 12))
        late_cnt = int(history.get("late_night_txn_count_1d", 0))
        is_late = hour >= self.BB07_start or hour < self.BB07_end
        triggered = is_late and late_cnt >= self.BB07_count
        return RuleResult(
            rule_id="BB07",
            triggered=triggered,
            severity="low",
            description=(
                f"Suspicious timing: {late_cnt} transactions after 22:00/before 06:00 "
                f"today (hour={hour})"
            ),
            score_contribution=0.25 if triggered else 0.0,
        )

    # ==================================================================
    # BB08 — Crypto-like behavior: crypto keyword in transaction description
    # ==================================================================
    def _bb08_crypto_keywords(self, txn: dict, history: dict) -> RuleResult:
        desc = str(txn.get("txn_description", "")).lower()
        narration = str(txn.get("narration", "")).lower()
        text = desc + " " + narration
        hit = next((kw for kw in self.BB08_keywords if kw in text), None)
        triggered = bool(hit) or bool(txn.get("has_crypto_keyword", 0))
        return RuleResult(
            rule_id="BB08",
            triggered=triggered,
            severity="high",
            description=f"Crypto-like behavior detected: keyword='{hit or 'flag set'}'",
            score_contribution=0.55 if triggered else 0.0,
        )

    # ==================================================================
    # BB09 — Early high transactions (account < 30 days old)
    # ==================================================================
    def _bb09_early_high_transaction(self, txn: dict, history: dict) -> RuleResult:
        age = int(txn.get("account_age_days", 9999))
        amount = float(txn.get("txn_amount", 0))
        cumulative = float(history.get("cumulative_total_bdt", 0))
        txn_count = int(history.get("txn_count_30d", 0))
        is_new = age < self.BB09_days
        big_single = amount > self.BB09_single
        big_agg = txn_count >= self.BB09_min_cnt and cumulative >= self.BB09_agg
        triggered = is_new and (big_single or big_agg)
        return RuleResult(
            rule_id="BB09",
            triggered=triggered,
            severity="high",
            description=(
                f"Early high transaction: account {age} days old, "
                f"amount={amount:,.0f} BDT, cumulative={cumulative:,.0f} BDT ({txn_count} txns)"
            ),
            score_contribution=0.60 if triggered else 0.0,
        )

    # ==================================================================
    # BB10 — Cheque bounce: >= 5 bounces in the same account in one day
    # ==================================================================
    def _bb10_cheque_bounce(self, txn: dict, history: dict) -> RuleResult:
        bounces = int(history.get("cheque_bounce_count_1d", 0))
        triggered = bounces >= self.BB10_bounce
        return RuleResult(
            rule_id="BB10",
            triggered=triggered,
            severity="medium",
            description=f"Cheque bounce pattern: {bounces} bounces today (threshold {self.BB10_bounce})",
            score_contribution=0.35 if triggered else 0.0,
        )

    # ==================================================================
    # BB11 — Transaction in frozen / suspended account (CRITICAL)
    # Note: BB says this is systemically blocked, but flag if data shows it.
    # ==================================================================
    def _bb11_frozen_account(self, txn: dict, history: dict) -> RuleResult:
        is_frozen = bool(txn.get("is_frozen", 0)) or bool(history.get("account_frozen", 0))
        return RuleResult(
            rule_id="BB11",
            triggered=is_frozen,
            severity="critical",
            description="Transaction observed in frozen/suspended account — systemic control failure",
            score_contribution=1.0 if is_frozen else 0.0,
        )

    # ==================================================================
    # BB12 — Proprietorship: > 30 txns totalling >= 20 Lakh in one day
    # ==================================================================
    def _bb12_proprietorship_bulk(self, txn: dict, history: dict) -> RuleResult:
        acct_type = txn.get("account_type", "individual")
        is_prop = acct_type == "proprietorship"
        cnt_1d = int(history.get("txn_count_1d", history.get("txn_count_24h", 0)))
        daily_total = float(history.get("daily_total_bdt", 0))
        triggered = is_prop and cnt_1d > self.BB12_count and daily_total >= self.BB12_daily
        return RuleResult(
            rule_id="BB12",
            triggered=triggered,
            severity="high",
            description=(
                f"Proprietorship bulk: {cnt_1d} txns today totalling "
                f"{daily_total:,.0f} BDT (threshold {self.BB12_count}/{self.BB12_daily/100000:.0f}L)"
            ),
            score_contribution=0.55 if triggered else 0.0,
        )

    # ==================================================================
    # BB13a — TP violation: txn > 3× declared monthly TP limit, >= 2×/month
    # ==================================================================
    def _bb13a_tp_violation_monthly(self, txn: dict, history: dict) -> RuleResult:
        amount = float(txn.get("txn_amount", 0))
        tp_limit = float(txn.get("tp_monthly_limit", 0))
        tp_violations_month = int(history.get("tp_violation_count_month", 0))
        triggered = (
            tp_limit > 0
            and amount > self.BB13a_mult * tp_limit
            and tp_violations_month >= self.BB13a_cnt
        )
        return RuleResult(
            rule_id="BB13a",
            triggered=triggered,
            severity="medium",
            description=(
                f"TP violation: {amount:,.0f} BDT > {self.BB13a_mult:.0f}× TP limit "
                f"({tp_limit:,.0f} BDT); {tp_violations_month} violations this month"
            ),
            score_contribution=0.45 if triggered else 0.0,
        )

    # ==================================================================
    # BB13b — Monthly total > 2× TP limit, > 2 times in 3 months
    # ==================================================================
    def _bb13b_tp_violation_quarterly(self, txn: dict, history: dict) -> RuleResult:
        tp_limit = float(txn.get("tp_monthly_limit", 0))
        monthly_total = float(history.get("monthly_total_bdt", 0))
        tp_breach_3m = int(history.get("tp_breach_count_3m", 0))
        triggered = (
            tp_limit > 0
            and monthly_total > self.BB13b_mult * tp_limit
            and tp_breach_3m > self.BB13b_cnt
        )
        return RuleResult(
            rule_id="BB13b",
            triggered=triggered,
            severity="medium",
            description=(
                f"Quarterly TP pattern: monthly total {monthly_total:,.0f} BDT > "
                f"{self.BB13b_mult:.0f}× TP ({tp_limit:,.0f}); "
                f"{tp_breach_3m} breaches in 3 months"
            ),
            score_contribution=0.40 if triggered else 0.0,
        )

    # ==================================================================
    # BB14 — A/c-to-A/c from unrelated parties then immediate withdrawal
    #         > 20 inbound transfers in 5 days, followed by >= 80% withdrawal
    # ==================================================================
    def _bb14_unrelated_a2a_withdrawal(self, txn: dict, history: dict) -> RuleResult:
        sender_cnt = int(history.get("sender_count_5d", 0))
        wpct = float(history.get("withdrawal_pct_5d", 0.0))
        triggered = sender_cnt >= self.BB14_senders and wpct >= self.BB14_wpct
        return RuleResult(
            rule_id="BB14",
            triggered=triggered,
            severity="high",
            description=(
                f"A/c-to-A/c layering: {sender_cnt} unique senders in 5 days, "
                f"{wpct*100:.0f}% subsequently withdrawn"
            ),
            score_contribution=0.55 if triggered else 0.0,
        )

    # ==================================================================
    # BB15 — High-value txn with high ML-risk country
    #         Individuals: > 5L BDT; Non-individuals: > 10L BDT
    # ==================================================================
    def _bb15_high_risk_country(self, txn: dict, history: dict) -> RuleResult:
        amount = float(txn.get("txn_amount", 0))
        cp_risk = float(txn.get("counterparty_country_risk", 0.0))
        acct_type = txn.get("account_type", "individual")
        is_individual = acct_type in ("individual", "student", "housewife", "farmer", "minor", "staff")
        threshold = self.BB15_ind_min if is_individual else self.BB15_nonind_min
        triggered = cp_risk >= self.BB15_risk and amount >= threshold
        return RuleResult(
            rule_id="BB15",
            triggered=triggered,
            severity="high",
            description=(
                f"High-risk country transaction: {txn.get('counterparty_country','?')} "
                f"(risk={cp_risk:.2f}), amount={amount:,.0f} BDT "
                f"(threshold {threshold/100000:.0f}L)"
            ),
            score_contribution=0.60 if triggered else 0.0,
        )

    # ==================================================================
    # BB16 — Frequent low cash deposits/withdrawals <= 1L BDT, > 20 times/30d
    # ==================================================================
    def _bb16_frequent_low_cash(self, txn: dict, history: dict) -> RuleResult:
        amount = float(txn.get("txn_amount", 0))
        is_cash = bool(txn.get("is_cash", 0))
        low_cnt = int(history.get("low_cash_count_30d", 0))
        triggered = is_cash and amount <= self.BB16_max and low_cnt >= self.BB16_cnt
        return RuleResult(
            rule_id="BB16",
            triggered=triggered,
            severity="medium",
            description=(
                f"Frequent low cash: {low_cnt} cash txns <= "
                f"{self.BB16_max/1000:.0f}K BDT in 30 days"
            ),
            score_contribution=0.35 if triggered else 0.0,
        )

    # ==================================================================
    # BB17 — Many-to-one fund transfer: > 20 inbound transfers <= 1L/each in 30d
    # ==================================================================
    def _bb17_many_to_one(self, txn: dict, history: dict) -> RuleResult:
        amount = float(txn.get("txn_amount", 0))
        sender_cnt_30d = int(history.get("sender_count_30d", 0))
        triggered = amount <= self.BB17_max and sender_cnt_30d >= self.BB17_cnt
        return RuleResult(
            rule_id="BB17",
            triggered=triggered,
            severity="medium",
            description=(
                f"Many-to-one: {sender_cnt_30d} unique senders in 30 days, "
                f"each <= {self.BB17_max/1000:.0f}K BDT"
            ),
            score_contribution=0.40 if triggered else 0.0,
        )

    # ==================================================================
    # BB18 — One-to-many fund transfer: > 5 recipients, aggregate >= 5L BDT
    # ==================================================================
    def _bb18_one_to_many(self, txn: dict, history: dict) -> RuleResult:
        acct_type = txn.get("account_type", "individual")
        recip_cnt = int(history.get("recipient_count_1d", 0))
        monthly_total = float(history.get("monthly_total_bdt", 0))
        is_prop = acct_type in ("proprietorship", "corporate")
        threshold = self.BB18_prop if is_prop else self.BB18_ind
        triggered = recip_cnt > self.BB18_recip and monthly_total >= threshold
        return RuleResult(
            rule_id="BB18",
            triggered=triggered,
            severity="high",
            description=(
                f"One-to-many: {recip_cnt} recipients today, "
                f"monthly total {monthly_total:,.0f} BDT (threshold {threshold/100000:.0f}L)"
            ),
            score_contribution=0.50 if triggered else 0.0,
        )

    # ==================================================================
    # BB19 — Small cash deposits (5K-50K BDT) > 5 times in 3 days
    #         followed by ATM withdrawal in different location
    # ==================================================================
    def _bb19_small_cash_atm_location(self, txn: dict, history: dict) -> RuleResult:
        amount = float(txn.get("txn_amount", 0))
        small_cnt_3d = int(history.get("small_cash_count_3d", 0))
        geo_mm = bool(txn.get("geo_mismatch", 0))
        is_atm_w = txn.get("txn_type", "") in ("atm", "cash_withdrawal")
        in_range = self.BB19_min <= amount <= self.BB19_max
        triggered = in_range and small_cnt_3d >= self.BB19_cnt and is_atm_w and geo_mm
        return RuleResult(
            rule_id="BB19",
            triggered=triggered,
            severity="medium",
            description=(
                f"Small cash + ATM mismatch: {small_cnt_3d} deposits "
                f"{self.BB19_min/1000:.0f}K-{self.BB19_max/1000:.0f}K BDT in 3 days, "
                f"ATM withdrawal at different location"
            ),
            score_contribution=0.40 if triggered else 0.0,
        )

    # ==================================================================
    # BB20 — High-value transactions by high-risk customers (> 5 Crore/month)
    # ==================================================================
    def _bb20_high_value_high_risk_customer(self, txn: dict, history: dict) -> RuleResult:
        monthly_total = float(history.get("monthly_total_bdt", 0))
        crs = float(txn.get("crs_score", 0.0))
        is_pep = bool(txn.get("is_pep", 0))
        triggered = monthly_total >= self.BB20_monthly and (crs >= 0.7 or is_pep)
        return RuleResult(
            rule_id="BB20",
            triggered=triggered,
            severity="high",
            description=(
                f"High-value by risky customer: monthly total {monthly_total:,.0f} BDT, "
                f"CRS={crs:.2f}, PEP={is_pep}"
            ),
            score_contribution=0.55 if triggered else 0.0,
        )

    # ==================================================================
    # BB21 — High-value cash by dealer in precious metal/stone/high-value goods
    # ==================================================================
    def _bb21_precious_metal_cash(self, txn: dict, history: dict) -> RuleResult:
        amount = float(txn.get("txn_amount", 0))
        is_cash = bool(txn.get("is_cash", 0))
        is_dealer = bool(txn.get("is_precious_metal_dealer", 0))
        triggered = is_dealer and is_cash and amount >= self.BB21_cash_min
        return RuleResult(
            rule_id="BB21",
            triggered=triggered,
            severity="medium",
            description=(
                f"Precious metal cash: {amount:,.0f} BDT cash by dealer "
                f"(threshold {self.BB21_cash_min/100000:.0f}L BDT)"
            ),
            score_contribution=0.45 if triggered else 0.0,
        )

    # ==================================================================
    # BB22 — High-value txns in products/services with high ML risk
    # ==================================================================
    def _bb22_high_ml_risk_product(self, txn: dict, history: dict) -> RuleResult:
        amount = float(txn.get("txn_amount", 0))
        prod_risk = float(txn.get("product_risk_level", 0.0))
        acct_type = txn.get("account_type", "individual")
        is_ind = acct_type in ("individual", "student", "housewife", "farmer", "minor", "staff")
        threshold = self.BB22_ind_min if is_ind else self.BB22_nonind_min
        triggered = prod_risk >= self.BB22_prod_risk and amount >= threshold
        return RuleResult(
            rule_id="BB22",
            triggered=triggered,
            severity="medium",
            description=(
                f"High-ML-risk product: product_risk={prod_risk:.2f}, "
                f"amount={amount:,.0f} BDT (threshold {threshold/100000:.0f}L)"
            ),
            score_contribution=0.40 if triggered else 0.0,
        )

    # ==================================================================
    # BB23 — High-value activity in housewife/student/farmer/minor accounts
    #         > 5 Lakh BDT per month (non term deposit)
    # ==================================================================
    def _bb23_vulnerable_account(self, txn: dict, history: dict) -> RuleResult:
        acct_type = txn.get("account_type", "individual")
        monthly_total = float(history.get("monthly_total_bdt", 0))
        triggered = acct_type in self.BB23_types and monthly_total >= self.BB23_monthly
        return RuleResult(
            rule_id="BB23",
            triggered=triggered,
            severity="medium",
            description=(
                f"Vulnerable account high value: type={acct_type}, "
                f"monthly total {monthly_total:,.0f} BDT "
                f"(threshold {self.BB23_monthly/100000:.0f}L BDT)"
            ),
            score_contribution=0.45 if triggered else 0.0,
        )

    # ==================================================================
    # BB24 — High-value cash withdrawals or deposits in a month > 1 Crore BDT
    # ==================================================================
    def _bb24_high_cash_volume_month(self, txn: dict, history: dict) -> RuleResult:
        is_cash = bool(txn.get("is_cash", 0))
        monthly_cash = float(history.get("monthly_cash_total", 0))
        triggered = is_cash and monthly_cash >= self.BB24_monthly_cash
        return RuleResult(
            rule_id="BB24",
            triggered=triggered,
            severity="medium",
            description=(
                f"High monthly cash volume: {monthly_cash:,.0f} BDT "
                f"(threshold {self.BB24_monthly_cash/10000000:.0f} Crore BDT)"
            ),
            score_contribution=0.40 if triggered else 0.0,
        )

    # ==================================================================
    # BB25 — High-value cash deposits in staff accounts >= 5 Lakh in 30 days
    # ==================================================================
    def _bb25_staff_account_cash(self, txn: dict, history: dict) -> RuleResult:
        acct_type = txn.get("account_type", "individual")
        is_staff = bool(txn.get("is_staff_account", 0)) or acct_type == "staff"
        cash_30d = float(history.get("cash_deposit_30d", 0))
        triggered = is_staff and cash_30d >= self.BB25_cash_30d
        return RuleResult(
            rule_id="BB25",
            triggered=triggered,
            severity="low",
            description=(
                f"Staff account cash: {cash_30d:,.0f} BDT cash deposits in 30 days "
                f"(threshold {self.BB25_cash_30d/100000:.0f}L BDT)"
            ),
            score_contribution=0.30 if triggered else 0.0,
        )

    # ==================================================================
    # BB26 — High-value pay order parked >= 6 months or >= 3 unexecuted POs
    # ==================================================================
    def _bb26_pay_order_anomaly(self, txn: dict, history: dict) -> RuleResult:
        is_po = bool(txn.get("is_pay_order", 0))
        po_amount = float(txn.get("po_amount", txn.get("txn_amount", 0)))
        annual_to = float(txn.get("annual_turnover", 0))
        po_age = int(txn.get("po_age_days", 0))
        parked_cnt = int(history.get("parked_po_count", 0))
        pct_trigger = annual_to > 0 and (po_amount / annual_to) >= self.BB26_pct
        parked_trigger = po_age >= self.BB26_days or parked_cnt >= self.BB26_cnt
        triggered = is_po and pct_trigger and parked_trigger
        return RuleResult(
            rule_id="BB26",
            triggered=triggered,
            severity="medium",
            description=(
                f"Pay order anomaly: {po_amount:,.0f} BDT "
                f"({po_amount/annual_to*100:.0f}% of turnover, " if annual_to > 0 else "(no turnover data, "
                f"parked {po_age} days, {parked_cnt} unexecuted POs"
            ),
            score_contribution=0.40 if triggered else 0.0,
        )

    # ==================================================================
    # BB27 — Customer changes static data (address/mobile) >= 3 times in 2 months
    # ==================================================================
    def _bb27_static_data_changes(self, txn: dict, history: dict) -> RuleResult:
        changes = int(history.get("static_data_changes_2m", 0))
        triggered = changes >= self.BB27_cnt
        return RuleResult(
            rule_id="BB27",
            triggered=triggered,
            severity="low",
            description=f"Frequent static data changes: {changes} times in 2 months (threshold {self.BB27_cnt})",
            score_contribution=0.20 if triggered else 0.0,
        )

    # ==================================================================
    # BB28 — High-value txn in dormant account (within 30 days of reactivation)
    #         > 5 Lakh (individual) / > 10 Lakh (proprietorship)
    # ==================================================================
    def _bb28_dormant_account(self, txn: dict, history: dict) -> RuleResult:
        amount = float(txn.get("txn_amount", 0))
        is_dormant = bool(txn.get("is_dormant", 0)) or bool(history.get("was_dormant", 0))
        acct_type = txn.get("account_type", "individual")
        is_prop = acct_type in ("proprietorship", "corporate")
        threshold = self.BB28_prop_min if is_prop else self.BB28_ind_min
        triggered = is_dormant and amount >= threshold
        return RuleResult(
            rule_id="BB28",
            triggered=triggered,
            severity="high",
            description=(
                f"Dormant account high value: {amount:,.0f} BDT in dormant account "
                f"(threshold {threshold/100000:.0f}L BDT)"
            ),
            score_contribution=0.55 if triggered else 0.0,
        )

    # ==================================================================
    # BB29 — Round-tripping / circular transactions (CRITICAL)
    #         Money goes out and returns in similar amounts within short window
    # ==================================================================
    def _bb29_round_tripping(self, txn: dict, history: dict) -> RuleResult:
        cycle = int(txn.get("cycle_flag", 0)) or int(history.get("cycle_flag", 0))
        amt_return_ratio = float(history.get("amount_return_ratio", 0.0))
        triggered = bool(cycle) or amt_return_ratio >= (1.0 - self.BB29_tol)
        return RuleResult(
            rule_id="BB29",
            triggered=triggered,
            severity="critical",
            description=(
                f"Round-tripping / circular funds: cycle_flag={cycle}, "
                f"amount_return_ratio={amt_return_ratio:.2f} "
                f"(tolerance {self.BB29_tol*100:.0f}%)"
            ),
            score_contribution=0.90 if triggered else 0.0,
        )
