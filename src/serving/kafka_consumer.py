"""
Stage 8 — Kafka consumer.
Polls bank.transactions topic; calls score_transaction() per message;
writes result to PostgreSQL trs_scores table.
Alert deduplication: MEDIUM+ score -> new case OR appended to open case.
"""
import json
import time
from datetime import datetime
from typing import Any
from loguru import logger

try:
    from kafka import KafkaConsumer
    from kafka.errors import KafkaError
    KAFKA_AVAILABLE = True
except ImportError:
    KAFKA_AVAILABLE = False
    logger.warning("kafka-python not installed. Install with: pip install kafka-python")

try:
    import psycopg2
    import psycopg2.extras
    PG_AVAILABLE = True
except ImportError:
    PG_AVAILABLE = False
    logger.warning("psycopg2 not installed. Install with: pip install psycopg2-binary")

from src.serving.score_transaction import TransactionScorer
from src.ensemble.scorer import EnsembleScorer


CREATE_TABLES_SQL = """
CREATE TABLE IF NOT EXISTS trs_scores (
    id SERIAL PRIMARY KEY,
    transaction_id TEXT NOT NULL,
    customer_id TEXT NOT NULL,
    trs_score FLOAT NOT NULL,
    band TEXT NOT NULL,
    xgb_score FLOAT,
    ae_score FLOAT,
    rule_score FLOAT,
    rules_triggered TEXT[],
    shap_explanation JSONB,
    critical_override BOOLEAN,
    elapsed_ms FLOAT,
    nationality TEXT,
    scored_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS aml_cases (
    id SERIAL PRIMARY KEY,
    customer_id TEXT NOT NULL,
    case_score FLOAT,
    band TEXT,
    status TEXT DEFAULT 'open',
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS case_transactions (
    case_id INT REFERENCES aml_cases(id),
    score_id INT REFERENCES trs_scores(id),
    PRIMARY KEY (case_id, score_id)
);

CREATE TABLE IF NOT EXISTS officer_feedback (
    id SERIAL PRIMARY KEY,
    case_id INT REFERENCES aml_cases(id),
    officer_id TEXT,
    outcome TEXT CHECK (outcome IN ('true_positive', 'false_positive', 'sar_filed')),
    notes TEXT,
    submitted_at TIMESTAMPTZ DEFAULT NOW()
);

-- CREATE TABLE IF NOT EXISTS is a no-op on an existing table, so for
-- deployments created before the nationality column existed:
ALTER TABLE trs_scores ADD COLUMN IF NOT EXISTS nationality TEXT;
"""


class TRSKafkaConsumer:
    def __init__(self, cfg: dict, scorer: TransactionScorer):
        self.cfg = cfg
        self.scorer = scorer
        self._conn = None
        self._consumer = None

    def _init_db(self) -> None:
        if not PG_AVAILABLE:
            logger.warning("PostgreSQL not available — skipping DB init")
            return
        try:
            self._conn = psycopg2.connect(self.cfg["serving"]["postgres_url"])
            with self._conn.cursor() as cur:
                cur.execute(CREATE_TABLES_SQL)
            self._conn.commit()
            logger.info("PostgreSQL tables verified")
        except Exception as e:
            logger.error(f"PostgreSQL connection failed: {e}")
            self._conn = None

    def _init_kafka(self) -> None:
        if not KAFKA_AVAILABLE:
            raise ImportError("kafka-python required. pip install kafka-python")
        self._consumer = KafkaConsumer(
            self.cfg["serving"]["kafka_topic"],
            bootstrap_servers=self.cfg["serving"]["kafka_bootstrap"],
            group_id=self.cfg["serving"]["kafka_group"],
            auto_offset_reset="latest",
            enable_auto_commit=True,
            value_deserializer=lambda m: json.loads(m.decode("utf-8")),
            consumer_timeout_ms=5000,
        )
        logger.info(f"Kafka consumer subscribed to {self.cfg['serving']['kafka_topic']}")

    def _write_score(self, txn_id: str, cust_id: str, result, nationality: str | None = None) -> int | None:
        if self._conn is None:
            return None
        try:
            with self._conn.cursor() as cur:
                cur.execute(
                    """INSERT INTO trs_scores
                       (transaction_id, customer_id, trs_score, band, xgb_score, ae_score,
                        rule_score, rules_triggered, shap_explanation, critical_override, elapsed_ms,
                        nationality)
                       VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id""",
                    (txn_id, cust_id, result.trs_score, result.band,
                     result.xgb_score, result.ae_score, result.rule_score,
                     result.rules_triggered,
                     json.dumps(result.shap_explanation),
                     result.critical_override, result.elapsed_ms, nationality)
                )
                score_id = cur.fetchone()[0]
            self._conn.commit()
            return score_id
        except Exception as e:
            logger.error(f"DB write error: {e}")
            self._conn.rollback()
            return None

    def _handle_case_dedup(self, cust_id: str, result, score_id: int | None) -> None:
        """MEDIUM+ score: create new case or append to existing open case."""
        if not EnsembleScorer.should_create_case(result.band) or self._conn is None or score_id is None:
            return
        try:
            with self._conn.cursor() as cur:
                cur.execute(
                    "SELECT id FROM aml_cases WHERE customer_id=%s AND status='open' ORDER BY created_at DESC LIMIT 1",
                    (cust_id,)
                )
                row = cur.fetchone()
                if row:
                    case_id = row[0]
                    cur.execute("INSERT INTO case_transactions VALUES (%s, %s) ON CONFLICT DO NOTHING",
                                (case_id, score_id))
                    # update case score (90th percentile approximation: just take max for simplicity)
                    cur.execute(
                        "UPDATE aml_cases SET case_score=GREATEST(case_score, %s), updated_at=NOW() WHERE id=%s",
                        (result.trs_score, case_id)
                    )
                else:
                    cur.execute(
                        "INSERT INTO aml_cases (customer_id, case_score, band) VALUES (%s,%s,%s) RETURNING id",
                        (cust_id, result.trs_score, result.band)
                    )
                    case_id = cur.fetchone()[0]
                    cur.execute("INSERT INTO case_transactions VALUES (%s, %s)", (case_id, score_id))
            self._conn.commit()
        except Exception as e:
            logger.error(f"Case dedup error: {e}")
            self._conn.rollback()

    def run(self) -> None:
        self._init_db()
        self._init_kafka()
        logger.info("TRS Kafka consumer started")
        n_processed = 0
        try:
            for message in self._consumer:
                txn = message.value
                result = self.scorer.score_transaction(txn)
                score_id = self._write_score(
                    txn.get("transaction_id", ""), txn.get("customer_id", ""), result,
                    txn.get("nationality"),
                )
                self._handle_case_dedup(txn.get("customer_id", ""), result, score_id)
                n_processed += 1
                if n_processed % 1000 == 0:
                    logger.info(f"Processed {n_processed:,} transactions")
        except KeyboardInterrupt:
            logger.info("Consumer stopped by user")
        finally:
            if self._consumer:
                self._consumer.close()
            if self._conn:
                self._conn.close()
