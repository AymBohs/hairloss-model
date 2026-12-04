"""Write each prediction to the Postgres `predictions` table (see db/init.sql).

Logging is best effort: if the database is not configured or not reachable, the
error is printed and the API still returns the prediction.
"""
from __future__ import annotations

import json
import os
from typing import Any

import psycopg2

INSERT_SQL = """
    INSERT INTO predictions (features, predicted_class, probabilities, true_class, drift_run, latency_ms)
    VALUES (%s, %s, %s, %s, %s, %s)
"""


def log_prediction(
    features: dict[str, Any],
    predicted_class: str,
    latency_ms: float,
    probabilities: dict[str, float] | None = None,
    true_class: str | None = None,
    drift_run: bool = False,
) -> bool:
    """Insert one row into `predictions`. Returns True if the row was written."""
    host = os.getenv("POSTGRES_HOST")
    if not host:
        return False  # no database configured (e.g. unit tests): skip logging
    conn = None
    try:
        # One short-lived connection per prediction: simple, and fast enough for our traffic.
        # connect_timeout keeps a down database from stalling the prediction for long.
        conn = psycopg2.connect(
            host=host,
            port=os.getenv("POSTGRES_PORT", "5432"),
            user=os.getenv("POSTGRES_USER", "hairloss"),
            password=os.getenv("POSTGRES_PASSWORD", ""),
            dbname=os.getenv("POSTGRES_DB", "hairloss"),
            connect_timeout=2,
        )
        # `with conn` commits the insert if it succeeds and rolls it back if it fails.
        with conn, conn.cursor() as cur:
            # %s placeholders let psycopg2 escape the values (no SQL injection).
            cur.execute(
                INSERT_SQL,
                (
                    json.dumps(features),
                    predicted_class,
                    json.dumps(probabilities) if probabilities is not None else None,
                    true_class,
                    drift_run,
                    latency_ms,
                ),
            )
        return True
    except Exception as exc:  # any DB problem must not break the prediction
        print(f"[db] could not log prediction: {type(exc).__name__}: {exc}", flush=True)
        return False
    finally:
        if conn is not None:
            conn.close()  # `with conn` does not close the connection, so close it here
