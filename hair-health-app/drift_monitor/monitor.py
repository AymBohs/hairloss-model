"""Compare recent predictions with the training split and persist monitoring metrics."""
from __future__ import annotations

import json
import logging
import os
import time
from datetime import timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import psycopg2
from evidently import Report
from evidently.presets import DataDriftPreset
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(message)s",
)
LOG = logging.getLogger("drift-monitor")
DATA_PATH = Path(os.getenv("DATA_PATH", "/data/hair_health_dataset.csv"))
TARGET = "hair_loss_class"
DROP = ["hair_health_score", "record_id", "age_of_onset_years"]
CLASSES = ["No_Hair_Loss", "Mild", "Moderate", "Severe"]
WINDOW_SIZE = int(os.getenv("WINDOW_SIZE", "200"))
POLL_SECONDS = int(os.getenv("POLL_SECONDS", "60"))
RETRAIN_COOLDOWN = timedelta(hours=1)


def db_connect():
    return psycopg2.connect(
        host=os.getenv("POSTGRES_HOST", "postgres"),
        port=os.getenv("POSTGRES_PORT", "5432"),
        user=os.getenv("POSTGRES_USER", "hairloss"),
        password=os.getenv("POSTGRES_PASSWORD", ""),
        dbname=os.getenv("POSTGRES_DB", "hairloss"),
        connect_timeout=5,
    )


def load_reference() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH).drop(columns=DROP)
    X = df.drop(columns=TARGET)
    y = df[TARGET]
    reference, _, _, _ = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    return reference.reset_index(drop=True)


def latest_predictions() -> list[tuple[Any, ...]]:
    with db_connect() as conn, conn.cursor() as cur:
        cur.execute(
            """SELECT ts, features, predicted_class, true_class
               FROM predictions ORDER BY ts DESC, id DESC LIMIT %s""",
            (WINDOW_SIZE,),
        )
        rows = cur.fetchall()
    return list(reversed(rows))


def drift_summary(report_result: dict[str, Any]) -> tuple[float, int, bool]:
    """Read the aggregate DriftedColumnsCount metric emitted by Evidently 0.7.x."""
    for metric in report_result.get("metrics", []):
        name = str(metric.get("metric_name", metric.get("metric_id", "")))
        if "DriftedColumnsCount" not in name:
            continue
        value = metric.get("value", metric.get("result", {}))
        if not isinstance(value, dict):
            break
        share = value.get("share", value.get("share_of_drifted_columns"))
        count = value.get("count", value.get("number_of_drifted_columns"))
        if share is None or count is None:
            break
        threshold = float(metric.get("config", {}).get("drift_share", 0.5))
        return float(share), int(count), float(share) >= threshold
    names = [m.get("metric_name", m.get("metric_id", "unknown")) for m in report_result.get("metrics", [])]
    raise ValueError(f"Evidently report lacks DriftedColumnsCount (returned metrics: {names})")


def compute_metrics(rows: list[tuple[Any, ...]], reference: pd.DataFrame) -> tuple[dict[str, float], Any, Any]:
    current = pd.DataFrame([r[1] if isinstance(r[1], dict) else json.loads(r[1]) for r in rows])
    # Keep the exact training feature columns/order, even if older rows have extras.
    current = current.reindex(columns=reference.columns)
    snapshot = Report([DataDriftPreset()]).run(current, reference)
    result = snapshot.dict()
    share, count, dataset_drift = drift_summary(result)

    labelled = [(row[2], row[3]) for row in rows if row[3] is not None]
    metrics = {
        "share_of_drifted_columns": float(share),
        "drifted_columns_count": float(count),
        "dataset_drift": float(bool(dataset_drift)),
        "window_rows": float(len(rows)),
        "labelled_rows": float(len(labelled)),
    }
    if labelled:
        actual, predicted = zip(*labelled)
        metrics["accuracy"] = float(accuracy_score(actual, predicted))
        metrics["macro_f1"] = float(f1_score(actual, predicted, labels=CLASSES, average="macro", zero_division=0))
    else:
        metrics["accuracy"] = float("nan")
        metrics["macro_f1"] = float("nan")
    return metrics, rows[0][0], rows[-1][0]


def persist_metrics(metrics: dict[str, float], window_start: Any, window_end: Any) -> None:
    with db_connect() as conn, conn.cursor() as cur:
        cur.executemany(
            """INSERT INTO evidently_metrics (window_start, window_end, metric, value)
               VALUES (%s, %s, %s, %s)""",
            [(window_start, window_end, name, value) for name, value in metrics.items()],
        )


def retrain_trigger_due(
    dataset_drift: float,
    last_trigger: float | None,
    now: float,
) -> bool:
    return dataset_drift == 1 and (
        last_trigger is None
        or now - last_trigger >= RETRAIN_COOLDOWN.total_seconds()
    )


def run_monitor() -> None:
    reference = load_reference()
    LOG.info("Loaded %d training-reference rows and %d feature columns", len(reference), len(reference.columns))
    last_retrain_trigger: float | None = None
    while True:
        try:
            rows = latest_predictions()
            if len(rows) < WINDOW_SIZE:
                LOG.info("Waiting for %d predictions (currently have %d)", WINDOW_SIZE, len(rows))
            else:
                metrics, start, end = compute_metrics(rows, reference)
                persist_metrics(metrics, start, end)
                LOG.info("Stored monitoring metrics: %s", metrics)
                now = time.monotonic()
                if retrain_trigger_due(
                    metrics["dataset_drift"], last_retrain_trigger, now
                ):
                    LOG.warning(
                        "Dataset drift detected; would trigger retraining "
                        "(cooldown: 1 hour; training is not wired yet)"
                    )
                    last_retrain_trigger = now
        except Exception:
            LOG.exception("Monitoring cycle failed; will retry in %s seconds", POLL_SECONDS)
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    run_monitor()
