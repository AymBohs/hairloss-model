"""Monitoring job: every INTERVAL_SECONDS, compare the latest predictions with the training data.

Each run:
  1. reads the WINDOW_SIZE most recent rows from the `predictions` table
  2. computes drift (Evidently) and, on rows with a true_class, accuracy and macro-F1
  3. writes one row per metric into `evidently_metrics` (Grafana reads it from there)
  4. if dataset drift is detected, triggers retraining (at most once per cooldown)

Run once for a quick check:  python monitor.py --once
"""
import argparse
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import psycopg2
from drift import compute_drift, compute_performance, load_reference

DATA_PATH = os.getenv(
    "DATA_PATH",
    str(Path(__file__).resolve().parent.parent.parent / "hair_health_dataset.csv"),
)
WINDOW_SIZE = int(os.getenv("WINDOW_SIZE", "200"))  # how many recent predictions to compare
# Wait for a full window: with fewer rows, sampling noise alone pushes the drift share over the
# threshold (normal traffic measured: ~0.38 at 50 rows, ~0.21 at 100, ~0.10 at 200)
MIN_ROWS = int(os.getenv("MIN_ROWS", str(WINDOW_SIZE)))
INTERVAL_SECONDS = int(os.getenv("INTERVAL_SECONDS", "60"))
DRIFT_THRESHOLD = float(os.getenv("DRIFT_THRESHOLD", "0.25"))  # share of drifted columns
RETRAIN_COOLDOWN_SECONDS = int(os.getenv("RETRAIN_COOLDOWN_SECONDS", "3600"))

SELECT_SQL = """
    SELECT ts, features, predicted_class, true_class
    FROM predictions
    ORDER BY ts DESC
    LIMIT %s
"""
INSERT_SQL = """
    INSERT INTO evidently_metrics (window_start, window_end, metric, value)
    VALUES (%s, %s, %s, %s)
"""


def connect():
    return psycopg2.connect(
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=os.getenv("POSTGRES_PORT", "5432"),
        user=os.getenv("POSTGRES_USER", "hairloss"),
        password=os.getenv("POSTGRES_PASSWORD", ""),
        dbname=os.getenv("POSTGRES_DB", "hairloss"),
        connect_timeout=5,
    )


def fetch_window(conn, size):
    """Latest `size` predictions as a DataFrame (psycopg2 turns JSONB into Python dicts)."""
    with conn.cursor() as cur:
        cur.execute(SELECT_SQL, (size,))
        rows = cur.fetchall()
    return pd.DataFrame(rows, columns=["ts", "features", "predicted_class", "true_class"])


def compute_metrics(reference_df, window):
    """All metrics for one window, as {metric name: value}."""
    current_df = pd.DataFrame(window["features"].tolist())  # one column per input field
    metrics = {"window_rows": float(len(window))}
    metrics.update(compute_drift(reference_df, current_df, DRIFT_THRESHOLD))
    labelled = window.dropna(subset=["true_class"])
    if len(labelled):  # only simulator traffic carries a true_class
        metrics["labelled_rows"] = float(len(labelled))
        metrics.update(compute_performance(labelled["true_class"], labelled["predicted_class"]))
    return metrics


def write_metrics(conn, window_start, window_end, metrics):
    # `with conn` commits all rows together, or none if one fails
    with conn, conn.cursor() as cur:
        cur.executemany(INSERT_SQL, [(window_start, window_end, name, value) for name, value in metrics.items()])


def trigger_retraining():
    # TODO: call the training flow once we agree how (Prefect deployment or direct call)
    print("[monitor] drift above threshold, would trigger retraining", flush=True)


def run_once(reference_df, state):
    """One monitoring run. `state` remembers things between runs (last window, last retrain)."""
    conn = connect()
    try:
        window = fetch_window(conn, WINDOW_SIZE)
        if len(window) < MIN_ROWS:
            print(f"[monitor] only {len(window)} predictions (need {MIN_ROWS}), skipping", flush=True)
            return
        window_start, window_end = window["ts"].min(), window["ts"].max()
        if window_end == state.get("last_window_end"):
            print("[monitor] no new predictions since last run, skipping", flush=True)
            return

        metrics = compute_metrics(reference_df, window)
        write_metrics(conn, window_start, window_end, metrics)
        state["last_window_end"] = window_end
        print(f"[monitor] {window_end:%Y-%m-%d %H:%M:%S} " + ", ".join(f"{k}={v:.3f}" for k, v in metrics.items()),
              flush=True)
    finally:
        conn.close()

    if metrics["dataset_drift"]:
        now = time.time()
        if now - state.get("last_retrain", 0) >= RETRAIN_COOLDOWN_SECONDS:
            state["last_retrain"] = now
            trigger_retraining()
        else:
            wait = RETRAIN_COOLDOWN_SECONDS - (now - state["last_retrain"])
            print(f"[monitor] drift detected, retraining on cooldown for {wait:.0f}s more", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Evidently drift monitor")
    parser.add_argument("--once", action="store_true", help="run a single check and exit")
    args = parser.parse_args()

    reference_df = load_reference(DATA_PATH)
    print(f"[monitor] reference: {len(reference_df)} training rows; window {WINDOW_SIZE}, "
          f"threshold {DRIFT_THRESHOLD}, every {INTERVAL_SECONDS}s", flush=True)
    state = {}
    while True:
        try:
            run_once(reference_df, state)
        except Exception as exc:  # a database hiccup must not stop the monitor for good
            print(f"[monitor] run failed at {datetime.now(timezone.utc):%H:%M:%S}: "
                  f"{type(exc).__name__}: {exc}", flush=True)
        if args.once:
            break
        time.sleep(INTERVAL_SECONDS)


if __name__ == "__main__":
    main()
