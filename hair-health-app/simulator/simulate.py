"""Traffic simulator for the hair-loss model API.

Replays rows from the held-out TEST split (rows the model never trained on)
against POST /predict, together with each row's real label (true_class) and
whether drift is on (drift_run). With --drift, it shifts some features so the
inputs and predictions change visibly on the monitoring dashboard.

Examples:
    python simulate.py --n 200 --rate 5
    python simulate.py --n 200 --rate 5 --drift
"""
import argparse
import json
import os
import random
import time
from collections import Counter
from pathlib import Path

import pandas as pd
import requests
from sklearn.model_selection import train_test_split

# These must match train_insy684.py so we rebuild exactly the same test split
TARGET = "hair_loss_class"
DROP = ["hair_health_score", "record_id", "age_of_onset_years"]
CLASSES = ["No_Hair_Loss", "Mild", "Moderate", "Severe"]

# In Docker, DATA_PATH points to the mounted CSV; locally we use the repo root copy
DEFAULT_DATA = os.getenv(
    "DATA_PATH",
    str(Path(__file__).resolve().parent.parent.parent / "hair_health_dataset.csv"),
)


def load_test_rows(path):
    """Return the 20% test split as a list of (features dict, true label)."""
    df = pd.read_csv(path).drop(columns=DROP)
    X = df.drop(columns=TARGET)
    y = df[TARGET].map({c: i for i, c in enumerate(CLASSES)})
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    # to_json + json.loads turns numpy numbers into plain Python numbers for requests
    records = json.loads(X_test.to_json(orient="records"))
    labels = [CLASSES[i] for i in y_test]
    return list(zip(records, labels))


def apply_drift(features, rng):
    """Shift a row so it looks like a different population: older, more stressed, with a
    less healthy lifestyle. 11 of the 34 columns change, so drift stands out clearly above
    the sampling noise of a 200-row monitoring window (Evidently drift share ~0.32-0.41
    drifted vs ~0.06-0.15 normal)."""
    drifted = dict(features)
    if features["age"] is not None:  # skip rows with a missing age instead of crashing
        drifted["age"] = features["age"] + 15
    if rng.random() < 0.8:
        drifted["family_history"] = "Yes"
    drifted["stress_level"] = "High"
    # Less healthy lifestyle; max/min keep each value inside the range seen in the dataset
    drifted["sleep_hours"] = max(3.0, round(features["sleep_hours"] - 2, 1))
    drifted["exercise_frequency_per_week"] = max(0, features["exercise_frequency_per_week"] - 2)
    drifted["water_intake_liters"] = max(0.5, round(features["water_intake_liters"] - 0.8, 1))
    drifted["bmi"] = min(40.0, round(features["bmi"] + 4, 1))
    if rng.random() < 0.6:
        drifted["smoking_status"] = "Current"
    if rng.random() < 0.6:
        drifted["alcohol_consumption"] = "Regular"
    drifted["environmental_exposure"] = "High"
    drifted["heat_styling_frequency"] = rng.choice(["Frequent", "Daily"])
    return drifted


def main():
    parser = argparse.ArgumentParser(description="Send held-out rows to the model API.")
    parser.add_argument("--url", default=os.getenv("API_URL", "http://localhost:8000/predict"))
    parser.add_argument("--data", default=DEFAULT_DATA, help="path to the CSV")
    parser.add_argument("--n", type=int, default=100, help="number of requests")
    parser.add_argument("--rate", type=float, default=5.0, help="requests per second")
    parser.add_argument("--drift", action="store_true", help="shift features before sending")
    parser.add_argument("--seed", type=int, default=0, help="random seed, for repeatable runs")
    args = parser.parse_args()
    if args.rate <= 0:
        parser.error("--rate must be greater than 0")

    rng = random.Random(args.seed)
    rows = load_test_rows(args.data)
    print(f"Loaded {len(rows)} test rows. Sending {args.n} requests to {args.url} "
          f"at {args.rate}/s, drift={'on' if args.drift else 'off'}")

    predicted = Counter()
    matched = 0
    errors = 0
    for i in range(args.n):
        start = time.monotonic()
        features, true_label = rng.choice(rows)
        if args.drift:
            features = apply_drift(features, rng)
        # true_class and drift_run are stored with the prediction in Postgres, so monitoring
        # can measure accuracy and tell drifted traffic apart from normal traffic.
        payload = {"features": features, "true_class": true_label, "drift_run": args.drift}
        try:
            resp = requests.post(args.url, json=payload, timeout=10)
            resp.raise_for_status()
            label = resp.json()["label"]
            predicted[label] += 1
            matched += label == true_label
        except (requests.RequestException, KeyError, ValueError) as exc:
            # A bad response is counted as an error instead of stopping the whole run
            errors += 1
            print(f"Request {i + 1} failed: {exc}")
        # Sleep only for what is left of this request's time slot, so the real rate matches --rate
        elapsed = time.monotonic() - start
        time.sleep(max(0, 1 / args.rate - elapsed))

    print("\nPredicted classes:")
    for label in CLASSES:
        print(f"  {label:<13} {predicted[label]}")
    ok = args.n - errors
    if ok and not args.drift:
        print(f"Matched true label: {matched}/{ok} ({matched / ok:.0%})")
    elif ok:
        print("Matched true label: skipped (drifted rows no longer match their original labels)")
    print(f"Errors: {errors}")


if __name__ == "__main__":
    main()