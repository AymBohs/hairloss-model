# Hair Health Classifier: API and Frontend

This project serves the registered INSY 684 hair-loss classifier through a FastAPI service and a separate Flask frontend. The API expects the raw feature values used in training and returns class IDs as `0 = No_Hair_Loss`, `1 = Mild`, `2 = Moderate`, and `3 = Severe`.

The API loads the registered MLflow model first and falls back to the local joblib artifact if the registry cannot be reached. The input form is built from the loaded model's raw input signature, and the trained preprocessing pipeline performs encoding. The page is a project demonstration using a synthetic dataset and is not a medical diagnosis.

## Request path

```mermaid
flowchart LR
  U[User] -->|profile form| F[Flask frontend]
  F -->|POST /predict: raw feature values| A[FastAPI model API]
  A -->|registry first, local joblib fallback| M[MLflow Model Registry]
  A -->|logs every prediction| P[(PostgreSQL)]
  A -->|class ID and label| F
  F -->|readable result| U
  D[Drift monitor: Evidently] -->|reads latest 200 predictions| P
  D -->|writes drift and accuracy metrics| P
```

## Start locally

The trained artifact is deliberately not committed. The API first loads `models:/hair-loss-classifier/1` from the configured MLflow registry. If the registry is unavailable, place the generated `model.joblib` in `model/model.joblib` for local fallback. Then create your local `.env` (it is gitignored; you may change the placeholder password) and start the stack:

```sh
cp .env.example .env          # PowerShell: Copy-Item .env.example .env
docker compose up --build
```

Without `.env`, compose stops with `Set POSTGRES_PASSWORD in .env`.

Open <http://localhost:8080>. The API is available at <http://localhost:8000>; interactive API docs are at <http://localhost:8000/docs>.

Alternatively, if the artifact is not mounted, configure `MLFLOW_TRACKING_URI` and `MLFLOW_MODEL_URI` in an untracked `.env` file and make the MLflow registry reachable from the API container. The defaults target MLflow on the host at port 5000 and model `models:/hair-loss-classifier/1`.

Stop the services with `docker compose down`. Stored predictions survive this; `docker compose down -v` also deletes the database volume.

## Components

- `api/`: validates raw fields, loads the registered MLflow model (with local joblib fallback), predicts, maps output IDs to readable labels, and logs each prediction to PostgreSQL (`api/db.py`).
- `frontend/`: renders the input form and calls the API over the Compose network.
- `db/init.sql`: creates the `predictions` and `evidently_metrics` tables the first time PostgreSQL starts.
- `drift_monitor/`: every minute, compares recent predictions with the training data using Evidently and stores the results in `evidently_metrics` (see Drift monitoring below).
- `docker-compose.yml`: starts the API, frontend, PostgreSQL and drift monitor as separate containers.

## Prediction log (PostgreSQL)

Every successful `POST /predict` adds a row to the `predictions` table: the input features (JSON), the predicted class, the latency, and, when the simulator sends them, the true class and whether it was a drift run. Logging is best effort: if the database is down, the API still returns the prediction and prints `[db] could not log prediction` in its log. To look at the data:

```sh
docker compose exec postgres psql -U hairloss -d hairloss -c "SELECT id, ts, predicted_class, true_class, drift_run FROM predictions ORDER BY id DESC LIMIT 10;"
```

The drift monitor writes its results to `evidently_metrics`, described below.

## Drift monitoring (Evidently)

The `drift-monitor` service (`drift_monitor/monitor.py`, evidently 0.7.23) starts with `docker compose up`. Every `INTERVAL_SECONDS` it:

1. reads the latest `WINDOW_SIZE` rows of `predictions`;
2. compares their input features with the reference data (the 80% training split of `hair_health_dataset.csv`, same split as training) using Evidently's `DataDriftPreset`, and computes accuracy and macro-F1 on rows that have a `true_class`;
3. writes one row per metric to `evidently_metrics` (`ts`, `window_start`, `window_end`, `metric`, `value`);
4. if `dataset_drift` is 1, triggers retraining, at most once per `RETRAIN_COOLDOWN_SECONDS`. For now this only logs `drift above threshold, would trigger retraining`; the call to the training flow is still to be connected.

It skips a run when there are fewer than `WINDOW_SIZE` predictions or no new ones since the last run. The drift computation itself is in `drift_monitor/drift.py` (`compute_drift(reference_df, current_df)`), which has no database code and can be unit tested directly.

Metric names (Grafana queries these):

| `metric` | Meaning |
|---|---|
| `share_of_drifted_columns` | Share of the 34 input columns whose distribution drifted (0 to 1) |
| `drifted_columns_count` | Number of drifted columns |
| `dataset_drift` | 1 if `share_of_drifted_columns` >= `DRIFT_THRESHOLD`, else 0 |
| `accuracy` | Accuracy on rows with a `true_class` (simulator traffic only) |
| `macro_f1` | Macro-F1 on rows with a `true_class` |
| `window_rows` | Rows in the compared window |
| `labelled_rows` | Rows in the window with a `true_class` |

Settings (environment variables, defaults in `docker-compose.yml`): `WINDOW_SIZE` (200), `INTERVAL_SECONDS` (60), `DRIFT_THRESHOLD` (0.25), `RETRAIN_COOLDOWN_SECONDS` (3600).

Why these values: with small windows, random sampling alone makes columns look drifted. Measured on normal traffic, the drift share was about 0.38 with 50 rows, 0.21 with 100 and 0.10 with 200, so the monitor waits for 200 rows. With 200 rows, normal traffic scored 0.03 to 0.18 and `--drift` traffic 0.32 to 0.41, so the threshold sits at 0.25, between the two.

Tested end to end: 200 normal rows gave `share_of_drifted_columns` 0.118, `dataset_drift` 0, accuracy 0.635; 200 `--drift` rows gave 0.382, `dataset_drift` 1 (retraining triggered), accuracy 0.10 to 0.27; more drifted rows within the hour logged the cooldown instead of triggering again. To look at the metrics:

```sh
docker compose logs -f drift-monitor
docker compose exec postgres psql -U hairloss -d hairloss -c "SELECT ts, metric, value FROM evidently_metrics ORDER BY ts DESC LIMIT 14;"
```

## Handoff requirements

The handoff referenced `train_insy684.py` and an MLflow-registered model. The model artifact and dataset were not included with the provided files, so they must be produced by the existing training workflow before predictions can run. If MLflow reports untrusted `imblearn` types while loading the registry model, use the local joblib pipeline (or register the trusted model using the training script's existing `skops_trusted_types` setting).

## Traffic simulator

The simulator replays rows from the held-out test split (rows the model never trained on) against `POST /predict`, sending each row's real label as `true_class` and `drift_run` (true with `--drift`), which the API stores in PostgreSQL. It is not started by `docker compose up`; run it on demand while the stack is up:

```sh
docker compose run --rm --build simulator --n 200 --rate 5          # normal traffic
docker compose run --rm simulator --n 200 --rate 5 --drift          # drifted traffic
```

Arguments after `simulator` replace the defaults, so always pass `--n` and `--rate` explicitly. `--drift` simulates an older, more stressed population with a less healthy lifestyle, changing 11 of the 34 columns: age +15, `family_history` `Yes` (80% of rows), `stress_level` `High`, sleep −2 h, exercise −2 per week, water −0.8 L, BMI +4, `smoking_status` `Current` (60%), `alcohol_consumption` `Regular` (60%), `environmental_exposure` `High`, and `heat_styling_frequency` `Frequent` or `Daily`. Values stay inside the dataset's ranges. Run it locally from hair-health-app/ with `python simulator/simulate.py --n 100 --rate 10` (add `--drift` for drifted traffic).