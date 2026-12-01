# Hair Health Classifier: API and Frontend

This project serves the registered INSY 684 hair-loss classifier through a FastAPI service and a separate Flask frontend. The API expects the raw feature values used in training and returns class IDs as `0 = No_Hair_Loss`, `1 = Mild`, `2 = Moderate`, and `3 = Severe`.

The API loads the registered MLflow model first and falls back to the local joblib artifact if the registry cannot be reached. The input form is built from the loaded model's raw input signature, and the trained preprocessing pipeline performs encoding. The page is a project demonstration using a synthetic dataset and is not a medical diagnosis.

## Request path

```mermaid
flowchart LR
  U[User] -->|profile form| F[Flask frontend]
  F -->|POST /predict: raw feature values| A[FastAPI model API]
  A -->|registry first, local joblib fallback| M[MLflow Model Registry]
  A -->|class ID and label| F
  F -->|readable result| U
```

## Start locally

The trained artifact is deliberately not committed. The API first loads `models:/hair-loss-classifier/1` from the configured MLflow registry. If the registry is unavailable, place the generated `model.joblib` in `model/model.joblib` for local fallback. Then run:

```sh
docker compose up --build
```

Open <http://localhost:8080>. The API is available at <http://localhost:8000>; interactive API docs are at <http://localhost:8000/docs>.

Alternatively, if the artifact is not mounted, configure `MLFLOW_TRACKING_URI` and `MLFLOW_MODEL_URI` in an untracked `.env` file and make the MLflow registry reachable from the API container. The defaults target MLflow on the host at port 5000 and model `models:/hair-loss-classifier/1`.

Stop the services with `docker compose down`.

## Components

- `api/`: validates raw fields, loads the registered MLflow model (with local joblib fallback), predicts, and maps output IDs to readable labels.
- `frontend/`: renders the input form and calls the API over the Compose network.
- `docker-compose.yml`: starts the API and frontend as separate containers.

## Handoff requirements

The handoff referenced `train_insy684.py` and an MLflow-registered model. The model artifact and dataset were not included with the provided files, so they must be produced by the existing training workflow before predictions can run. If MLflow reports untrusted `imblearn` types while loading the registry model, use the local joblib pipeline (or register the trusted model using the training script's existing `skops_trusted_types` setting).

## Traffic simulator

The simulator replays rows from the held-out test split (rows the model never trained on) against `POST /predict`. It is not started by `docker compose up`; run it on demand while the stack is up:

```sh
docker compose run --rm --build simulator --n 200 --rate 5          # normal traffic
docker compose run --rm simulator --n 200 --rate 5 --drift          # drifted traffic
```

Arguments after `simulator` replace the defaults, so always pass `--n` and `--rate` explicitly. `--drift` adds 15 to age, sets `family_history` to `Yes` for 80% of rows, and sets `stress_level` to `High`. Run it locally from hair-health-app/ with `python simulator/simulate.py --n 100 --rate 10` (add `--drift` for drifted traffic).