# hairloss-model

See `hair-health-app/README.md` for the architecture, setup/teardown instructions, and component descriptions.

## Team contributions

Based on the commit history on `main` (plus PR #16, in review at time of writing).

**Ayman Bohsali**
- Trained and registered the initial model, with MLflow experiment tracking (`train_insy684.py`)
- Added Prometheus instrumentation to the API (`/metrics`) and the `prometheus` service + scrape config

**Pranjal Singh**
- Built the FastAPI model API and the Flask frontend, including review fixes for model loading
- Fixed the CI pipeline's environment setup (CI env file step, `GRAFANA_ADMIN_PASSWORD`)
- Added Grafana monitoring: provisioned dashboard, datasources, and drift-share alert rule (PR #16, in review)

**Ajevan Nadarajah**
- Built the traffic simulator, including drift injection and response handling
- Added PostgreSQL prediction logging (`api/db.py`, `predictions` table)
- Added the Evidently drift monitor (`drift_monitor/`), writing to `evidently_metrics`
- Fixed a `treatment_history` category mismatch between the API and the training data

**Nebiyou Timotewos**
- Built the CI/CD pipeline: the CD workflow that publishes Docker images to GHCR on merge to `main`, gated on CI passing
- Added the ML-focused test suite: training-pipeline tests, a Docker API integration test, and drift-detection/retraining-trigger tests

**Thierry Savaria**
- Dockerized the API and frontend end-to-end; fixed `docker-compose.yml` for cross-platform use (Linux `host.docker.internal`, env file handling)
- Set up CI (lint + tests on every push/PR) and added the initial API test suite
- Turned training into a Prefect flow (`@task`/`@flow`) instead of a plain script
- Added MLflow as its own `docker-compose` service, so the full stack starts with one `docker compose up` instead of relying on MLflow running on a laptop
