-- Runs once, the first time the postgres container starts with an empty data volume.
-- It runs inside the database named by POSTGRES_DB (hairloss by default).
-- To run it again after editing: docker compose down -v (wipes all stored data).

-- One row per call to the API's POST /predict.
CREATE TABLE IF NOT EXISTS predictions (
    id              BIGSERIAL PRIMARY KEY,               -- auto-incrementing row number
    ts              TIMESTAMPTZ NOT NULL DEFAULT now(),  -- when the prediction was made
    features        JSONB NOT NULL,                      -- the 34 input fields, as sent
    predicted_class TEXT NOT NULL,                       -- e.g. "Mild"
    probabilities   JSONB,                               -- per-class probabilities, if available
    true_class      TEXT,                                -- real label; only the simulator knows it
    drift_run       BOOLEAN NOT NULL DEFAULT FALSE,      -- TRUE when the simulator ran with --drift
    latency_ms      DOUBLE PRECISION                     -- how long the prediction took
);

-- Evidently and Grafana read "the most recent rows", so index the timestamp.
CREATE INDEX IF NOT EXISTS predictions_ts_idx ON predictions (ts);

-- One row per metric per Evidently run (e.g. metric = 'share_of_drifted_columns').
-- A long format (metric name + value) lets Evidently add metrics without schema changes.
CREATE TABLE IF NOT EXISTS evidently_metrics (
    id           BIGSERIAL PRIMARY KEY,
    ts           TIMESTAMPTZ NOT NULL DEFAULT now(),     -- when Evidently wrote the row
    window_start TIMESTAMPTZ,                            -- first prediction in the compared window
    window_end   TIMESTAMPTZ,                            -- last prediction in the compared window
    metric       TEXT NOT NULL,
    value        DOUBLE PRECISION
);

-- Grafana plots one metric over time.
CREATE INDEX IF NOT EXISTS evidently_metrics_metric_ts_idx ON evidently_metrics (metric, ts);
