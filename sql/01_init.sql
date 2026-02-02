CREATE TABLE IF NOT EXISTS predictions (
  id BIGINT PRIMARY KEY,
  event_time TIMESTAMPTZ NOT NULL,
  diagnosis_true TEXT,
  malignancy_prob DOUBLE PRECISION NOT NULL,
  predicted_label TEXT NOT NULL,
  model_version TEXT NOT NULL,
  ingested_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS alerts (
  alert_id BIGSERIAL PRIMARY KEY,
  event_time TIMESTAMPTZ NOT NULL,
  alert_type TEXT NOT NULL,
  severity TEXT NOT NULL,
  message TEXT NOT NULL,
  context JSONB,
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_pred_time ON predictions(event_time);
