import json
from pathlib import Path

import joblib
import psycopg2
from kafka import KafkaConsumer
import pandas as pd

ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "logreg_v1.joblib"
META_PATH = ARTIFACT_DIR / "model_meta.json"

TOPIC = "breast_cancer_features"
BOOTSTRAP = "localhost:9092"

PG_CONN = {
    "host": "localhost",
    "port": 5432,
    "dbname": "bcdb",
    "user": "bc",
    "password": "bc",
}

INSERT_PRED = (
    "INSERT INTO predictions (id, event_time, diagnosis_true, malignancy_prob, predicted_label, model_version) "
    "VALUES (%s, %s, %s, %s, %s, %s) "
    "ON CONFLICT (id) DO UPDATE SET "
    "event_time=EXCLUDED.event_time, diagnosis_true=EXCLUDED.diagnosis_true, "
    "malignancy_prob=EXCLUDED.malignancy_prob, predicted_label=EXCLUDED.predicted_label, "
    "model_version=EXCLUDED.model_version, ingested_at=NOW();"
)

INSERT_ALERT = (
    "INSERT INTO alerts (event_time, alert_type, severity, message, context) "
    "VALUES (%s, %s, %s, %s, %s);"
)

def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Run training/train_model.py first.")
    model = joblib.load(MODEL_PATH)

    meta = json.loads(META_PATH.read_text())
    model_version = meta["model_version"]
    threshold = float(meta.get("threshold", 0.5))
    feature_cols = meta["feature_cols"]

    consumer = KafkaConsumer(
        TOPIC,
        bootstrap_servers=BOOTSTRAP,
        auto_offset_reset="earliest",
        enable_auto_commit=True,
        value_deserializer=lambda m: json.loads(m.decode("utf-8")),
        group_id="bc_scoring_v1",
    )

    conn = psycopg2.connect(**PG_CONN)
    conn.autocommit = True

    with conn.cursor() as cur:
        for msg in consumer:
            e = msg.value
            pid = int(e["id"])
            event_time = e["event_time"]
            true_diag = e.get("diagnosis")

            X = pd.DataFrame([{k: e[k] for k in feature_cols}])
            prob = float(model.predict_proba(X)[:, 1][0])
            pred_label = "M" if prob >= threshold else "B"

            cur.execute(INSERT_PRED, (pid, event_time, true_diag, prob, pred_label, model_version))
            print(f"Scored id={pid} probM={prob:.3f} pred={pred_label} true={true_diag}")

            # Alerts
            if prob >= 0.95:
                cur.execute(
                    INSERT_ALERT,
                    (
                        event_time,
                        "high_malignancy_risk",
                        "high",
                        f"Sample id={pid} malignancy probability {prob:.3f}",
                        json.dumps({"id": pid, "prob": prob, "threshold": 0.95, "model_version": model_version}),
                    ),
                )
            elif pred_label != true_diag:
                cur.execute(
                    INSERT_ALERT,
                    (
                        event_time,
                        "model_disagreement",
                        "medium",
                        f"Prediction differs from label for id={pid} (pred={pred_label}, true={true_diag})",
                        json.dumps({"id": pid, "prob": prob, "pred": pred_label, "true": true_diag, "model_version": model_version}),
                    ),
                )

if __name__ == "__main__":
    main()
