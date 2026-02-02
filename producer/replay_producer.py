import json
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

import pandas as pd
from kafka import KafkaProducer

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "wdbc.csv"
TOPIC = "breast_cancer_features"
BOOTSTRAP = "localhost:9092"
EVENTS_PER_SECOND = 10

def main():
    df = pd.read_csv(DATA_PATH)

    # Replay harness: create synthetic ingestion timestamps for demo
    start = datetime.now(timezone.utc) - timedelta(minutes=10)
    df["event_time"] = [start + timedelta(seconds=i / EVENTS_PER_SECOND) for i in range(len(df))]

    producer = KafkaProducer(
        bootstrap_servers=BOOTSTRAP,
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
    )

    for _, row in df.iterrows():
        payload = row.to_dict()
        payload["event_time"] = payload["event_time"].isoformat()
        producer.send(TOPIC, payload)
        producer.flush()
        print(f"Sent id={payload['id']} diagnosis={payload['diagnosis']}")
        time.sleep(1 / EVENTS_PER_SECOND)

    producer.close()

if __name__ == "__main__":
    main()
