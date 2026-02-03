# Breast Cancer Real-Time Risk Scoring Platform

This project builds an end-to-end streaming analytics system that:
- replays (simulates) ingestion of breast tumor measurements from the Wisconsin Diagnostic Breast Cancer dataset,
- scores malignancy risk with a trained ML model,
- writes predictions + alerts to Postgres,
- supports dashboards/monitoring.

**Data Source:**
The WDBC dataset is sourced from the UCI Machine Learning Repository.

**Note:** The WDBC dataset is not a live clinical feed. This uses a *replay harness* to emulate streaming ingestion for production-style pipeline development.

## Quickstart
1) Start infra:
```bash
docker compose up -d
```
2) Create Kafka topic:
```bash
docker exec -it $(docker ps -qf "name=kafka") bash -lc 'kafka-topics --bootstrap-server kafka:29092 --create --topic breast_cancer_features --partitions 1 --replication-factor 1'
```
3) Install python deps (local):
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
4) Train model:
```bash
python training/train_model.py
```
5) Run scorer (consumer) in one terminal:
```bash
python scoring/score_consumer.py
```
6) Run replay producer in another terminal:
```bash
python producer/replay_producer.py
```

## Verify in Postgres
```bash
psql "postgresql://bc:bc@localhost:5432/bcdb" -c "select * from predictions limit 5;"
psql "postgresql://bc:bc@localhost:5432/bcdb" -c "select * from alerts order by created_at desc limit 10;"
```
