# Real-Time Fraud Detection MLOps Pipeline

An end-to-end data engineering and MLOps portfolio project that generates financial transactions, streams events through Kafka, builds Spark features, trains an XGBoost fraud classifier, tracks experiments with MLflow, stores artifacts in MinIO, orchestrates retraining with Airflow, serves predictions through FastAPI, and produces Evidently drift reports.

> This project emphasizes the data systems surrounding ML: reproducible ingestion, shared feature logic, chronological evaluation, orchestration, artifact management, serving, and monitoring. The dataset and labels are deterministic and synthetic; the reported results are demonstration results, not claims about real banking traffic.

## Results at a glance

| Item | Verified result |
|---|---:|
| Transactions generated | 50,000 |
| Observation period | 90 days |
| Fraud cases | 578 (1.16%) |
| Training set | 40,000 transactions |
| Chronological holdout | 10,000 transactions |
| Holdout fraud cases | 124 |
| Features | 6 |
| ROC-AUC | 0.924 |
| PR-AUC | 0.505 |
| Precision | 0.625 |
| Recall | 0.645 |
| F1 score | 0.635 |
| Decision threshold | 0.411 |

At the selected threshold, the model reviewed 128 of 10,000 holdout transactions (1.28%): it caught 80 of 124 fraud cases, generated 48 false alerts, and correctly cleared 9,828 legitimate transactions. Because fraud prevalence in the holdout was only 1.24%, the 0.505 PR-AUC is approximately 40.7 times the random-prevalence baseline.

The exact results are versioned in [`artifacts/metrics.json`](artifacts/metrics.json), with dataset statistics in [`data/dataset_summary.json`](data/dataset_summary.json).

## Architecture

```mermaid
flowchart LR
    GEN[Deterministic transaction generator] --> RAW[(Parquet dataset)]
    PROD[Synthetic event producer] --> KAFKA[Apache Kafka]
    KAFKA --> SPARK[Spark Structured Streaming]
    SPARK --> STREAM[(Streaming Parquet features)]
    RAW --> FEATURES[Shared feature contract]
    FEATURES --> TRAIN[XGBoost training]
    TRAIN --> MLFLOW[MLflow tracking]
    MLFLOW --> MINIO[(MinIO artifacts)]
    MLFLOW --> PG[(PostgreSQL metadata)]
    TRAIN --> MODEL[(Versioned model + metrics)]
    MODEL --> API[FastAPI inference]
    AIRFLOW[Apache Airflow] -. schedules .-> TRAIN
    RAW --> DRIFT[Evidently drift report]
    API --> DECISION[Fraud probability + decision]
```

The batch training path and streaming feature path are deliberately separate. Kafka/Spark demonstrates streaming feature delivery; model training uses the committed deterministic Parquet dataset. Joining streaming output directly to online inference is a future extension rather than presented as completed work.

## End-to-end data story

1. **Generate — 50,000 transactions.** A fixed random seed creates 90 days of reproducible transaction history with identifiers, users, amounts, merchants, timestamps, countries, and labels.
2. **Validate — 578 fraud cases.** The generator produces a 1.16% imbalanced target rate, requiring evaluation beyond misleading accuracy.
3. **Stream — Kafka ingestion.** The producer publishes one validated JSON transaction every 200 ms to `transactions.raw`, or approximately five events per second during the demo.
4. **Transform — six shared features.** Training and serving use amount, transaction hour, night indicator, weekend indicator, merchant risk, and location risk.
5. **Split chronologically — 40,000/10,000.** The earliest 80% trains the model and the latest 20% tests it, avoiding a random split that could leak future behavior.
6. **Train — XGBoost.** The classifier uses 200 trees, depth 5, learning rate 0.05, and PR-AUC evaluation for the imbalanced target.
7. **Tune — threshold 0.411.** A precision-recall curve selects the decision threshold instead of assuming a default 0.50 cutoff.
8. **Evaluate — 0.924 ROC-AUC and 0.505 PR-AUC.** On 10,000 unseen transactions, the model reaches 62.5% precision, 64.5% recall, and 63.5% F1.
9. **Operationalize — 128 alerts.** The model flags 1.28% of the holdout, catches 80 fraud cases, produces 48 false positives, and misses 44 fraud cases.
10. **Serve and monitor.** FastAPI exposes health, metrics, and predictions; MLflow/MinIO retain runs and artifacts; Airflow schedules weekly retraining; Evidently generates drift reports.

## Technology map

| Layer | Technology | Responsibility |
|---|---|---|
| Event ingestion | Kafka + Confluent client | Publish and buffer transaction events |
| Stream processing | Spark Structured Streaming | Parse events, derive features, checkpoint output |
| Batch storage | Parquet | Portable training and streaming feature data |
| Orchestration | Airflow | Weekly validation and retraining DAG |
| Model | XGBoost | Supervised fraud probability scoring |
| Experiment tracking | MLflow | Parameters, metrics, runs, and artifacts |
| Artifact storage | MinIO | S3-compatible MLflow storage |
| Metadata | PostgreSQL | Airflow and MLflow backend state |
| Serving | FastAPI | Health, metrics, and prediction endpoints |
| Monitoring | Evidently | Reference/current feature-drift report |
| Packaging | Docker Compose | Reproducible multi-service environment |
| Quality | pytest + GitHub Actions | Contract, artifact, syntax, and Compose validation |

## Run with Docker

Requirements: Docker Desktop with at least 6 GB of memory available.

```bash
cd real-time-fraud-mlops
cp .env.example .env
docker compose up --build -d
docker compose ps
```

The first startup generates the dataset, trains and evaluates the model, logs the run, writes the model artifact, and starts the API after training succeeds.

| Service | URL | Credentials/purpose |
|---|---|---|
| FastAPI Swagger | http://localhost:8000/docs | Interactive predictions |
| Model metrics | http://localhost:8000/model/metrics | Deployed holdout metrics |
| Airflow | http://localhost:8080 | `airflow` / `airflow` |
| MLflow | http://localhost:5500 | Experiments and artifacts |
| MinIO | http://localhost:9001 | Values from `.env` |
| Kafka | `localhost:9092` | Transaction event stream |

Run the verified API examples:

```bash
bash scripts/demo.sh
```

| Transaction | Fraud probability | Prediction |
|---|---:|---:|
| $50 Amazon purchase, US, 14:00 | 0.0008 | 0 |
| $900 QuickCash purchase, NG, 23:30 | 0.9335 | 1 |

Stop the environment with `docker compose down`.

## Optional streaming and monitoring demos

Start Kafka-to-Parquet Spark feature processing:

```bash
docker compose -f docker-compose.yml -f compose.spark.yml up spark-features producer
```

Generate an Evidently drift report:

```bash
docker compose run --rm train-model python -m src.monitoring.drift_report
```

The report is written to `artifacts/drift_report.html`.

## API request

```bash
curl -X POST http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"transaction_id":"portfolio-demo","user_id":5678,"amount":900,"currency":"USD","merchant":"QuickCash","timestamp":"2025-04-01T23:30:00Z","location":"NG"}'
```

```json
{
  "transaction_id": "portfolio-demo",
  "fraud_probability": 0.93349289894104,
  "prediction": 1,
  "model_version": "local-demo-v1"
}
```

## Repository structure

```text
.
├── airflow/                 # Custom image and weekly training DAG
├── artifacts/               # Trained model, threshold, metrics
├── data/                    # Dataset and summary
├── mlflow/                  # Tracking-server image
├── scripts/demo.sh          # API demonstration
├── src/
│   ├── data/                # Deterministic generation
│   ├── ingestion/           # Kafka producer
│   ├── monitoring/          # Evidently report
│   ├── serving/             # FastAPI application
│   ├── shared/              # Schema and feature contract
│   ├── streaming/           # Spark job
│   └── training/            # XGBoost training
├── tests/                   # Contract and artifact tests
├── docker-compose.yml       # Core stack
├── compose.override.yml     # Airflow services, auto-loaded
└── compose.spark.yml        # Optional Spark service
```

## Test locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
pytest -q
python -m compileall -q src airflow/dags
cp .env.example .env
docker compose config --quiet
```

GitHub Actions runs tests, Python compilation, and both Compose validations on every push and pull request.

## Resume-ready impact

> Built a 13-service real-time fraud-detection MLOps environment using Kafka, Spark, Airflow, MLflow, MinIO, PostgreSQL, FastAPI, XGBoost, Evidently, and Docker; generated and processed 50,000 transactions across 90 days, implemented a shared six-feature training/serving contract, and achieved 0.924 ROC-AUC, 0.505 PR-AUC, 62.5% precision, and 64.5% recall on a chronological 10,000-transaction holdout.

Shorter alternative:

> Engineered an end-to-end fraud MLOps pipeline processing 50,000 synthetic transactions through Kafka/Spark and serving versioned XGBoost predictions via FastAPI; achieved 0.924 ROC-AUC and 0.635 F1 on a 10,000-record chronological holdout, with Airflow orchestration, MLflow/MinIO tracking, and Evidently drift monitoring.

## Limitations and next steps

- Data and labels are synthetic; the model must not be used for real financial decisions.
- The current model uses transaction-level features. Stateful per-user velocity and behavioral features are the next material improvement.
- Kafka/Spark produces streaming Parquet features, while deployed API scoring is request/response; connecting them into one continuous scoring loop is future work.
- Drift reporting is runnable but does not automatically trigger retraining or model promotion.
- Development credentials are local-only. Production would use managed Kafka, a secrets manager, TLS, a schema registry, and role-based access control.

## License

MIT License. See [`LICENSE`](LICENSE).
