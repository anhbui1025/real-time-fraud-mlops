from datetime import datetime

from airflow import DAG
from airflow.operators.bash import BashOperator


with DAG(
    dag_id="fraud_model_training",
    description="Validate features, train XGBoost, and register the model",
    start_date=datetime(2026, 1, 1),
    schedule="0 3 * * 0",
    catchup=False,
    tags=["fraud", "mlops"],
) as dag:
    validate_data = BashOperator(
        task_id="validate_training_data",
        bash_command="python -c \"import pandas as pd; d=pd.read_parquet('/app/data/transactions.parquet'); assert len(d)>0; assert {'is_fraud','amount','timestamp','merchant'} <= set(d.columns)\"",
    )
    train_and_register = BashOperator(
        task_id="train_and_register",
        bash_command="cd /app && PYTHONPATH=/app python -m src.training.train",
    )
    validate_data >> train_and_register

