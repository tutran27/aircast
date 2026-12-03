from datetime import datetime, timedelta
from pathlib import Path
import sys

import mlflow
from airflow.decorators import dag, task

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import settings
from src.predict import predict
from src.storage import load_df
from src.train import train


@dag(
    dag_id="aircast_training",
    start_date=datetime(2026, 1, 1),
    schedule="@weekly",
    catchup=False,
    max_active_runs=1,
    default_args={
        "retries": 1,
        "retry_delay": timedelta(minutes=5),
    },
    tags=["aircast", "training"],
)
def training_dag():
    @task
    def check_data() -> int:
        df = load_df()
        if len(df) < 200:
            raise ValueError(f"Not enough data to train: {len(df)} rows")
        return len(df)

    @task
    def run_training(_: int) -> None:
        train()

    @task
    def verify_prediction() -> None:
        mlflow.set_tracking_uri(settings.TRACKING_URI)
        for city in settings.CITIES:
            result = predict(city)
            print(f"[{city}] {result['forecast_time']} -> {result['predictions']}")

    row_count = check_data()
    run_training(row_count) >> verify_prediction()


training_dag()
