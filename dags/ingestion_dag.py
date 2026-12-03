from datetime import datetime, timedelta
from pathlib import Path
import sys

from airflow.decorators import dag, task

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ingestion import fetch_all
from src.storage import load_df, save_df


@dag(
    dag_id="aircast_ingestion",
    start_date=datetime(2026, 1, 1),
    schedule="@daily",
    catchup=False,
    max_active_runs=1,
    default_args={
        "retries": 2,
        "retry_delay": timedelta(minutes=5),
    },
    tags=["aircast", "ingestion"],
)
def ingestion_dag():
    @task
    def ingest_and_save(logical_date=None) -> int:
        end_date = logical_date.strftime("%Y-%m-%d")
        start_date = (logical_date - timedelta(days=3)).strftime("%Y-%m-%d")

        df = fetch_all(start_date, end_date)
        if df.empty:
            raise ValueError(f"No data fetched for {start_date} -> {end_date}")

        return save_df(df)

ingestion_dag()
