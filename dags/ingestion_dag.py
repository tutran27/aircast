from datetime import datetime, timedelta

from airflow.sdk import dag
from airflow.providers.docker.operators.docker import DockerOperator

from docker_config import DOCKER_CONFIG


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
    DockerOperator(
        task_id="ingest_and_save",
        command="python -m src.ingestion {{ macros.ds_add(ds, -3) }} {{ ds }}",
        **DOCKER_CONFIG,
    )


ingestion_dag()
