from datetime import datetime, timedelta

from airflow.sdk import dag
from airflow.providers.docker.operators.docker import DockerOperator

from docker_config import DOCKER_CONFIG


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
    check_data = DockerOperator(
        task_id="check_data",
        command="python -c 'from src.storage import load_df; assert len(load_df()) >= 200'",
        **DOCKER_CONFIG,
    )

    run_training = DockerOperator(
        task_id="run_training",
        command="python -m src.train",
        **DOCKER_CONFIG,
    )

    verify_prediction = DockerOperator(
        task_id="verify_prediction",
        command="python -m src.predict",
        **DOCKER_CONFIG,
    )

    check_data >> run_training >> verify_prediction


training_dag()
