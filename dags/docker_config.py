import os

from docker.types import Mount

HOST_DIR = os.getenv("HOST_PROJECT_DIR")
if not HOST_DIR:
    raise ValueError("HOST_PROJECT_DIR environment variable must be set")

DOCKER_CONFIG = {
    "image": os.getenv("AIRFLOW_DOCKER_IMAGE", "aircast-model:latest"),
    "network_mode": os.getenv("AIRFLOW_DOCKER_NETWORK", "aircast"),
    "mount_tmp_dir": False,
    "auto_remove": "success",
    "environment": {
        "MLFLOW_TRACKING_URI": os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000"),
        "PYTHONUNBUFFERED": "1",
    },
    "mounts": [
        Mount(source=f"{HOST_DIR}/data", target="/opt/trainer/data", type="bind"),
        Mount(source=f"{HOST_DIR}/artifacts", target="/opt/trainer/artifacts", type="bind"),
    ],
}
