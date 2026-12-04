import os

from docker.types import Mount

HOST_DIR = os.getenv("HOST_PROJECT_DIR", ".")

DOCKER_CONFIG = {
    "image": "aircast-model:latest",
    "network_mode": "aircast",
    "mount_tmp_dir": False,
    "auto_remove": "success",
    "environment": {"MLFLOW_TRACKING_URI": "http://mlflow:5000"},
    "mounts": [
        Mount(source=f"{HOST_DIR}/data", target="/opt/trainer/data", type="bind"),
        Mount(source=f"{HOST_DIR}/artifacts", target="/opt/trainer/artifacts", type="bind"),
    ],
}
