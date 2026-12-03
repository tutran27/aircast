from dataclasses import dataclass, field
import os
from pathlib import Path

import torch


@dataclass
class Settings:
    ROOT: Path = field(default_factory=lambda: Path(__file__).resolve().parents[1])
    DATA_DIR: Path = field(init=False)
    ARTIFACT_DIR: Path = field(init=False)
    DATA_PATH: Path = field(init=False)
    MODEL_PATH: Path = field(init=False)

    CITIES: dict[str, tuple[float, float]] = field(
        default_factory=lambda: {
            "da_nang": (16.0678, 108.2208),
            # "ha_noi": (21.0285, 105.8542),
            # "ho_chi_minh": (10.8231, 106.6297),
        }
    )

    WEATHER_FEATURES: list[str] = field(
        default_factory=lambda: [
            "temperature_2m",
            "relative_humidity_2m",
            "surface_pressure",
            "precipitation",
            "wind_speed_10m",
            "wind_direction_10m",
        ]
    )

    TARGETS: list[str] = field(
        default_factory=lambda: [
            "pm2_5",
            "pm10",
            "carbon_monoxide",
            "nitrogen_dioxide",
            "sulphur_dioxide",
            "ozone",
        ]
    )
    AIR_FEATURES: list[str] = field(init=False)

    LAGS: list[int] = field(default_factory=lambda: [1, 3, 6, 12, 24, 48, 72])
    ROLLING_WINDOWS: list[int] = field(default_factory=lambda: [6, 12, 24, 72])
    HORIZON: int = 24

    TRACKING_URI: str = field(
        default_factory=lambda: os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    )
    EXP_NAME: str = "aircast"

    SEQUENCE_WINDOW: int = 24
    BATCH_SIZE: int = 32
    LEARNING_RATE: float = 0.001

    TABULAR_MODELS: list[str] = field(
        default_factory=lambda: ["ridge", "random_forest", "xgboost", "lightgbm"]
    )
    DL_MODELS: list[str] = field(default_factory=lambda: ["lstm", "rnn"])

    device: torch.device = field(
        default_factory=lambda: torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    EPOCHS: int = 100

    def __post_init__(self) -> None:
        self.DATA_DIR = self.ROOT / "data"
        self.ARTIFACT_DIR = self.ROOT / "artifacts"
        self.DATA_PATH = self.DATA_DIR / "air_quality.csv"
        self.MODEL_PATH = self.ARTIFACT_DIR / "baseline.joblib"
        self.AIR_FEATURES = self.TARGETS + ["us_aqi"]


settings = Settings()
