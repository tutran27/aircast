from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ARTIFACT_DIR = ROOT / "artifacts"
DATA_PATH = DATA_DIR / "air_quality.csv"
MODEL_PATH = ARTIFACT_DIR / "baseline.joblib"

CITIES = {
    "da_nang": (16.0678, 108.2208),
    # "ha_noi": (21.0285, 105.8542),
    # "ho_chi_minh": (10.8231, 106.6297),
}

WEATHER_FEATURES = [
    "temperature_2m",
    "relative_humidity_2m",
    "surface_pressure",
    "precipitation",
    "wind_speed_10m",
    "wind_direction_10m",
]

TARGETS = [
    "pm2_5",
    "pm10",
    "carbon_monoxide",
    "nitrogen_dioxide",
    "sulphur_dioxide",
    "ozone",
]
AIR_FEATURES = TARGETS + ["us_aqi"]

LAGS = [1, 3, 6, 12, 24, 48, 72]
ROLLING_WINDOWS = [6, 12, 24, 72]
HORIZON = 24

TRACKING_URI = "http://127.0.0.1:5000"
EXP_NAME = "aircast"

SEQUENCE_WINDOW = 24
BATCH_SIZE = 32
LEARNING_RATE = 0.001

TABULAR_MODELS = ['ridge', 'random_forest', 'xgboost', 'lightgbm']
DL_MODELS = ['lstm', 'rnn']

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS=100