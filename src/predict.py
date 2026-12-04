import joblib
import numpy as np
import pandas as pd

from src.config import settings
from src.features import add_all_features
from src.storage import load_df as load_data

import mlflow 

def predict(city: str) -> dict:
    mlflow.set_tracking_uri(settings.TRACKING_URI)

    bundle = joblib.load(settings.MODEL_PATH)
    model = mlflow.pyfunc.load_model("models:/AirQualityForecaster@production")
    feature_names = model.metadata.get_input_schema().input_names()
    df = load_data()
    df = df[df["city"] == city]

    features = add_all_features(df)
    latest = features.sort_values("time").tail(1)

    X = latest[feature_names].astype("float32")
    predictions = np.maximum(model.predict(X)[0], 0)
    forecast_time = latest["time"].iloc[0] + pd.Timedelta(hours=bundle["horizon"])

    return {
        "city": city,
        "model": bundle["model_name"],
        "input_time": str(latest["time"].iloc[0]),
        "forecast_time": str(forecast_time),
        "predictions": dict(zip(bundle["targets"], predictions.tolist())),
    }


if __name__ == "__main__":
    print(predict("da_nang"))
