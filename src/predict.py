import joblib
import mlflow
from mlflow import MlflowClient
import numpy as np
import pandas as pd

from src.config import settings
from src.features import add_all_features, prepare_sequence_df, split_xy
from src.storage import load_df as load_data


def predict(city: str) -> dict:
    mlflow.set_tracking_uri(settings.TRACKING_URI)
    client = MlflowClient()

    prod_info = client.get_model_version_by_alias("AirQualityForecaster", "production")
    model_type = prod_info.tags.get("model_type", "tabular")
    model_name = prod_info.tags.get("model_name", "unknown")
    model = mlflow.pyfunc.load_model("models:/AirQualityForecaster@production")

    df = load_data()
    df = df[df["city"] == city]

    if model_type == "dl":
        bundle = joblib.load(settings.MODEL_PATH)
        window_size = bundle.get("window_size", settings.SEQUENCE_WINDOW)
        seq_df = prepare_sequence_df(df).sort_values("time").tail(window_size)
        X_df, _ = split_xy(seq_df)
        X_scaled = bundle["x_scaler"].transform(X_df).astype("float32")
        X_seq = np.expand_dims(X_scaled, axis=0)
        raw_pred = model.predict(X_seq)
        predictions = np.maximum(bundle["y_scaler"].inverse_transform(raw_pred)[0], 0)
        latest_time = seq_df["time"].iloc[-1]
    else:
        feature_names = model.metadata.get_input_schema().input_names()
        features = add_all_features(df)
        latest = features.sort_values("time").tail(1)
        X = latest[feature_names].astype("float32")
        predictions = np.maximum(model.predict(X)[0], 0)
        latest_time = latest["time"].iloc[0]

    forecast_time = latest_time + pd.Timedelta(hours=settings.HORIZON)

    return {
        "city": city,
        "model": model_name,
        "input_time": str(latest_time),
        "forecast_time": str(forecast_time),
        "predictions": dict(zip(settings.TARGETS, predictions.tolist())),
    }


if __name__ == "__main__":
    print(predict("da_nang"))
