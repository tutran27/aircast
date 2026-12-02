import time
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from torch import nn
from torch.utils.data import DataLoader
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

import mlflow
import mlflow.pytorch
import mlflow.sklearn
from mlflow import MlflowClient

from src.config import (
    ARTIFACT_DIR,
    BATCH_SIZE,
    DL_MODELS,
    EPOCHS,
    EXP_NAME,
    HORIZON,
    LEARNING_RATE,
    MODEL_PATH,
    SEQUENCE_WINDOW,
    TABULAR_MODELS,
    TARGETS,
    TRACKING_URI,
    device,
)
from src.evaluate import evaluate
from src.features import add_all_features, create_sequences, prepare_sequence_df, split_xy
from src.storage import load_df
from models.lstm import LSTMModel, SequenceDataset, fit as fit_dl, lstm_evaluate

SKOPS_TRUSTED_TYPES = [
    "sklearn.tree._tree.Tree",
    "xgboost.core.Booster",
    "xgboost.sklearn.XGBRegressor",
    "collections.OrderedDict",
    "lightgbm.basic.Booster",
    "lightgbm.sklearn.LGBMRegressor",
]


def temporal_split(df):
    timestamps = sorted(df["time"].unique())
    n = len(timestamps)

    val_start = pd.Timestamp(timestamps[int(n * 0.7)])
    test_start = pd.Timestamp(timestamps[int(n * 0.85)])

    label_time = df["time"] + pd.Timedelta(hours=HORIZON)

    train = df[label_time < val_start]
    val = df[(df["time"] >= val_start) & (label_time < test_start)]
    test = df[df["time"] >= test_start]

    return train, val, test


def ml_logs_metrics(metrics, training_time=None):
    payload = {
        "mae": float(metrics["mae"].mean()),
        "mse": float(metrics["mse"].mean()),
        "r2": float(metrics["r2"].mean()),
    }
    if training_time is not None:
        payload["training_time"] = float(training_time)
    mlflow.log_metrics(payload)


def prepare_tabular_data(raw_df):
    df = add_all_features(raw_df)
    train_df, val_df, test_df = temporal_split(df)

    X_train, Y_train = split_xy(train_df)
    X_val, Y_val = split_xy(val_df)
    X_test, Y_test = split_xy(test_df)

    return {
        "X_train": X_train.astype("float32"),
        "Y_train": Y_train.astype("float32"),
        "X_val": X_val.astype("float32"),
        "Y_val": Y_val.astype("float32"),
        "X_test": X_test.astype("float32"),
        "Y_test": Y_test.astype("float32"),
        "features": X_train.columns.tolist(),
    }


def prepare_sequence_data(raw_df, window_size=SEQUENCE_WINDOW, batch_size=BATCH_SIZE):
    df = prepare_sequence_df(raw_df)
    train_df, val_df, test_df = temporal_split(df)

    X_train_raw, y_train_raw = split_xy(train_df)
    x_scaler = StandardScaler().fit(X_train_raw)
    y_scaler = StandardScaler().fit(y_train_raw)

    X_train, y_train = create_sequences(train_df, window_size, x_scaler, y_scaler)
    X_val, y_val = create_sequences(val_df, window_size, x_scaler, y_scaler)
    X_test, y_test = create_sequences(test_df, window_size, x_scaler, y_scaler)

    return {
        "train_loader": DataLoader(SequenceDataset(X_train, y_train), batch_size=batch_size, shuffle=True),
        "val_loader": DataLoader(SequenceDataset(X_val, y_val), batch_size=batch_size, shuffle=False),
        "test_loader": DataLoader(SequenceDataset(X_test, y_test), batch_size=batch_size, shuffle=False),
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test_raw": y_scaler.inverse_transform(y_test),
        "x_scaler": x_scaler,
        "y_scaler": y_scaler,
        "input_dim": X_train.shape[-1],
        "output_dim": y_train.shape[-1],
        "features": X_train_raw.columns.tolist(),
    }


def build_tabular_models():
    candidates = {
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=0.5)),
        "random_forest": RandomForestRegressor(
            n_estimators=300,
            max_depth=4,
            min_samples_leaf=3,
            n_jobs=2,
            random_state=42,
        ),
        "xgboost": make_pipeline(
            StandardScaler(),
            XGBRegressor(
                n_estimators=300,
                max_depth=4,
                min_child_weight=3,
                n_jobs=3,
                random_state=42,
            ),
        ),
        "lightgbm": MultiOutputRegressor(
            LGBMRegressor(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=16,
                num_leaves=15,
                min_child_samples=20,
                n_jobs=3,
                random_state=42,
            )
        ),
    }
    return {name: model for name, model in candidates.items() if name in TABULAR_MODELS}


def build_dl_models(dl_df):
    candidates = {
        "lstm": LSTMModel(dl_df["input_dim"], 32, 2, dl_df["output_dim"]),
    }
    return {name: model for name, model in candidates.items() if name in DL_MODELS}


def _finalize_run(name, metrics, training_time):
    """Log metrics to MLflow inside an active run and print validation summary."""
    val_score = float(metrics["mae"].mean())
    ml_logs_metrics(metrics, training_time)
    print(f"\nModel: {name} (Training time: {training_time:.2f}s, Val MAE: {val_score:.3f})")
    print(metrics)
    return val_score


def run_tabular_model(name, estimator, tab_df):
    with mlflow.start_run(run_name=f"{name}_training"):
        start = time.perf_counter()
        estimator.fit(tab_df["X_train"], tab_df["Y_train"])
        training_time = time.perf_counter() - start

        val_pred = np.maximum(estimator.predict(tab_df["X_val"]), 0)
        val_metrics = evaluate(tab_df["Y_val"], val_pred)
        val_score = _finalize_run(name, val_metrics, training_time)
        model_info = mlflow.sklearn.log_model(
            sk_model=estimator,
            name="model",
            input_example=tab_df["X_train"].head(5),
            signature=mlflow.models.infer_signature(tab_df["X_train"], tab_df["Y_train"]),
            skops_trusted_types=SKOPS_TRUSTED_TYPES,
        )

    test_pred = np.maximum(estimator.predict(tab_df["X_test"]), 0)
    return {
        "name": name,
        "type": "tabular",
        "model": estimator,
        "val_score": val_score,
        "test_metrics": evaluate(tab_df["Y_test"], test_pred),
        "model_info": model_info,
        "features": tab_df["features"],
        "extra": {},
    }


def run_dl_model(name, model, dl_df):
    with mlflow.start_run(run_name=f"{name}_training"):
        start = time.perf_counter()
        model, val_metrics = fit_dl(
            model,
            dl_df["train_loader"],
            dl_df["val_loader"],
            y_scaler=dl_df["y_scaler"],
            lr=LEARNING_RATE,
            epochs=EPOCHS,
            device=device,
            patience=7,
        )
        training_time = time.perf_counter() - start

        val_score = _finalize_run(name, val_metrics, training_time)
        model_info = mlflow.pytorch.log_model(
            pytorch_model=model,
            name="model",
            input_example=dl_df["X_train"][:5],
            signature=mlflow.models.infer_signature(dl_df["X_train"][:5], dl_df["y_train"][:5]),
        )

    test_metrics, _ = lstm_evaluate(
        model, dl_df["test_loader"], nn.MSELoss(), y_scaler=dl_df["y_scaler"], device=device
    )
    return {
        "name": name,
        "type": "dl",
        "model": model,
        "val_score": val_score,
        "test_metrics": test_metrics,
        "model_info": model_info,
        "features": dl_df["features"],
        "extra": {
            "x_scaler": dl_df["x_scaler"],
            "y_scaler": dl_df["y_scaler"],
            "window_size": SEQUENCE_WINDOW,
        },
    }


def register_and_promote(client, best, tab_df, dl_df):
    """Register candidate champion model and promote to @production if it beats current production on test."""
    registered = mlflow.register_model(
        model_uri=best["model_info"].model_uri,
        name="AirQualityForecaster",
    )
    for key, val in {
        "model_name": best["name"],
        "model_type": best["type"],
        "best_MAE_score": str(round(best["val_score"], 3)),
    }.items():
        client.set_model_version_tag(name="AirQualityForecaster", version=registered.version, key=key, value=val)

    client.set_registered_model_alias(name="AirQualityForecaster", alias="candidate", version=registered.version)
    cand_test_mae = float(best["test_metrics"]["mae"].mean())

    try:
        prod_info = client.get_model_version_by_alias("AirQualityForecaster", "production")
        prod_model = mlflow.pyfunc.load_model("models:/AirQualityForecaster@production")
        prod_type = prod_info.tags.get("model_type", "tabular")
        prod_name = prod_info.tags.get("model_name", "unknown")

        if prod_type == "dl" and dl_df is not None:
            prod_raw = prod_model.predict(dl_df["X_test"])
            prod_pred = np.maximum(dl_df["y_scaler"].inverse_transform(prod_raw), 0)
            prod_metrics = evaluate(dl_df["y_test_raw"], prod_pred)
        else:
            prod_pred = np.maximum(prod_model.predict(tab_df["X_test"]), 0)
            prod_metrics = evaluate(tab_df["Y_test"], prod_pred)

        prod_test_mae = float(prod_metrics["mae"].mean())
        if prod_test_mae > cand_test_mae:
            client.set_registered_model_alias(name="AirQualityForecaster", alias="production", version=registered.version)
            client.set_registered_model_alias(name="AirQualityForecaster", alias="previous", version=prod_info.version)
        else:
            print(f"--> Candidate ({best['name']}) (Test MAE: {cand_test_mae:.3f}) kém hơn Prod hiện tại ({prod_name}) (Test MAE: {prod_test_mae:.3f}). Giữ nguyên @production cũ.")
    except Exception:
        client.set_registered_model_alias(name="AirQualityForecaster", alias="production", version=registered.version)


def save_artifacts(best):
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": best["model"],
        "model_name": best["name"],
        "model_type": best["type"],
        "features": best["features"],
        "targets": TARGETS,
        "horizon": HORIZON,
        **best["extra"],
    }
    joblib.dump(bundle, MODEL_PATH)
    best["test_metrics"].to_csv(ARTIFACT_DIR / "test_metrics.csv", index=False)


def train():
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXP_NAME)
    client = MlflowClient()

    raw_df = load_df()
    tab_df = prepare_tabular_data(raw_df) if TABULAR_MODELS else None
    dl_df = prepare_sequence_data(raw_df) if DL_MODELS else None

    results = []
    if tab_df is not None:
        results.extend(run_tabular_model(name, est, tab_df) for name, est in build_tabular_models().items())
    if dl_df is not None:
        results.extend(run_dl_model(name, model, dl_df) for name, model in build_dl_models(dl_df).items())

    best = min(results, key=lambda r: r["val_score"])
    register_and_promote(client, best, tab_df, dl_df)
    save_artifacts(best)

    print(f"\nChampion Model: {best['name']} (Test MAE: {best['test_metrics']['mae'].mean():.3f})")
    print(best["test_metrics"])


if __name__ == "__main__":
    train()
