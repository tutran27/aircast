import time
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.multioutput import MultiOutputRegressor

from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

from src.config import ARTIFACT_DIR, HORIZON, MODEL_PATH, TARGETS, TRACKING_URI, EXP_NAME, TABULAR_MODELS, DL_MODELS
from src.evaluate import evaluate
from src.features import add_all_features, split_xy
from src.storage import load_df 

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient

from src.config import SEQUENCE_WINDOW, TARGETS
from sklearn.preprocessing import StandardScaler

from models.lstm import LSTMModel, SequenceDataset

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
    mlflow.log_metrics(
        {
            "mae": metrics["mae"].mean(),
            "mse": metrics["mse"].mean(),
            "r2": metrics["r2"].mean(),
            "training_time": training_time,
        }
    )

def train():
    
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXP_NAME)
    client = MlflowClient()

    raw_df = load_df()
    df = add_all_features(raw_df)

    train_df, val_df, test_df = temporal_split(df)

    X_train, Y_train = split_xy(train_df)
    X_val, Y_val = split_xy(val_df)
    X_test, Y_test = split_xy(test_df)

    X_train = X_train.astype("float32")
    Y_train = Y_train.astype("float32")
    X_val = X_val.astype("float32")
    Y_val = Y_val.astype("float32")
    X_test = X_test.astype("float32")
    Y_test = Y_test.astype("float32")

    models = {
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=0.5)),
        "random_forest": RandomForestRegressor(
            n_estimators=300,
            max_depth=4,
            min_samples_leaf=3,
            n_jobs=2,
            random_state=42,
        ),
        "xgboost": make_pipeline(StandardScaler(), XGBRegressor(
            n_estimators=300,
            max_depth=4,
            min_child_weight=3,
            n_jobs=2,
            random_state=42,
        )),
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
                )
                    }

    best_model = None
    best_name = None
    best_score = float("inf")
    best_model_info = None

    for name, estimator in models.items():
        with mlflow.start_run(run_name=f"{name}_training") as run:
            if name in TABULAR_MODELS:
                # Training
                start = time.perf_counter()
                estimator.fit(X_train, Y_train)
                training_time = time.perf_counter() - start
            else:
                # Deep Learning
                train_dataset = SequenceDataset(X_train, Y_train, SEQUENCE_WINDOW, device)
                val_dataset = SequenceDataset(X_val, Y_val, SEQUENCE_WINDOW, device)
                test_dataset = SequenceDataset(X_test, Y_test, SEQUENCE_WINDOW, device)

                
            # Evaluation on Validation Set
            predictions = np.maximum(estimator.predict(X_val), 0)
            metrics = evaluate(Y_val, predictions)
            val_score = metrics["mae"].mean()

            # Log metrics
            ml_logs_metrics(metrics, training_time)
            # Log model
            model_info = mlflow.sklearn.log_model(
                            sk_model=estimator,
                            name="model",
                            input_example=X_train.head(5),
                            signature=mlflow.models.infer_signature(X_train, Y_train),
                            skops_trusted_types=[
                                "sklearn.tree._tree.Tree",
                                "xgboost.core.Booster",
                                "xgboost.sklearn.XGBRegressor",
                                "collections.OrderedDict",
                                "lightgbm.basic.Booster",
                                "lightgbm.sklearn.LGBMRegressor",
                            ],   
                        )

            print(f"\nModel: {name} (Training time: {training_time:.2f}s, Val MAE: {val_score:.3f})")
            print(metrics)

            if val_score < best_score:
                best_score = val_score
                best_model = estimator
                best_name = name
                best_model_info = model_info

    # Đánh giá champion trên tập Test độc lập
    test_predictions = np.maximum(best_model.predict(X_test), 0)
    test_metrics = evaluate(Y_test, test_predictions)

    best_model_info = mlflow.register_model(
        model_uri=best_model_info.model_uri,
        name="AirQualityForecaster",
    )
    client.set_model_version_tag(name="AirQualityForecaster", 
                                version=best_model_info.version, 
                                key="model_name", 
                                value=best_name)
    client.set_model_version_tag(name="AirQualityForecaster", 
                                version=best_model_info.version, 
                                key="best_MAE_score", 
                                value=str(round(best_score, 3)))
    client.set_registered_model_alias(name="AirQualityForecaster", 
                                alias="candidate", 
                                version=best_model_info.version)
    
    try:
        current_prod_model_info = client.get_model_version_by_alias("AirQualityForecaster", "production")
        current_prod_model = mlflow.pyfunc.load_model("models:/AirQualityForecaster@production")
        prod_predict = np.maximum(current_prod_model.predict(X_test), 0)
        prod_metrics = evaluate(Y_test, prod_predict)

        if prod_metrics["mae"].mean() < test_metrics["mae"].mean():
            client.set_registered_model_alias(name="AirQualityForecaster", 
                                                alias="production", 
                                                version=best_model_info.version)
            client.set_registered_model_alias(name="AirQualityForecaster", 
                                                alias="previous", 
                                                version=current_prod_model_info.version)

        else:
            print(f"--> Candidate ({best_name}) (Test MAE: {test_metrics['mae'].mean():.3f}) kém hơn Prod hiện tại ({current_prod_model_info.model_name}) (Test MAE: {prod_metrics['mae'].mean():.3f}). Giữ nguyên @production cũ.")
    except Exception:
        client.set_registered_model_alias(name="AirQualityForecaster", 
                                alias="production", 
                                version=best_model_info.version)

    # Lưu model artifact và kết quả
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": best_model,
            "model_name": best_name,
            "features": X_train.columns.tolist(),
            "targets": TARGETS,
            "horizon": HORIZON,
        },
        MODEL_PATH,
    )

    test_metrics.to_csv(ARTIFACT_DIR / "test_metrics.csv", index=False)

    print(f"\nChampion Model: {best_name} (Test MAE: {test_metrics['mae'].mean():.3f})")
    print(test_metrics)


if __name__ == "__main__":
    train()
