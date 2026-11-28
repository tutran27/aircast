import time
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import ARTIFACT_DIR, HORIZON, MODEL_PATH, TARGETS
from src.evaluate import evaluate
from src.features import add_all_features, split_xy
from src.storage import load_df as load_data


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


def train():
    raw_df = load_data()
    df = add_all_features(raw_df)

    train_df, val_df, test_df = temporal_split(df)

    X_train, Y_train = split_xy(train_df)
    X_val, Y_val = split_xy(val_df)
    X_test, Y_test = split_xy(test_df)

    models = {
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "random_forest": RandomForestRegressor(
            n_estimators=100,
            max_depth=12,
            min_samples_leaf=5,
            n_jobs=2,
            random_state=42,
        ),
    }

    best_model = None
    best_name = None
    best_score = float("inf")

    for name, estimator in models.items():
        start = time.perf_counter()
        estimator.fit(X_train, Y_train)
        training_time = time.perf_counter() - start

        predictions = np.maximum(estimator.predict(X_val), 0)
        metrics = evaluate(Y_val, predictions)
        val_score = metrics["mae"].mean()

        print(f"\nModel: {name} (Training time: {training_time:.2f}s, Val MAE: {val_score:.3f})")
        print(metrics)

        if val_score < best_score:
            best_score = val_score
            best_model = estimator
            best_name = name

    # Đánh giá champion trên tập Test độc lập
    test_predictions = np.maximum(best_model.predict(X_test), 0)
    test_metrics = evaluate(Y_test, test_predictions)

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
