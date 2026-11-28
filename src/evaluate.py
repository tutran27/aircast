import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import TARGETS


def evaluate(y_true, y_pred) -> pd.DataFrame:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    results = []

    for i, target in enumerate(TARGETS):
        actual = y_true[:, i]
        pred = y_pred[:, i]

        results.append({
            "target": target,
            "mae": mean_absolute_error(actual, pred),
            "rmse": np.sqrt(mean_squared_error(actual, pred)),
            "r2": r2_score(actual, pred),
        })

    return pd.DataFrame(results)
