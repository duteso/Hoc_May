import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    root_mean_squared_error,
    r2_score,
)


def evaluate_model(y_true, y_pred, split="test"):
    """Tính các chỉ số hồi quy riêng cho từng biến mục tiêu."""

    rows = []
    for i, target in enumerate(y_true.columns):
        actual = y_true[target]
        predicted = y_pred[:, i]
        rows.append({
            "split": split,
            "target": target,
            "MAE": mean_absolute_error(actual, predicted),
            "MSE": mean_squared_error(actual, predicted),
            "RMSE": root_mean_squared_error(actual, predicted),
            "R2": r2_score(actual, predicted),
        })

    return pd.DataFrame(rows)
