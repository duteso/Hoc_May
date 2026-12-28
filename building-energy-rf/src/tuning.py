"""Chọn số cây và độ sâu chỉ từ tập huấn luyện."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold


TREE_COUNTS = [10, 50, 100, 200, 300, 500]
DEPTHS = list(range(2, 21)) + [None]
N_FOLDS = 5


def tune_forest(X_train, y_train, seed, counts=TREE_COUNTS, depths=DEPTHS):
    """Trả về bảng xếp hạng và cấu hình thắng theo RMSE trung bình."""
    folds = KFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    rows = []

    for depth in depths:
        print(f"  Đang thử độ sâu {depth}...", flush=True)
        scores = {count: [] for count in counts}

        for fit_idx, valid_idx in folds.split(X_train):
            X_fit = X_train.iloc[fit_idx]
            y_fit = y_train.iloc[fit_idx]
            X_valid = X_train.iloc[valid_idx]
            y_valid = y_train.iloc[valid_idx]

            # Trong cùng một lượt và cùng độ sâu, giữ cây cũ rồi thêm cây mới.
            # Sang lượt khác phải tạo rừng mới để tránh dùng lại dữ liệu.
            forest = RandomForestRegressor(
                max_depth=depth, warm_start=True, random_state=seed, n_jobs=1
            )
            for count in sorted(counts):
                forest.set_params(n_estimators=count)
                forest.fit(X_fit, y_fit)
                predicted = forest.predict(X_valid)
                errors = root_mean_squared_error(
                    y_valid, predicted, multioutput="raw_values"
                )
                scores[count].append(errors)

        for count, errors in scores.items():
            # Mỗi hàng là một lượt, hai cột lần lượt là tải sưởi và làm mát.
            mean_by_target = np.mean(errors, axis=0)
            mean_by_fold = np.mean(errors, axis=1)
            rows.append({
                "n_estimators": count,
                "max_depth": depth,
                "rmse_heating": mean_by_target[0],
                "rmse_cooling": mean_by_target[1],
                "mean_rmse": mean_by_fold.mean(),
                "std_rmse": mean_by_fold.std(),
            })

    # Nếu bằng điểm, ưu tiên ít cây rồi đến độ sâu nhỏ hơn.
    rows.sort(key=lambda row: (
        row["mean_rmse"], row["n_estimators"], row["max_depth"] or np.inf
    ))
    best = rows[0]
    params = {"n_estimators": best["n_estimators"], "max_depth": best["max_depth"]}
    ranking = pd.DataFrame(rows)
    ranking["max_depth"] = ranking["max_depth"].astype("Int64")
    return ranking, params
