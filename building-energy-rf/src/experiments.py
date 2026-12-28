"""So sánh các mô hình và kiểm tra trên hình dạng chưa từng gặp."""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

from .evaluate import evaluate_model
from .preprocess import GEOMETRY, TARGETS


def reference_models(baseline, seed):
    """Bốn phương án cố định trước khi chọn tham số."""
    # Mã hướng 4 không có nghĩa là gấp đôi hướng 2.
    categories = ["huong_nha", "phan_bo_dien_tich_kinh"]
    encoder = ColumnTransformer(
        [("categories", OneHotEncoder(handle_unknown="ignore"), categories)],
        remainder="passthrough",
    )
    linear = make_pipeline(encoder, LinearRegression())
    tree = DecisionTreeRegressor(random_state=seed)
    # Mỗi mục tiêu có một rừng riêng với cùng tham số như rừng cơ sở.
    separate = MultiOutputRegressor(clone(baseline))
    return {"linear": linear, "cart": tree, "rf_base": baseline, "rf_separate": separate}


def compare_models(split, baseline, best_params, seed):
    """Dùng đúng cùng những dòng train và test cho mọi mô hình."""
    X_train, X_test, y_train, y_test = split
    models = reference_models(baseline, seed)
    tuned = RandomForestRegressor(**best_params, random_state=seed, n_jobs=1)
    models["rf_tuned"] = tuned
    metrics = []
    predictions = []

    for name, model in models.items():
        if name != "rf_base":  # Rừng cơ sở đã được huấn luyện trong train_model.
            model.fit(X_train, y_train)
        train_pred = model.predict(X_train)
        test_pred = model.predict(X_test)
        train_scores = evaluate_model(y_train, train_pred, "train")
        test_scores = evaluate_model(y_test, test_pred, "test")
        metrics.append(pd.concat([train_scores, test_scores]).assign(model=name))

        samples = pd.DataFrame({"sample_index": y_test.index, "model": name})
        for column, target in enumerate(TARGETS):
            samples[f"{target}_actual"] = y_test[target].to_numpy()
            samples[f"{target}_predicted"] = test_pred[:, column]
        predictions.append(samples)

    scores = pd.concat(metrics, ignore_index=True)
    samples = pd.concat(predictions, ignore_index=True)
    return models, scores, samples


def geometry_splits(X):
    """Mỗi lượt giữ lại toàn bộ các dòng trùng bộ năm thuộc tính hình học."""
    groups = X.groupby(GEOMETRY).ngroup()
    return LeaveOneGroupOut().split(X, groups=groups)


def evaluate_new_shapes(X, y, baseline, seed):
    """Gộp dự đoán ngoài mẫu của 12 lượt rồi mới tính điểm chung."""
    summaries = []
    details = []
    # Không dùng tham số chọn trên 614 mẫu vì có thể đã thấy nhóm đang kiểm tra.
    for name, template in reference_models(baseline, seed).items():
        predictions = np.empty(y.shape)
        for fit_idx, test_idx in geometry_splits(X):
            model = clone(template)
            model.fit(X.iloc[fit_idx], y.iloc[fit_idx])
            predicted = model.predict(X.iloc[test_idx])
            predictions[test_idx] = predicted

            scores = evaluate_model(y.iloc[test_idx], predicted, "held_out_shape")
            scores["model"] = name
            scores["samples"] = len(test_idx)
            for feature in GEOMETRY:
                scores[feature] = X.iloc[test_idx[0]][feature]
            details.append(scores)

        summary = evaluate_model(y, predictions, "all_held_out_shapes")
        summary["model"] = name
        summaries.append(summary)

    return pd.concat(summaries, ignore_index=True), pd.concat(details, ignore_index=True)


def negative_rmse(model, X, y):
    """Điểm càng cao càng tốt nên dùng số đối của RMSE."""
    errors = root_mean_squared_error(y, model.predict(X), multioutput="raw_values")
    return dict(zip(TARGETS, -errors))


def explain_forest(model, X_test, y_test, seed):
    """Đảo một cột mỗi lần và đo mức tăng RMSE của từng mục tiêu."""
    result = permutation_importance(
        model, X_test, y_test, scoring=negative_rmse, n_repeats=10,
        random_state=seed, n_jobs=1,
    )
    table = pd.DataFrame({"feature": X_test.columns, "mdi": model.feature_importances_})
    for target in TARGETS:
        table[f"{target}_increase"] = result[target].importances_mean
        table[f"{target}_std"] = result[target].importances_std
    return table.sort_values("mdi", ascending=False)
