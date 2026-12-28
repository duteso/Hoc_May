from pathlib import Path
import json

import joblib
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor

if __package__:
    from .preprocess import preprocessing, FEATURES, TARGETS
    from .evaluate import evaluate_model
else:
    from preprocess import preprocessing, FEATURES, TARGETS
    from evaluate import evaluate_model


RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
RANDOM_STATE = 42
TEST_SIZE = 0.2


def train_model(split=None):
    """Huấn luyện Random Forest hồi quy đa đầu ra và lưu kết quả."""

    # 1. Tiền xử lý và chia dữ liệu.
    if split is None:
        split = preprocessing(test_size=TEST_SIZE, random_state=RANDOM_STATE)
    X_train, X_test, y_train, y_test = split

    # 2. Khởi tạo mô hình cơ sở: 100 cây, chưa tối ưu siêu tham số.
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features=1.0,
        bootstrap=True,
        random_state=RANDOM_STATE,
        n_jobs=1,  # Tương thích cả môi trường hạn chế xử lý song song.
    )

    # 3. Chỉ huấn luyện trên tập train.
    print("\nĐang huấn luyện Random Forest...")
    model.fit(X_train, y_train)
    print("Huấn luyện thành công!")

    # 4. Dự đoán và đánh giá riêng từng biến mục tiêu.
    y_train_pred = model.predict(X_train)
    y_pred = model.predict(X_test)
    metrics = pd.concat([
        evaluate_model(y_train, y_train_pred, "train"),
        evaluate_model(y_test, y_pred, "test"),
    ], ignore_index=True)

    print("\nKết quả đánh giá:")
    print(metrics.to_string(index=False))

    # 5. Lưu các kết quả thực nghiệm phục vụ báo cáo.
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, RESULTS_DIR / "random_forest.pkl", compress=3)
    metrics.to_csv(RESULTS_DIR / "metrics.csv", index=False, float_format="%.8f")

    predictions = pd.DataFrame({"sample_index": y_test.index})
    for i, target in enumerate(TARGETS):
        predictions[f"{target}_actual"] = y_test[target].to_numpy()
        predictions[f"{target}_predicted"] = y_pred[:, i]
    predictions.to_csv(
        RESULTS_DIR / "predictions.csv", index=False, float_format="%.8f"
    )

    importance = pd.DataFrame({
        "feature": FEATURES,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)
    importance.to_csv(
        RESULTS_DIR / "feature_importance.csv", index=False, float_format="%.8f"
    )

    config = {
        "model": "RandomForestRegressor",
        "strategy": "multi_output_baseline",
        "features": FEATURES,
        "targets": TARGETS,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "parameters": model.get_params(),
        "scikit_learn_version": sklearn.__version__,
    }
    (RESULTS_DIR / "training_config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )

    print("\nĐã lưu mô hình và kết quả tại:", RESULTS_DIR)
    return model, y_test, y_pred


if __name__ == "__main__":
    train_model()
