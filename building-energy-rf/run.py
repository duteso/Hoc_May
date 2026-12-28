"""Chạy toàn bộ thực nghiệm từ thư mục building-energy-rf."""

import json

import joblib
import pandas as pd

from src.experiments import compare_models, evaluate_new_shapes, explain_forest
from src.preprocess import GEOMETRY, preprocessing
from src.train import RANDOM_STATE, RESULTS_DIR, TEST_SIZE, train_model
from src.tuning import N_FOLDS, tune_forest


def save_table(table, filename):
    table.to_csv(
        RESULTS_DIR / filename, index=False, float_format="%.8f", na_rep="unlimited"
    )


def main():
    print("1/5 · Đọc dữ liệu và chia mẫu")
    split = preprocessing(test_size=TEST_SIZE, random_state=RANDOM_STATE)
    X_train, X_test, y_train, y_test = split
    RESULTS_DIR.mkdir(exist_ok=True)

    print("2/5 · Chọn tham số bằng kiểm định chéo trên tập huấn luyện")
    ranking, params = tune_forest(X_train, y_train, RANDOM_STATE)
    save_table(ranking, "tuning.csv")
    print("Tham số được chọn:", params)

    print("3/5 · Huấn luyện và so sánh trên cùng tập kiểm tra")
    baseline, _, _ = train_model(split)
    models, scores, predictions = compare_models(split, baseline, params, RANDOM_STATE)
    save_table(scores, "comparison.csv")
    save_table(predictions, "comparison_predictions.csv")
    tuned = models["rf_tuned"]
    joblib.dump(models["rf_separate"], RESULTS_DIR / "random_forest_separate.pkl", compress=3)
    joblib.dump(tuned, RESULTS_DIR / "random_forest_tuned.pkl", compress=3)
    print(scores[scores["split"] == "test"].round(4).to_string(index=False))

    print("4/5 · Kiểm tra trên từng nhóm hình học chưa gặp")
    X = pd.concat([X_train, X_test]).sort_index()
    y = pd.concat([y_train, y_test]).sort_index()
    summary, details = evaluate_new_shapes(X, y, baseline, RANDOM_STATE)
    save_table(summary, "group_metrics.csv")
    save_table(details, "group_details.csv")
    print(summary.round(4).to_string(index=False))

    print("5/5 · Đo độ quan trọng và vẽ biểu đồ")
    importance = explain_forest(tuned, X_test, y_test, RANDOM_STATE)
    save_table(importance, "permutation_importance.csv")
    config = {
        "cv_folds": N_FOLDS,
        "selection": "mean of validation RMSE across targets and folds",
        "candidate_count": len(ranking),
        "best_cv_rmse": ranking.iloc[0]["mean_rmse"],
        "parameters": tuned.get_params(),
        "grouping_features": GEOMETRY,
        "input_ranges": X_train.agg(["min", "max"]).to_dict(),
    }
    path = RESULTS_DIR / "experiment_config.json"
    path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    from src.plots import plot_results

    plot_results(RESULTS_DIR)
    print("Đã lưu kết quả tại", RESULTS_DIR)


if __name__ == "__main__":
    main()
