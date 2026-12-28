"""Minh họa cách một rừng hồi quy dự đoán mẫu đầu tiên của vi_du.csv."""

import joblib
import numpy as np
import pandas as pd

from predict import EXAMPLE, MODEL_FILES, validate_inputs
from src.preprocess import FEATURES
from src.train import RESULTS_DIR


def show_path(tree, sample):
    """Đi từ nút gốc đến lá của cây thứ nhất theo đúng ngưỡng đã học."""
    structure = tree.tree_
    node = 0
    while structure.children_left[node] != structure.children_right[node]:
        column = structure.feature[node]
        value = sample[0, column]
        threshold = structure.threshold[node]
        if value <= threshold:
            print(f"  {FEATURES[column]} = {value:g} ≤ {threshold:g} → trái")
            node = structure.children_left[node]
        else:
            print(f"  {FEATURES[column]} = {value:g} > {threshold:g} → phải")
            node = structure.children_right[node]
    print(f"  Đến lá số {node}.")


def main():
    path = RESULTS_DIR / MODEL_FILES["tuned"]
    if not path.exists():
        raise SystemExit("Chạy python run.py trước để tạo rừng đã chọn.")

    forest = joblib.load(path)
    X = validate_inputs(pd.read_csv(EXAMPLE)).head(1)
    # Mỗi cây của scikit-learn nhận ma trận số, còn rừng nhận bảng có tên cột.
    sample = X.to_numpy(dtype=np.float32)
    print("1. Đường đi trong cây thứ nhất")
    show_path(forest.estimators_[0], sample)

    print("2. Dự đoán của 5 cây đầu, theo thứ tự tải sưởi và tải làm mát")
    predictions = []
    for number, tree in enumerate(forest.estimators_, start=1):
        pair = tree.predict(sample)[0]
        predictions.append(pair)
        if number <= 5:
            print(f"  Cây {number}: {pair[0]:.4f} và {pair[1]:.4f}")

    average = np.mean(predictions, axis=0)
    print(f"3. Trung bình của cả {len(predictions)} cây")
    print(f"  Tải sưởi ấm = {average[0]:.4f}")
    print(f"  Tải làm mát = {average[1]:.4f}")
    np.testing.assert_allclose(average, forest.predict(X)[0])
    print("Kết quả trùng với forest.predict().")


if __name__ == "__main__":
    main()
