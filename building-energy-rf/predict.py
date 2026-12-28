"""Dự đoán từ CSV bằng rừng đã chọn, không cần huấn luyện lại."""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from src.preprocess import FEATURES, TARGETS, numeric_columns
from src.train import RESULTS_DIR


EXAMPLE = Path(__file__).resolve().parent / "data" / "vi_du.csv"


def validate_inputs(data):
    """Giữ nguyên số dòng để người dùng đối chiếu với tệp gốc."""
    X = numeric_columns(data, FEATURES)
    if X.empty or X.isna().any().any():
        raise ValueError("Tệp trống hoặc có đầu vào bị thiếu, vô hạn.")

    valid_codes = {"huong_nha": [2, 3, 4, 5], "phan_bo_dien_tich_kinh": range(6)}
    for column, codes in valid_codes.items():
        if not X[column].isin(codes).all():
            raise ValueError(f"{column} chỉ nhận các mã {list(codes)}.")
    return X


MODEL_FILES = {
    "tuned": "random_forest_tuned.pkl",
    "base": "random_forest.pkl",
    "separate": "random_forest_separate.pkl",
}


def predict_file(path, model_name="tuned"):
    X = validate_inputs(pd.read_csv(path))
    model_path = RESULTS_DIR / MODEL_FILES[model_name]
    config_path = RESULTS_DIR / "experiment_config.json"
    if not model_path.exists() or not config_path.exists():
        raise FileNotFoundError("Chạy python run.py trước để tạo mô hình và cấu hình.")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    for name, limits in config["input_ranges"].items():
        if not X[name].between(limits["min"], limits["max"]).all():
            print(f"Cảnh báo: {name} có giá trị ngoài khoảng huấn luyện.")

    # Chỉ nạp mô hình do chính dự án tạo ra tại máy này.
    model = joblib.load(model_path)
    predictions = model.predict(X)
    result = X.copy()
    for i, target in enumerate(TARGETS):
        result[f"{target}_du_doan"] = predictions[:, i]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, nargs="?", default=EXAMPLE, help="CSV đầu vào")
    parser.add_argument("--model", choices=MODEL_FILES, default="tuned",
                        help="tuned = đã chọn tham số, base = cơ sở, separate = hai rừng riêng")
    parser.add_argument("--output", type=Path, help="Tệp CSV mới để lưu dự đoán")
    args = parser.parse_args()
    try:
        result = predict_file(args.input, args.model)
        if args.output:
            result.to_csv(args.output, index=False, mode="x", encoding="utf-8-sig")
    except FileExistsError:
        parser.error("Tệp đầu ra đã tồn tại. Hãy chọn tên mới để tránh ghi đè.")
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print(result.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
