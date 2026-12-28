from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "ENB2012_data.xlsx"

FEATURES = [
    "do_dac_tuong_doi",
    "dien_tich_be_mat",
    "dien_tich_tuong",
    "dien_tich_mai",
    "chieu_cao_tong_the",
    "huong_nha",
    "dien_tich_kinh",
    "phan_bo_dien_tich_kinh",
]

TARGETS = ["tai_suoi_am", "tai_lam_mat"]


UCI_COLUMNS = [f"X{i}" for i in range(1, 9)] + ["Y1", "Y2"]
COLUMN_NAMES = dict(zip(UCI_COLUMNS, FEATURES + TARGETS))
GEOMETRY = FEATURES[:5]


def numeric_columns(df, columns):
    """Chấp nhận tiêu đề X1…Y2 của UCI hoặc tên tiếng Việt trong dự án."""
    df = df.rename(columns=COLUMN_NAMES)
    if df.columns.duplicated().any():
        raise ValueError("Có nhiều cột cùng tên sau khi đổi tên.")

    missing = [name for name in columns if name not in df.columns]
    if missing:
        raise ValueError(f"Thiếu cột dữ liệu: {missing}")

    values = df[columns].apply(pd.to_numeric, errors="raise")
    return values.replace([np.inf, -np.inf], np.nan)


def load_data(data_path=DATA_PATH):
    """Đọc Excel, làm sạch và đánh lại chỉ số mẫu từ 0."""
    raw = pd.read_excel(data_path, engine="openpyxl")
    raw = raw.dropna(how="all").dropna(axis=1, how="all")
    values = numeric_columns(raw, FEATURES + TARGETS)
    complete = values.dropna()
    data = complete.drop_duplicates().reset_index(drop=True)
    print(f"Loại {len(values) - len(complete)} dòng thiếu hoặc vô hạn, "
          f"{len(complete) - len(data)} dòng trùng. Còn {len(data)} mẫu.")
    if data.empty:
        raise ValueError("Không còn dữ liệu hợp lệ sau khi làm sạch.")
    return data


def preprocessing(data_path=DATA_PATH, test_size=0.2, random_state=42):
    """Giữ nguyên tỉ lệ và thứ tự chia của mô hình cơ sở."""
    data = load_data(data_path)
    X = data[FEATURES]
    y = data[TARGETS]
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def show_boxplots(df):
    """Hiển thị biểu đồ hộp để khảo sát phân bố và ngoại lệ."""
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(len(df.columns), 1, figsize=(7, 18), dpi=95)
    for i, col in enumerate(df.columns):
        axs[i].boxplot(df[col].dropna(), vert=False)
        axs[i].set_ylabel(col)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot", action="store_true", help="Hiển thị biểu đồ hộp")
    args = parser.parse_args()

    X_train, X_test, y_train, y_test = preprocessing()

    print("\nKích thước X_train, X_test:", X_train.shape, X_test.shape)
    print("5 dòng đầu của X_train:")
    print(X_train.head())
    print("\n5 dòng đầu của y_train:")
    print(y_train.head())

    if args.plot:
        # Ghép lại để khảo sát toàn bộ dữ liệu đã làm sạch.
        df = pd.concat([
            pd.concat([X_train, y_train], axis=1),
            pd.concat([X_test, y_test], axis=1),
        ])
        show_boxplots(df)
