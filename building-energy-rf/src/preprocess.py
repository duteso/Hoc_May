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


def preprocessing(data_path=DATA_PATH, test_size=0.2, random_state=42):
    """Đọc, làm sạch và chia dữ liệu thành tập huấn luyện, kiểm tra."""

    # Bước 1: Đọc dữ liệu và loại bỏ dòng/cột hoàn toàn rỗng.
    df = pd.read_excel(data_path, engine="openpyxl")
    df = df.dropna(axis=0, how="all").dropna(axis=1, how="all")

    print("Kich thuoc du lieu ban dau:", df.shape)

    # Bước 2: Kiểm tra tên cột và chuyển dữ liệu về dạng số.
    columns = FEATURES + TARGETS
    missing_columns = [col for col in columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Thieu cot du lieu: {missing_columns}")

    df = df[columns].copy()
    df = df.apply(pd.to_numeric, errors="raise")
    df = df.replace([np.inf, -np.inf], np.nan)

    # Bước 3: Kiểm tra và loại bỏ dòng thiếu dữ liệu, dòng trùng lặp.
    print("\nSo gia tri thieu theo cot:")
    print(df.isna().sum())
    print("\nSo dong trung lap:", df.duplicated().sum())

    before = len(df)
    df = df.dropna().drop_duplicates().reset_index(drop=True)
    print("So dong da loai bo:", before - len(df))

    if df.empty:
        raise ValueError("Khong con du lieu hop le sau khi lam sach.")

    # Bước 4: Tách 8 đặc trưng đầu vào X và 2 biến mục tiêu y.
    X = df[FEATURES]
    y = df[TARGETS]

    # Bước 5: Chia tập train/test (80%/20% mặc định).
    # Random Forest không cần MinMaxScaler hoặc StandardScaler.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    print("\nKich thuoc sau khi chia du lieu:")
    print("X_train:", X_train.shape)
    print("X_test: ", X_test.shape)
    print("y_train:", y_train.shape)
    print("y_test: ", y_test.shape)

    return X_train, X_test, y_train, y_test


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
    parser.add_argument("--plot", action="store_true", help="Hien thi boxplot")
    args = parser.parse_args()

    X_train, X_test, y_train, y_test = preprocessing()

    print("\n5 dong dau cua X_train:")
    print(X_train.head())
    print("\n5 dong dau cua y_train:")
    print(y_train.head())

    if args.plot:
        # Ghép lại để khảo sát toàn bộ dữ liệu đã làm sạch.
        df = pd.concat([
            pd.concat([X_train, y_train], axis=1),
            pd.concat([X_test, y_test], axis=1),
        ])
        show_boxplots(df)
