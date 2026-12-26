from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from preprocess import preprocessing
import joblib


def train_model():

    # Tiền xử lý dữ liệu
    X_train, X_test, y_train, y_test = preprocessing()

    # Khởi tạo mô hình
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=-1
    )

    # Huấn luyện mô hình
    print("Dang huan luyen mo hinh...")
    model.fit(X_train, y_train)
    print("Huan luyen thanh cong!")

    # Dự đoán
    y_pred = model.predict(X_test)

    print("5 ket qua du doan dau tien:")
    print(y_pred[:5])

    # Lưu mô hình
    results_dir = Path(__file__).resolve().parents[1] / "results"
    results_dir.mkdir(exist_ok=True)

    joblib.dump(model, results_dir / "random_forest.pkl")

    return model, y_test, y_pred


if __name__ == "__main__":
    train_model()