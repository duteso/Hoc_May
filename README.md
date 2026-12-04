# Dự đoán Hiệu suất Năng lượng Công trình bằng Random Forest Regression
*(Building Energy Performance Prediction Using Random Forest Regression)*

Dự án ứng dụng các thuật toán Học máy (Machine Learning) nhằm dự đoán mức tiêu thụ năng lượng của công trình kiến trúc dựa trên bộ dữ liệu **Energy Efficiency** từ UCI Machine Learning Repository. Bài toán được tách thành hai nhiệm vụ hồi quy độc lập cho **Tải sưởi ấm (Heating Load)** và **Tải làm mát (Cooling Load)**.

---

## 1. Tổng quan bài toán & Dữ liệu

* **Nguồn dữ liệu:** [UCI Machine Learning Repository - Energy Efficiency (Dataset #242)](https://archive.ics.uci.edu/dataset/242/energy%2Befficiency)
* **Quy mô:** 768 mẫu cấu hình tòa nhà mô phỏng từ phần mềm Autodesk Ecotect, bao gồm 8 đặc trưng hình học đầu vào và 2 biến mục tiêu đầu ra (dữ liệu sạch, không có giá trị khuyết thiếu hay bản ghi trùng lặp).

### Bảng ánh xạ biến số chuẩn hóa trong mã nguồn

| Ký hiệu gốc | Tên biến trong Code (Không dấu) | Tên đầy đủ | Vai trò |
| :--- | :--- | :--- | :--- |
| `X1` | `do_dac_tuong_doi` | Độ đặc tương đối (Relative Compactness) | Đặc trưng đầu vào (Feature) |
| `X2` | `dien_tich_be_mat` | Diện tích bề mặt (Surface Area) | Đặc trưng đầu vào (Feature) |
| `X3` | `dien_tich_tuong` | Diện tích tường (Wall Area) | Đặc trưng đầu vào (Feature) |
| `X4` | `dien_tich_mai` | Diện tích mái (Roof Area) | Đặc trưng đầu vào (Feature) |
| `X5` | `chieu_cao_tong_the` | Chiều cao tổng thể (Overall Height) | Đặc trưng đầu vào (Feature) |
| `X6` | `huong_nha` | Hướng nhà (Orientation) | Đặc trưng đầu vào (Feature) |
| `X7` | `dien_tich_kinh` | Diện tích kính (Glazing Area) | Đặc trưng đầu vào (Feature) |
| `X8` | `phan_bo_dien_tich_kinh` | Phân bố diện tích kính (Glazing Area Distribution) | Đặc trưng đầu vào (Feature) |
| `Y1` | `tai_suoi_am` | Tải sưởi ấm (Heating Load) | Biến mục tiêu 1 (Target 1) |
| `Y2` | `tai_lam_mat` | Tải làm mát (Cooling Load) | Biến mục tiêu 2 (Target 2) |

---

## 2. Phát hiện từ Khám phá Dữ liệu (EDA) & Cơ sở lựa chọn mô hình

Qua quá trình phân tích khám phá dữ liệu (EDA), dự án rút ra 3 đặc điểm cốt lõi quyết định hiệu năng của các thuật toán:

1. **Hiện tượng đa cộng tuyến nghiêm trọng (Multicollinearity):**
   * Cặp đặc trưng `do_dac_tuong_doi` ($X_1$) và `dien_tich_be_mat` ($X_2$) có tương quan nghịch gần như tuyệt đối ($r = -0.99$); cặp `chieu_cao_tong_the` ($X_5$) và `dien_tich_mai` ($X_4$) có tương quan $r = -0.86$.
   * **Hệ quả toán học:** Đa cộng tuyến khiến ma trận $\mathbf{X}^T\mathbf{X}$ trong phương pháp bình phương tối thiểu (OLS) của **Linear Regression** bị gần suy biến, làm phương sai của các trọng số ($w_i$) tăng cao và thiếu ổn định. Ngược lại, **CART** và **Random Forest** tìm ngưỡng chia nhánh trên từng đặc trưng độc lập tại mỗi nút nên hoàn toàn miễn nhiễm với đa cộng tuyến.
2. **Tính phân cụm hai đỉnh (Bimodal) và phi tuyến:**
   * Biến `chieu_cao_tong_the` chỉ nhận hai giá trị rời rạc (`3.5m` và `7.0m`), chia dữ liệu thành hai cụm tách biệt rõ rệt. Cấu trúc rẽ nhánh `if-else` của cây quyết định xử lý tốt các bước nhảy phi tuyến này hơn so với siêu phẳng của hồi quy tuyến tính.
3. **Tách biệt hai nhiệm vụ dự đoán:**
   * Dù `tai_suoi_am` và `tai_lam_mat` có tương quan thuận cao ($r = 0.98$), khoảng phân phối và mức độ nhạy cảm với diện tích kính ($X_7$) hay hướng nhà ($X_6$) là khác nhau. Huấn luyện hai mô hình độc lập giúp tối ưu hóa cấu trúc cây cho từng mục tiêu.

---

## 3. Lộ trình triển khai & Phương pháp luận

Dự án được tổ chức thành 5 giai đoạn thực nghiệm khép kín:

1. **Khám phá & Thấu hiểu dữ liệu (EDA):** Làm sạch cột rỗng, chuẩn hóa tên biến, kiểm tra thống kê mô tả, vẽ ma trận tương quan (Heatmap), biểu đồ phân phối (Histogram/Boxplot) và biểu đồ phân tán (Scatter plot).
2. **Tiền xử lý & Phân chia tập dữ liệu:** Chia cố định tập dữ liệu theo tỷ lệ **80% Huấn luyện (614 mẫu) – 20% Kiểm thử (154 mẫu)** với `random_state=42` để đảm bảo tính công bằng khi đối chiếu giữa các mô hình.
3. **Xây dựng mô hình cơ sở (Baseline Models):** Triển khai song song cho cả $Y_1$ và $Y_2$ trên 3 thuật toán:
   * **Linear Regression:** Mốc tham chiếu tuyến tính.
   * **CART Regressor:** Cây quyết định hồi quy đơn lẻ (dễ gặp hiện tượng *overfitting* khi không giới hạn độ sâu).
   * **Random Forest Regressor:** Mô hình học tập kết hợp (Ensemble - Bagging) trọng tâm.
4. **Khảo sát siêu tham số (Hyperparameter Tuning):** Đánh giá sự hội tụ sai số và kiểm soát quá khớp thông qua việc khảo sát hai siêu tham số quan trọng:
   * Số lượng cây trong rừng: `n_estimators` $\in \{10, 50, 100, 200, 300, 500\}$.
   * Độ sâu tối đa của cây: `max_depth` $\in [2, 20]$ và `None`.
5. **Đánh giá & Rút trích tri thức:** Đối chiếu hiệu năng qua bộ 3 chỉ số **MAE**, **RMSE**, **$R^2$** trên cả hai tập Train/Test và trích xuất mức độ quan trọng của từng đặc trưng hình học (`feature_importances_`).

---

## 4. Cấu trúc thư mục dự án

```text
building-energy-rf/
├── data/
│   └── ENB2012_data.xlsx             # Dữ liệu gốc tải từ UCI Machine Learning Repository
├── notebooks/
│   ├── 01_eda.ipynb                  # Notebook khám phá dữ liệu & trực quan hóa
│   └── 02_modeling_tuning.ipynb      # Notebook huấn luyện, so sánh & tinh chỉnh siêu tham số
├── src/
│   ├── preprocess.py                 # Đọc dữ liệu, đổi tên cột và chia tập Train/Test 80/20
│   ├── train.py                      # Huấn luyện 3 mô hình & khảo sát siêu tham số
│   └── evaluate.py                   # Tính toán MAE, RMSE, R2 và xuất biểu đồ đánh giá
├── results/
│   ├── 00_descriptive_stats.csv      # Bảng thống kê mô tả dữ liệu
│   ├── 01_correlation_heatmap.png    # Ma trận tương quan Pearson
│   ├── 02_target_distributions.png   # Biểu đồ phân phối của tai_suoi_am & tai_lam_mat
│   └── 03_feature_vs_targets.png     # Biểu đồ phân tán giữa đặc trưng chính và biến mục tiêu
├── requirements.txt                  # Danh sách các thư viện Python cần thiết
└── README.md                         # Tài liệu tổng quan và hướng dẫn dự án
```

---

## 5. Hướng dẫn cài đặt và chạy dự án

### Yêu cầu môi trường
* Python 3.9 trở lên
* Các thư viện chính: `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `openpyxl`

### Các bước thực hiện

1. **Clone repository về máy:**
   ```bash
   git clone https://github.com/<username>/building-energy-rf.git
   cd building-energy-rf
   ```

2. **Tạo môi trường ảo và cài đặt thư viện:**
   ```bash
   python -m venv venv
   source venv/bin/activate        # Trên Linux/macOS
   venv\Scripts\activate           # Trên Windows

   pip install -r requirements.txt
   ```

3. **Chạy thực nghiệm:**
   * Mở và chạy lần lượt các notebook trong thư mục `notebooks/` (`01_eda.ipynb` $\rightarrow$ `02_modeling_tuning.ipynb`) để xem chi tiết biểu đồ và phân tích từng bước.
   * Hoặc chạy trực tiếp pipeline qua dòng lệnh:
     ```bash
     python src/train.py
     ```

---

## 6. Bảng tổng hợp kết quả thực nghiệm *(Cập nhật sau khi chạy mô hình)*

| Biến mục tiêu | Mô hình | MAE (Test) | RMSE (Test) | $R^2$ (Test) |
| :--- | :--- | :---: | :---: | :---: |
| **Tải sưởi ấm (`tai_suoi_am`)** | Linear Regression | — | — | — |
| | CART Regressor | — | — | — |
| | **Random Forest Regressor (Tối ưu)** | — | — | — |
| **Tải làm mát (`tai_lam_mat`)** | Linear Regression | — | — | — |
| | CART Regressor | — | — | — |
| | **Random Forest Regressor (Tối ưu)** | — | — | — |

---

## 7. Tài liệu tham khảo (Chuẩn Q1/Q2)

1. **Tsanas, A., & Xifara, A. (2012).** *Accurate quantitative estimation of energy performance of residential buildings using statistical machine learning tools*. Energy and Buildings, 49, 560–567. DOI: `10.1016/j.enbuild.2012.03.003` *(Q1)*
2. **Chou, J. S., & Bui, D. K. (2014).** *Modeling heating and cooling loads by artificial intelligence for energy-efficient building design*. Energy and Buildings, 82, 437–446. DOI: `10.1016/j.enbuild.2014.07.036` *(Q1)*
3. **Wang, Z., Wang, Y., Zeng, R., Srinivasan, R. S., & Ahrentzen, S. (2018).** *Random Forest based hourly building energy prediction*. Energy and Buildings, 171, 11–25. DOI: `10.1016/j.enbuild.2018.04.008` *(Q1)*
4. **Moayedi, H., et al. (2019).** *Predicting Heating and Cooling Loads in Energy-Efficient Buildings Using Two Hybrid Intelligent Models*. Applied Sciences, 9(17), 3543. DOI: `10.3390/app9173543` *(Q2)*
5. **Vu, V. S., Nguyen, T. H. N., et al. (2022).** *The use of statistical and machine learning tools to accurately quantify the energy performance of residential buildings*. PeerJ Computer Science, 8, e856. DOI: `10.7717/peerj-cs.856` *(Q2)*
6. **Shabbir, N., Usman, M., et al. (2022).** *Building Heating and Cooling Load Prediction Using Ensemble Machine Learning Model*. Sensors, 22(19), 7692. DOI: `10.3390/s22197692` *(Q1/Q2)*
