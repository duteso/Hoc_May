# Dự đoán Hiệu suất Năng lượng Công trình bằng Random Forest Regression
*(Building Energy Performance Prediction Using Random Forest Regression)*

Dự án ứng dụng các thuật toán Học máy (Machine Learning) nhằm dự đoán mức tiêu thụ năng lượng của công trình kiến trúc dựa trên bộ dữ liệu **Energy Efficiency** từ UCI Machine Learning Repository. Bài toán có hai biến mục tiêu hồi quy là **Tải sưởi ấm (Heating Load)** và **Tải làm mát (Cooling Load)**.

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
   * Cặp đặc trưng `do_dac_tuong_doi` ($X_1$) và `dien_tich_be_mat` ($X_2$) có tương quan nghịch gần như tuyệt đối ($r = -0.99$); cặp `chieu_cao_tong_the` ($X_5$) và `dien_tich_mai` ($X_4$) có tương quan $r = -0.97$.
   * Diện tích bề mặt đúng bằng diện tích tường cộng hai lần diện tích mái trong dữ liệu này. Hệ số hồi quy riêng lẻ khó diễn giải khi các cột phụ thuộc tuyến tính. Cây vẫn có thể chia nhánh nhưng các cột liên quan có thể chia sẻ độ quan trọng.
2. **Tính phân cụm hai đỉnh (Bimodal) và phi tuyến:**
   * Biến `chieu_cao_tong_the` chỉ nhận hai giá trị rời rạc (`3.5m` và `7.0m`), chia dữ liệu thành hai cụm tách biệt rõ rệt. Cấu trúc rẽ nhánh `if-else` của cây quyết định xử lý tốt các bước nhảy phi tuyến này hơn so với siêu phẳng của hồi quy tuyến tính.
3. **Tách biệt hai nhiệm vụ dự đoán:**
   * Dù `tai_suoi_am` và `tai_lam_mat` có tương quan thuận cao ($r = 0.98$), khoảng phân phối và mức độ nhạy cảm với diện tích kính ($X_7$) hay hướng nhà ($X_6$) là khác nhau. Dự án so sánh một rừng dự đoán đồng thời hai tải với hai rừng học riêng từng tải.

---

## 3. Cách chạy và thứ tự đọc code

Trên máy đã có môi trường ảo, mở PowerShell trong thư mục `building-energy-rf` và chạy từ dòng `run.py`. Khi cài mới, mở PowerShell ở gốc kho mã có phiên bản này và dùng đầy đủ các lệnh dưới đây.

```powershell
cd building-energy-rf
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py
.\.venv\Scripts\python.exe explain.py
.\.venv\Scripts\python.exe predict.py --model separate
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Đã kiểm tra bằng Python 3.10.11 và scikit-learn 1.7.2. Trên Linux/macOS, dùng `.venv/bin/python`. Ba tệp mô hình được tạo cục bộ khi chạy `run.py` và được loại khỏi Git. Chỉ nạp mô hình do chính bạn tạo.

| Việc cần làm | Tệp nên đọc | Kết quả |
| --- | --- | --- |
| Xem các bước theo thứ tự | [run.py](building-energy-rf/run.py) | Chạy toàn bộ phần mô hình và đánh giá |
| Khảo sát dữ liệu | [01_eda.ipynb](building-energy-rf/notebooks/01_eda.ipynb) | Chạy riêng từ thư mục notebooks để tạo lại kết quả 00–03 |
| Đọc Excel, xử lý dòng lỗi, chia mẫu | [preprocess.py](building-energy-rf/src/preprocess.py) | 614 mẫu học, 154 mẫu kiểm tra, hạt giống 42 |
| Chạy nhanh rừng cơ sở | [train.py](building-energy-rf/src/train.py) | `python src/train.py` huấn luyện 100 cây, xuất các kết quả cơ sở |
| Tính sai số từng tải | [evaluate.py](building-energy-rf/src/evaluate.py) | MAE, MSE, RMSE và R² |
| Chọn số cây và độ sâu | [tuning.py](building-energy-rf/src/tuning.py) | 120 cấu hình, kiểm định chéo 5 phần trên tập học |
| So sánh và kiểm tra theo hình dạng | [experiments.py](building-energy-rf/src/experiments.py) | Điểm từng mô hình, dự đoán, ảnh hưởng của từng cột |
| Tạo lại hình từ CSV | [plots.py](building-energy-rf/src/plots.py) | `python src/plots.py` tạo hình 04–07 |
| Theo dõi một mẫu qua từng nút | [explain.py](building-energy-rf/explain.py) | Đường đi trong cây đầu tiên và kết quả trung bình 500 cây |
| Dự đoán cho CSV | [predict.py](building-energy-rf/predict.py) | Hai cột tải dự đoán đi kèm các đặc trưng đầu vào |

### Dự đoán dữ liệu mới

Sao chép [vi_du.csv](building-energy-rf/data/vi_du.csv) sang tệp mới, điền đủ tám đặc trưng, dùng dấu phẩy phân cách cột và dấu chấm thập phân. Chương trình cũng nhận tên cột X1 đến X8. Mã hướng từ 2 đến 5 và mã phân bố kính từ 0 đến 5 phải là số nguyên. Kiểm tra cảnh báo ngoài khoảng huấn luyện trước khi sử dụng kết quả.

```powershell
.\.venv\Scripts\python.exe predict.py data/vi_du.csv --model separate --output results/du_doan_moi.csv
```

Dùng `--model base` cho rừng cơ sở, `--model separate` cho hai rừng riêng hoặc `--model tuned` cho rừng được chọn bằng kiểm định chéo (mặc định). Bỏ `--output` để chỉ xem trên màn hình. Nếu tên đầu ra đã tồn tại, chương trình yêu cầu chọn tên khác.

## 4. Kết quả thực nghiệm

[Bản HTML mở ngoại tuyến](building-energy-rf/BaoCao_RandomForest.html) · [Đọc báo cáo phiên làm việc](building-energy-rf/BAO_CAO.md) · [Bảng so sánh](building-energy-rf/results/comparison.csv) · [Kết quả theo nhóm](building-energy-rf/results/group_metrics.csv)

| Phương án | RMSE sưởi, chia ngẫu nhiên | RMSE làm mát, chia ngẫu nhiên | RMSE sưởi, hình dạng mới | RMSE làm mát, hình dạng mới |
| --- | ---: | ---: | ---: | ---: |
| Tuyến tính | 2,8723 | 3,1198 | **4,7229** | **5,3042** |
| CART | 0,5953 | 2,3202 | 9,8707 | 9,4486 |
| Rừng cơ sở | 0,4966 | 1,9065 | 5,8791 | 5,8970 |
| Hai rừng riêng | **0,4908** | **1,7129** | 5,9698 | 6,2693 |
| Rừng chọn bằng kiểm định chéo | 0,5093 | 1,9487 | — | — |

Cách chia ngẫu nhiên đánh giá 154 mẫu thuộc các hình dạng đã xuất hiện khi học. Cách chia theo hình dạng lần lượt giữ lại 64 mẫu của mỗi nhóm rồi gộp 768 dự đoán ngoài mẫu. Không mang tham số đã chọn trên 614 mẫu sang đánh giá theo nhóm vì bước chọn tham số có thể đã nhìn thấy nhóm bị giữ lại.

![So sánh sai số trên 154 mẫu](building-energy-rf/results/04_comparison.png)

---

## 5. Tài liệu tham khảo

1. **Tsanas, A., & Xifara, A. (2012).** *Accurate quantitative estimation of energy performance of residential buildings using statistical machine learning tools*. Energy and Buildings, 49, 560–567. DOI: `10.1016/j.enbuild.2012.03.003` *(Q1)*
2. **Chou, J. S., & Bui, D. K. (2014).** *Modeling heating and cooling loads by artificial intelligence for energy-efficient building design*. Energy and Buildings, 82, 437–446. DOI: `10.1016/j.enbuild.2014.07.036` *(Q1)*
3. **Wang, Z., Wang, Y., Zeng, R., Srinivasan, R. S., & Ahrentzen, S. (2018).** *Random Forest based hourly building energy prediction*. Energy and Buildings, 171, 11–25. DOI: `10.1016/j.enbuild.2018.04.008` *(Q1)*
4. **Moayedi, H., et al. (2019).** *Predicting Heating and Cooling Loads in Energy-Efficient Buildings Using Two Hybrid Intelligent Models*. Applied Sciences, 9(17), 3543. DOI: `10.3390/app9173543` *(Q2)*
5. **Vu, V. S., Nguyen, T. H. N., et al. (2022).** *The use of statistical and machine learning tools to accurately quantify the energy performance of residential buildings*. PeerJ Computer Science, 8, e856. DOI: `10.7717/peerj-cs.856` *(Q2)*
6. **Shabbir, N., Usman, M., et al. (2022).** *Building Heating and Cooling Load Prediction Using Ensemble Machine Learning Model*. Sensors, 22(19), 7692. DOI: `10.3390/s22197692` *(Q1/Q2)*
