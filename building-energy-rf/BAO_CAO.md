# Dự đoán tải sưởi ấm và tải làm mát bằng Random Forest

**Báo cáo phiên làm việc ngày 28/12/2026 · Học máy · Dự án building-energy-rf**

## 1. Kết quả chính

Trên 154 mẫu kiểm tra ngẫu nhiên, hai rừng học riêng từng tải đạt RMSE thấp nhất trong năm phương án. So với một rừng cơ sở, RMSE sưởi giảm từ 0,4966 xuống 0,4908 (khoảng 1,17%). RMSE làm mát giảm từ 1,9065 xuống 1,7129 (khoảng 10,15%). Lợi ích rõ nhất nằm ở dự đoán tải làm mát.

Kết luận thay đổi khi giữ lại toàn bộ một kiểu hình học. Trong bốn phương án cố định, hồi quy tuyến tính có RMSE thấp nhất cho cả hai tải. Với hai rừng riêng, RMSE tăng lên 5,9698 và 6,2693. Vì vậy, khi thuyết trình cần nói rõ mô hình đang dự đoán một biến thể của kiểu nhà đã học hay một hình dạng hoàn toàn mới.

**Phạm vi.** Dự án dự đoán hai đại lượng liên tục trong bộ dữ liệu mô phỏng. Kết quả chưa được đối chiếu với hóa đơn điện, số liệu vận hành công trình thực hoặc khí hậu tại Việt Nam.

## 2. Hiện trạng và công việc trong phiên

Trước phiên này, kho mã đã có tệp Excel, notebook khám phá dữ liệu, các hình 01–03, thống kê mô tả, hàm đánh giá và một Random Forest 100 cây dự đoán đồng thời hai tải. Phiên này dùng lại các thành phần đó và chạy lại mô hình cơ sở. Các chỉ số, dự đoán và độ quan trọng cơ sở khớp với kết quả đã lưu trước đó.

| Hạng mục | Thay đổi trong phiên | Cách kiểm tra |
| --- | --- | --- |
| Tiền xử lý | Tách đọc dữ liệu, kiểm tra cột số và chia mẫu. Bổ sung tên X1–Y2 bên cạnh tiêu đề tiếng Việt. | Xem `src/preprocess.py` và kiểm thử dữ liệu lỗi. |
| Huấn luyện cơ sở | Cho phép truyền bộ dữ liệu đã chia để mọi phương án dùng đúng cùng mẫu. Giữ lệnh chạy độc lập. | So sánh `results/metrics.csv` với các dòng rf_base. |
| Thực nghiệm | Thêm hồi quy tuyến tính, CART, hai rừng riêng, rừng chọn bằng kiểm định chéo. | Đọc `src/experiments.py` và `results/comparison.csv`. |
| Chọn tham số | Thử 6 số lượng cây kết hợp 20 mức độ sâu, lưu trung bình và độ lệch chuẩn. | Kiểm tra 120 dòng trong `results/tuning.csv`. |
| Hình dạng mới | Tách nhóm theo năm thuộc tính hình học, huấn luyện lại từng lượt. | Xem `group_metrics.csv` và `group_details.csv` trong results. |
| Giải thích | Đo độ quan trọng bằng hoán vị, vẽ bốn hình, minh họa từng nhánh của một cây. | Mở các hình 04–07 và chạy `explain.py`. |
| Sử dụng | Thêm lệnh chạy tổng, dự đoán CSV và ba mô hình lưu trên máy. | Chạy `run.py`, sau đó `predict.py`. |
| Kiểm chứng | Thêm kiểm thử, ví dụ ba mẫu, hướng dẫn và báo cáo. | Đọc `tests/test_project.py` và README ở gốc kho mã. |

## 3. Dữ liệu và cách chia

Tệp `data/ENB2012_data.xlsx` có 768 dòng, 8 đầu vào và 2 đầu ra. Không có giá trị thiếu, dòng trùng hoặc bộ tám đầu vào bị lặp. Sau khi làm sạch vẫn còn đủ 768 mẫu. Chỉ số `sample_index` tính từ 0 sau làm sạch.

| Cột | Ý nghĩa và giá trị quan sát |
| --- | --- |
| X1 | Độ đặc tương đối, từ 0,62 đến 0,98 |
| X2 | Diện tích bề mặt, từ 514,5 đến 808,5 |
| X3 | Diện tích tường, từ 245 đến 416,5 |
| X4 | Diện tích mái, từ 110,25 đến 220,5 |
| X5 | Chiều cao tổng thể, 3,5 hoặc 7 |
| X6 | Mã hướng nhà, gồm 2, 3, 4, 5 |
| X7 | Tỷ lệ diện tích kính, gồm 0, 0,1, 0,25 và 0,4 |
| X8 | Mã phân bố diện tích kính, từ 0 đến 5 |
| Y1 | Tải sưởi ấm, từ 6,01 đến 43,10 |
| Y2 | Tải làm mát, từ 10,90 đến 48,03 |

Mỗi bộ X1–X5 xác định một hình dạng. Dữ liệu có 12 hình dạng, mỗi hình dạng gồm 64 biến thể về hướng và kính. Hệ số tương quan Pearson giữa X4 và X5 là −0,9725. Giá trị −0,86 trong README cũ đã được hiệu chỉnh. Đẳng thức X2 = X3 + 2 × X4 đúng trên toàn bộ dữ liệu. Do đó, cần thận trọng khi diễn giải riêng hệ số hoặc độ quan trọng của từng biến.

**Thí nghiệm A, chia ngẫu nhiên.** Dùng `random_state=42`, chia 614 dòng huấn luyện và 154 dòng kiểm tra. Cả 12 hình dạng xuất hiện ở hai phía. Giữ nguyên tập kiểm tra để so sánh với phiên bản cũ. Mọi bước chọn siêu tham số chỉ dùng 614 dòng huấn luyện. Bộ mã hóa biến phân loại của hồi quy tuyến tính cũng chỉ học từ phần huấn luyện.

**Thí nghiệm B, giữ lại từng hình dạng.** Mỗi lượt học từ 704 mẫu của 11 nhóm và dự đoán 64 mẫu của nhóm còn lại. Lặp 12 lượt để mỗi mẫu được dự đoán đúng một lần khi hình dạng của nó vắng mặt trong tập học. Chỉ số chung được tính trên 768 dự đoán gộp. Hai thí nghiệm trả lời hai câu hỏi riêng và có kích thước tập học khác nhau.

## 4. Mô hình và cách đọc thuật toán

| Phương án | Cách học | Mục đích |
| --- | --- | --- |
| linear | Hồi quy tuyến tính với mã hóa một nóng cho X6, X8, giữ sáu biến số còn lại | Đo mức dự đoán từ quan hệ tuyến tính |
| cart | Một cây hồi quy, độ sâu không giới hạn | Kiểm tra ảnh hưởng của một cây khớp sát tập học |
| rf_base | Một rừng 100 cây, độ sâu không giới hạn, mỗi lá chứa hai giá trị | Tái lập mốc ban đầu |
| rf_separate | Hai rừng 100 cây, mỗi rừng chỉ học một mục tiêu | Kiểm tra lợi ích của việc chia nhánh riêng cho từng tải |
| rf_tuned | Một rừng hai đầu ra với số cây và độ sâu được chọn trên tập huấn luyện | Khảo sát tác động của hai siêu tham số |

Với rừng cơ sở, từng cây lấy mẫu có hoàn lại từ tập huấn luyện. Một dòng có thể xuất hiện nhiều lần hoặc vắng mặt trong mẫu của một cây. Tại mỗi nút, cây thử ngưỡng để làm giảm sai số bình phương trong các nhánh con. Ở cấu hình này, `max_features=1.0` cho phép xét đủ tám cột tại mỗi nút. Các cây khác nhau chủ yếu nhờ lấy mẫu có hoàn lại và cách xử lý các lựa chọn đồng hạng.

Với rừng đa đầu ra, một mẫu đi theo cùng đường dẫn cho cả Y1 và Y2. Mỗi lá trả về hai giá trị trung bình của các mẫu huấn luyện tại lá. Rừng lấy trung bình từng đầu ra trên tất cả cây. Với hai rừng riêng, mỗi tải có thể chọn ngưỡng và đường đi khác nhau. Phương án này dùng tổng cộng 200 cây, nên chi phí tính toán cũng khác rừng cơ sở.

### Minh họa bằng mẫu số 668

Chạy `explain.py` để xem phép tính trên hàng đầu của `data/vi_du.csv`. Trong cây đầu tiên của rừng 500 cây, diện tích mái 220,5 lớn hơn ngưỡng 183,75 nên mẫu đi sang phải. Tỷ lệ kính 0,4 lớn hơn 0,175 nên tiếp tục sang phải. Sau sáu lần so sánh, mẫu đến lá 219.

| Thành phần | Dự đoán tải sưởi | Dự đoán tải làm mát |
| --- | ---: | ---: |
| Cây 1 | 15,0900 | 17,2000 |
| Cây 2 | 15,0900 | 17,2000 |
| Cây 3 | 16,6680 | 16,8140 |
| Cây 4 | 16,6200 | 16,8100 |
| Cây 5 | 15,0900 | 17,2000 |
| **Trung bình đủ 500 cây** | **15,6679** | **17,0825** |
| Giá trị thực tế | 16,4700 | 16,9000 |

Năm cây đầu minh họa sự khác biệt giữa các cây. Chương trình cộng đủ 500 kết quả rồi chia cho 500 và đối chiếu với `forest.predict()`. Mẫu này có tải sưởi dự đoán thấp hơn thực tế 0,8021 và tải làm mát cao hơn thực tế 0,1825.

## 5. Đánh giá và chọn siêu tham số

Gọi eᵢ = yᵢ − ŷᵢ là chênh lệch giữa giá trị thực và dự đoán của mẫu thứ i. Mỗi chỉ số được tính riêng cho từng tải trên n mẫu.

| Chỉ số | Công thức | Cách đọc |
| --- | --- | --- |
| MAE | Tổng các trị tuyệt đối của eᵢ chia n | Sai lệch tuyệt đối trung bình, cùng đơn vị với tải |
| MSE | Σ eᵢ² / n | Sai số bình phương trung bình, nhấn mạnh lỗi lớn |
| RMSE | √MSE | Vẫn nhạy với lỗi lớn, có cùng đơn vị với tải |
| R² | 1 − Σ eᵢ² / Σ (yᵢ − ȳ)² | So với dự đoán bằng trung bình của tập đánh giá. Điểm có thể âm. |

Bước chọn tham số chia ngẫu nhiên 614 mẫu thành 5 phần với hạt giống 42. Mỗi lượt dùng 4 phần học và 1 phần kiểm định. Các cấu hình dùng cùng 5 cách chia. Trong mỗi lượt, chương trình tính RMSE của từng tải, lấy trung bình hai giá trị rồi lấy trung bình trên 5 lượt. Đây là lựa chọn cho hai tải có trọng số bằng nhau, chưa xét chi phí kinh tế của sai số.

Thử số cây 10, 50, 100, 200, 300, 500 và độ sâu từ 2 đến 20 cùng trường hợp không giới hạn. Tổng cộng có 120 cấu hình và 600 lượt chấm điểm. Khi tăng số cây ở cùng độ sâu và cùng phần dữ liệu, `warm_start=True` giữ các cây đã học và bổ sung cây mới. Mỗi khi đổi phần dữ liệu hoặc độ sâu, chương trình tạo rừng mới.

| Số cây | Độ sâu | RMSE sưởi | RMSE làm mát | Trung bình | Độ lệch chuẩn giữa 5 lượt |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 500 | 7 | 0,5218 | 1,8559 | **1,1889** | 0,0614 |
| 300 | 7 | 0,5248 | 1,8548 | 1,1898 | 0,0586 |
| 100 | 7 | 0,5298 | 1,8576 | 1,1937 | 0,0600 |
| 500 | 6 | 0,5669 | 1,8252 | 1,1961 | 0,0557 |
| 100 | Không giới hạn | 0,5240 | 1,9265 | 1,2253 | 0,0933 |

![RMSE kiểm định chéo theo độ sâu và số cây](results/05_tuning.png)

Cấu hình được chọn có 500 cây và độ sâu 7. Chênh lệch với 300 cây cùng độ sâu chỉ là 0,00097, nhỏ so với độ biến động giữa các lượt. Do đó, chưa đủ cơ sở khẳng định việc thêm 200 cây luôn có lợi. Nếu ưu tiên tốc độ, có thể đo thêm thời gian chạy ở 100 và 300 cây.

## 6. Kết quả trên 154 mẫu kiểm tra

| Mô hình | MAE sưởi | RMSE sưởi | R² sưởi | MAE làm mát | RMSE làm mát | R² làm mát |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tuyến tính | 2,0590 | 2,8723 | 0,9209 | 2,1805 | 3,1198 | 0,8950 |
| CART | 0,3998 | 0,5953 | 0,9966 | 1,2725 | 2,3202 | 0,9419 |
| Rừng cơ sở | **0,3470** | 0,4966 | 0,9976 | 1,1662 | 1,9065 | 0,9608 |
| Hai rừng riêng | 0,3547 | **0,4908** | **0,9977** | **1,0604** | **1,7129** | **0,9683** |
| Rừng 500 cây, sâu 7 | 0,3757 | 0,5093 | 0,9975 | 1,2442 | 1,9487 | 0,9590 |

![Sai số kiểm tra của năm phương án](results/04_comparison.png)

**Vì sao thứ hạng thay đổi?** MAE sưởi thấp nhất thuộc về rừng cơ sở, trong khi RMSE thấp nhất thuộc về hai rừng riêng. RMSE đặt trọng số lớn hơn lên các lỗi lớn. Chỉ số R² bằng 0,9977 cũng không tương đương với tỷ lệ đoán đúng 99,77% trong một bài toán phân loại.

**Dấu hiệu quá khớp.** CART đạt RMSE bằng 0 trên tập học cho cả hai tải nhưng sai số làm mát tăng lên 2,3202 khi kiểm tra. Với rừng cơ sở, RMSE làm mát tăng từ 0,6924 lên 1,9065. Giới hạn độ sâu còn 7 làm khoảng cách thu hẹp, từ 1,2765 lên 1,9487, nhưng sai số kiểm tra vẫn cao hơn rừng cơ sở.

**Vì sao vẫn giữ rừng 500 cây?** Cấu hình này đứng đầu theo tiêu chí kiểm định chéo của nhóm rừng đa đầu ra. Tập kiểm tra đã được dùng để báo cáo, nên chương trình giữ nguyên kết quả lựa chọn trước khi kiểm tra. Hai rừng riêng là một phương án so sánh có thể chạy độc lập. Muốn quyết định cấu trúc mô hình cho triển khai, nên so sánh cả hai cấu trúc bằng kiểm định chéo và xác nhận trên dữ liệu mới.

![Hàng trên so sánh dự đoán với thực tế. Hàng dưới biểu diễn phần dư của rừng 500 cây.](results/06_residuals.png)

Ở hàng trên, điểm gần đường chéo có sai số nhỏ. Ở hàng dưới, điểm âm cho biết dự đoán cao hơn thực tế. Các điểm làm mát phân tán mạnh hơn ở vùng tải cao. Ví dụ, mẫu 448 có tải làm mát thực 36,26 nhưng rừng 500 cây dự đoán 42,5815. Sai lệch tuyệt đối 6,3215 là lớn nhất của đầu ra này trong 154 mẫu. Khi rà soát, có thể lọc `model = rf_tuned` và `sample_index = 448` trong `results/comparison_predictions.csv`.

## 7. Mô hình xử lý hình dạng mới ra sao?

| Mô hình | RMSE sưởi | R² sưởi | RMSE làm mát | R² làm mát |
| --- | ---: | ---: | ---: | ---: |
| Tuyến tính | **4,7229** | **0,7806** | **5,3042** | **0,6887** |
| CART | 9,8707 | 0,0418 | 9,4486 | 0,0123 |
| Rừng cơ sở | 5,8791 | 0,6601 | 5,8970 | 0,6153 |
| Hai rừng riêng | 5,9698 | 0,6495 | 6,2693 | 0,5651 |

Bảng này chỉ gồm bốn phương án có tham số cố định. Cấu hình 500 cây, sâu 7 được chọn từ 614 dòng có mặt cả 12 hình dạng. Dùng lại lựa chọn đó trong thí nghiệm giữ lại từng nhóm có thể đưa thông tin của nhóm kiểm tra vào bước chọn tham số. Đánh giá đầy đủ quá trình chọn tham số cho hình dạng mới đòi hỏi kiểm định chéo lồng nhau theo nhóm.

![RMSE theo từng hình dạng đối với rừng cơ sở](results/07_groups.png)

Ví dụ, với độ đặc 0,69, rừng cơ sở có RMSE sưởi 0,5794 và làm mát 0,5122. Khi giữ lại nhóm 0,79, hai con số tăng lên 13,0657 và 12,6263. Độ đặc ở đây chỉ dùng để nhận diện nhóm trên biểu đồ. Mỗi nhóm được xác định từ đủ năm cột X1–X5. Kết quả này cho thấy rủi ro khi dùng điểm chia ngẫu nhiên để cam kết hiệu năng cho một thiết kế mới.

## 8. Mô hình dựa vào đầu vào nào?

Với rừng 500 cây, chương trình đo tỷ trọng giảm sai số tại các nút (MDI) và lần lượt đảo thứ tự từng cột trên tập kiểm tra 10 lần. Mỗi lần giữ nguyên bảy cột khác và đo RMSE tăng bao nhiêu so với ban đầu. Bảng dưới là trung bình 10 lần. Độ lệch chuẩn có trong `results/permutation_importance.csv`.

| Đặc trưng | MDI | Mức tăng RMSE sưởi | Mức tăng RMSE làm mát |
| --- | ---: | ---: | ---: |
| Độ đặc tương đối | 45,51% | 6,5598 | 4,9445 |
| Chiều cao tổng thể | 21,17% | 3,3031 | 2,0700 |
| Diện tích bề mặt | 13,33% | 1,5782 | 0,6143 |
| Diện tích mái | 8,06% | 0,9853 | 0,3668 |
| Tỷ lệ diện tích kính | 6,49% | 3,3429 | 1,4163 |
| Diện tích tường | 4,11% | 1,8497 | 0,8278 |
| Phân bố kính | 1,04% | 0,5578 | 0,0213 |
| Hướng nhà | 0,29% | −0,0265 | −0,0276 |

Độ đặc tương đối đứng đầu cả hai cách đo. Tỷ lệ kính có MDI 6,49% nhưng khi đảo cột này, RMSE sưởi tăng 3,3429, xấp xỉ tác động khi đảo chiều cao. Mức tăng âm nhỏ ở hướng nhà cho thấy việc đảo cột này không làm điểm xấu đi trên lần chia hiện tại. Chưa thể từ đó suy ra hướng nhà không ảnh hưởng đến tải nhiệt ngoài thực tế.

Các biến hình học có liên hệ chặt chẽ. Hoán vị từng cột có thể tạo tổ hợp hình học thiếu thực tế, còn các cột tương quan có thể thay nhau cung cấp thông tin. Các con số phản ánh cách mô hình sử dụng dữ liệu trong thí nghiệm này, chưa chứng minh quan hệ nhân quả.

## 9. Chạy lại và kiểm chứng

Mở thư mục `building-energy-rf` trong VS Code. Chọn trình thông dịch `.venv\Scripts\python.exe`. Các lệnh sau sử dụng môi trường đã có trên máy, Python 3.10.11 và scikit-learn 1.7.2. Hướng dẫn cài mới nằm trong README của kho mã.

```powershell
.\.venv\Scripts\python.exe run.py
.\.venv\Scripts\python.exe explain.py
.\.venv\Scripts\python.exe predict.py --model separate
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

1. **Chạy toàn bộ.** Lệnh đầu tạo lại bảng kết quả, biểu đồ 04–07, cấu hình và ba tệp mô hình trong `results`. Notebook khám phá dữ liệu chạy riêng. Nếu chỉ cần mốc 100 cây, dùng `python src/train.py` trong môi trường ảo.
2. **Giải thích một mẫu.** Lệnh thứ hai in đường đi trong cây, năm dự đoán đầu tiên và kết quả của cả rừng. Thao tác này dùng rừng đã chọn bằng kiểm định chéo.
3. **Thử dự đoán.** Lệnh thứ ba dùng hai rừng riêng. Thay `separate` bằng `base` hoặc `tuned` để đối chiếu. Có thể truyền thêm đường dẫn CSV và `--output` cùng tên tệp mới. Mặc định chương trình dùng ba mẫu kiểm tra có chỉ số 668, 324 và 624. Đây là ví dụ tái hiện kết quả, không phải ba quan sát độc lập mới.
4. **Kiểm thử.** Lệnh cuối chạy bộ kiểm thử tự động. Đã chạy đạt 9/9 kiểm thử với đủ các mô hình trên máy.

| Nội dung kiểm tra | Kết quả |
| --- | --- |
| Kích thước, tính hữu hạn và trùng đầu vào | 768 × 10, không trùng bộ đầu vào |
| Dữ liệu giả lập có tên UCI, trùng, thiếu và vô hạn | Loại đúng 3 dòng lỗi hoặc trùng, giữ 1 dòng hợp lệ |
| Đầu vào dự đoán sai | Từ chối thiếu cột, mã sai và giá trị vô hạn |
| Chia mẫu | 614 và 154 dòng tách biệt, chỉ số X và y khớp |
| Tách theo hình dạng | 12 lượt, mỗi nhóm giữ lại đủ 64 dòng, không chồng nhóm |
| Công thức sai số | Tính riêng từng tải, đối chiếu ví dụ nhỏ tính tay |
| Chọn tham số | Lưới thử nhỏ có đúng thứ tự theo điểm và trung bình hai tải |
| Tái tính kết quả | Đối chiếu RMSE từ 770 dòng dự đoán của 5 phương án với bảng điểm |
| Nạp lại mô hình | Kiểm tra 120 cấu hình, tham số đứng đầu và dự đoán ba mẫu của cả ba rừng |

### Tệp cần mở khi báo cáo

- `results/comparison.csv` có 20 dòng chỉ số cho 5 phương án, 2 tập và 2 tải. Dùng `comparison_predictions.csv` để đối chiếu từng mẫu.
- `results/tuning.csv` xếp hạng các cấu hình. `experiment_config.json` lưu tham số được chọn, khoảng đầu vào và cột dùng để nhóm.
- `results/group_metrics.csv` có điểm gộp. `group_details.csv` có 96 dòng theo 4 phương án, 12 nhóm và 2 tải.
- `results/metrics.csv`, `predictions.csv`, `feature_importance.csv` và `training_config.json` lưu kết quả riêng của rừng cơ sở.
- `results/random_forest.pkl`, `random_forest_tuned.pkl` và `random_forest_separate.pkl` được tạo trên máy. Sau khi tải mã nguồn sang máy khác, chạy lại `run.py` để tạo mô hình.

## 10. Kết luận và hướng phát triển

Nếu mục tiêu là dự đoán biến thể của những hình dạng đã biết, hai rừng riêng là phương án đáng thử trước vì có RMSE thấp nhất trên cả hai tải ở lần chia này. Nếu cần dự đoán hình dạng mới, nên giữ hồi quy tuyến tính làm mốc đối chiếu. Cần thêm nhiều hình dạng độc lập để đánh giá độ ổn định của thứ hạng.

Ba việc nên làm tiếp theo là kiểm định chéo lồng nhau theo nhóm để chọn cả cấu trúc lẫn tham số, bổ sung đầu vào về khí hậu và vật liệu nếu có dữ liệu tương ứng, sau đó xác nhận bằng số đo từ các công trình độc lập. Phiên này chưa thực hiện ba bước đó.

**Nguồn đối chiếu.** Dữ liệu lấy từ bản Energy Efficiency lưu trong dự án, được README ghi nguồn UCI, mã bộ dữ liệu 242. Các chỉ số, hình và ví dụ trong báo cáo được tính từ tệp Excel và kết quả chạy tại máy ngày 28/12/2026. Báo cáo ghi lại phiên này, không tự cập nhật khi đổi dữ liệu hoặc tham số.
