# Đối chiếu notebook 25 với notebook 24

Bản được chọn là [25_submit_thermal_control.ipynb](../notebooks/thermal_control/25_submit_thermal_control.ipynb). Điểm Public bản 24 đạt 0,00958; bản 25 sau khi nộp Kaggle đạt **0,00952**.

Đã chạy mô phỏng trên laptop với seed 42 và 8.640 bước mỗi ca. Bản trung gian điều khiển nước nóng theo tải và nghỉ đúng bước đóng cửa đạt mean 0,00692413 trên 10 ca, thấp hơn 0,8659% so với bản 24. Bản 25 có thêm điều chỉnh gió ngoài theo chi phí quạt và máy nén. Cuối kỳ, bộ điều khiển còn giữ nhiệt dự phòng khi áp suất bơm cao để phòng trường hợp môi trường cần thêm một lệnh.

| Tòa nhà | Thời tiết | 24 | 25 | Mức giảm | Bằng chứng cho 25 |
|---|---|---:|---:|---:|---|
| 8 | fairbanks_8 | 0,01991302 | 0,01987209 | 0,206% | Chạy trực tiếp |
| 7 | atlanta_8 | 0,00573529 | 0,00570067 | 0,604% | Chạy trực tiếp |
| 7 | denver_5 | 0,00426572 | 0,00414089 | 2,926% | Tính lại điện trên dữ liệu đã lưu |
| 7 | singapore_6 | 0,00550305 | 0,00547906 | 0,436% | Tính lại điện trên dữ liệu đã lưu |
| 7 | phoenix_3 | 0,00556793 | 0,00543653 | 2,360% | Tính lại điện trên dữ liệu đã lưu |
| 8 | singapore_7 | 0,00526649 | 0,00523546 | 0,589% | Tính lại điện trên dữ liệu đã lưu |
| 8 | atlanta_1 | 0,00401970 | 0,00396277 | 1,416% | Chạy trực tiếp |
| 8 | denver_6 | 0,00319481 | 0,00300847 | 5,833% | Khớp đủ 8.640 lệnh |
| 7 | fairbanks_7 | 0,00707221 | 0,00704342 | 0,407% | Chạy trực tiếp |
| 8 | phoenix_4 | 0,00930791 | 0,00923799 | 0,751% | Chạy trực tiếp |

## Cách đọc kết quả

- Năm ca chạy trực tiếp với mã trong notebook 25. Riêng Denver 6, bản cuối tạo đúng toàn bộ lệnh của một lượt mô phỏng đủ tháng đã chạy có điều chỉnh gió ngoài. Trong 6 ca này mean giảm từ 0,00820715 xuống 0,00813757, tương ứng 0,85%.
- Ở 4 ca khác, chạy lại bộ điều khiển trên lịch sử của bản trung gian. Chỉ lệnh tuần hoàn gió thay đổi, không làm đổi nhiệt độ gió cấp theo mô hình thiết bị. Tính lại điện quạt và máy nén, giữ phần tiện nghi và khí đốt đã đo. Riêng Phoenix 3 không cộng tiết kiệm ở bước cuối do thiếu phản hồi trễ. Đây là ước tính. Đối chiếu cách tính với mô phỏng Denver 6 cho sai lệch mean khoảng 0,000000018.
- Gộp cả 10 ca, mean ước tính giảm từ 0,00698461 xuống 0,00691174, tương ứng 1,04%. Bộ này đã được dùng trong quá trình phát triển. Dữ liệu ẩn có thể khác, nhất là tỷ trọng các ca cần sưởi mạnh.
- Nếu mức giảm tương đối giữ nguyên trên Kaggle, ước tính 0,009480. Nếu giữ nguyên mức giảm tuyệt đối, ước tính 0,009507. Trung điểm 0,009494 là dự đoán thô. Hai cách quy đổi không cho khoảng tin cậy.

Các ô điều khiển của notebook khớp mã nguồn đã thử. Đã kiểm tra 3.600 lệnh với giao diện Policy lưu trong dự án trên 6 mặt bằng và khởi tạo lại theo từng kịch bản. Chưa thực thi máy chủ Kaggle từ xa.

[Xem số liệu chi tiết](evidence/notebook25-20261212/final/selection.json) · [Lượt mô phỏng trực tiếp](evidence/notebook25-20261212/final/report.json) · [Kiểm tra giao diện](evidence/notebook25-20261212/final/contract.json)
