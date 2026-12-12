# Quá trình thử nghiệm

Thư mục này giữ thiết kế, kết quả đạt và chưa đạt cùng bằng chứng kiểm tra trong quá trình phát triển.
Mã V trong báo cáo là số thử nghiệm, có thể khác số notebook đem nộp.

| Giai đoạn | Tài liệu chính |
| --- | --- |
| Thu thập dữ liệu và baseline | [27/11](2026-11-27-baseline.md) |
| MLP và hiệu chỉnh quanh Ridge | [01/12](2026-12-01-mlp-next-experiment.md) |
| Rà bộ điều khiển adaptive | [03/12](2026-12-03-adaptive-audit.md) |
| Tối ưu năng lượng và điều khiển tải nhiệt | [05/12](2026-12-05-efficiency-research.md), [08/12](2026-12-08-economic-thermal.md) |
| Các thử nghiệm thermal tiếp theo | [09/12](2026-12-09-v23-research.md) và các báo cáo V26–V43 |
| Chọn bản 24 final | [Quá trình tối ưu](2026-12-11-notebook24-optimization.md) |
| Bản 25 final | [Kết quả đối chiếu](2026-12-12-notebook25-final.md) |

[Nhật ký tổng hợp](results_log.md) liên kết đến các phép thử và ghi nhận kết quả Kaggle.
Các notebook cũ được giữ để theo dõi quá trình phát triển.

## Bằng chứng và dữ liệu local

`evidence/` lưu mã nguồn thử, tham số, seed, biên nhận và báo cáo JSON.
Các mảng NPZ/NPY lớn trong thư mục này được giữ trên laptop và bỏ khỏi Git.
Những báo cáo có nhắc tới đường dẫn raw vẫn là kết quả của lần chạy đã ghi,
không có nghĩa các mảng đó đã được tải lên GitHub.
`results/` và `artifacts/` cũng là đầu ra local theo cấu hình bỏ qua hiện có.

Sau khi dọn các bản sao mã nguồn, một số biên nhận lịch sử còn ghi tên file cũ.
[source_snapshot_index.json](source_snapshot_index.json) ánh xạ các bản đã xóa
sang bản giữ lại có cùng SHA-256. Những bộ kiểm tra yêu cầu nguyên bộ snapshot
cũ cần khôi phục các đường dẫn đó trước khi chạy lại.

## Bằng chứng của bản cuối

- [Chọn nguồn và dự đoán bản 25](evidence/notebook25-20261212/final/selection.json).
- [Các ca chạy trực tiếp](evidence/notebook25-20261212/final/report.json).
- [Kiểm tra giao diện Policy](evidence/notebook25-20261212/final/contract.json).
- [Mã bộ điều khiển](evidence/notebook25-20261212/final/controller.py).
- [Dữ liệu các ô notebook](evidence/notebook25-20261212/final/cells.json).

Public đã xác nhận của 22, 23 và 24 lần lượt là 0,01028, 0,00965 và 0,00958.
Dự đoán bản 25 khoảng 0,00949 vẫn chờ kết quả Kaggle.
