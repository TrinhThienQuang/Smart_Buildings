# Báo cáo và cấu hình cố định của Quang

- `report.docx`: bản Word chỉnh sửa được; `report.md`: nội dung nguồn.
- `figures/`: biểu đồ; `data/`: bảng điểm đầy đủ độ chính xác đã đọc từ giao diện Kaggle, không phải dữ liệu hidden test.
- `champion/`: cấu hình và policy cố định; `provenance.json`: nguồn, run ID và hash.
- Dữ liệu paired được chép từ bảng hiển thị, không giả là bản tải nguyên gốc. Public Score lấy từ ảnh/lịch sử đã ghi; xem provenance.

## Kiểm tra nhanh, không train lại

Tại thư mục gốc repo:

```bash
python reports/quang-smart-buildings/verify.py
```

Script chỉ dùng thư viện chuẩn; kiểm tra SHA-256 từng byte và tính lại mean, số cặp thắng từ CSV. Không cần Kaggle, MLP hoặc rollout để chạy kiểm tra này.

## Chạy lại đánh giá trên Kaggle khi cần

Giữ nguyên submission 12 đang đạt 0.02128. Import `notebooks/13_audit_frozen_adaptive.ipynb`, đặt tên notebook riêng. Add Input **Smart Buildings Competition** và **toàn bộ Output notebook `soraking2k6/exp-quang-adaptive-plant-opt` đúng run 376954461**. Không dùng một phiên optimizer chạy lại để thay thế artifact cũ. Internet Off, Accelerator None.

Chạy `MODE="smoke"` để kiểm tra pipeline; sau đó đổi sang `MODE="generalization"` hoặc `MODE="ablation"`, Save Version → Save & Run All. Chỉ một saved run mỗi lần. Generalization cũ mất khoảng 7h09; ablation mất 7h14; runtime mới có thể khác. Đừng submit notebook audit.

Config cần khớp `a4b5ef33f5b47b46d17a6f600cb80337f65184960e97aeab285d361957607038`; policy cần khớp `1b243673f716b37349b70fc7e34cb866c4e21f31284236d689ef7eca28644cb7`. Notebook audit kiểm tra manifest của toàn bộ artifact gốc, nên hai file trong `champion/` là bản lưu tham chiếu, không thay thế đủ Input của notebook13.

Các kết quả này đã chạy xong: hiện không cần chạy lại hoặc submit thêm để sử dụng báo cáo. Không đổi cấu hình champion trong lúc viết report.

## Nguồn cố định

- Generalization: https://www.kaggle.com/code/soraking2k6/exp-quang-adaptive-audit?scriptVersionId=377495477
- Ablation: https://www.kaggle.com/code/soraking2k6/exp-quang-adaptive-audit?scriptVersionId=377692353
- Source và protocol trước báo cáo: commit `a6020dc` của repo.

## Tạo lại biểu đồ và Word

`build_figures.py` cần Matplotlib/NumPy. `build_docx.py` cần python-docx và lxml. Word chứa hình từ `figures/`; tạo hình trước rồi chạy builder Word. Font mặc định Times New Roman; ảnh dùng DejaVu Sans. Không cần chạy simulator.
