# Experiment Results Log

> **Competition Metric:** Mean Absolute Error of per-scenario mean per-step reward against `0` (`score = mean_i(|total_reward_i / 8640|)`).
> **Lower is better.** Only compare runs evaluated at full `8640` steps.
>
> **Selected Primary Reference Baseline:** `pid_water` (`PIDWaterResetPolicy`, MAE `0.054141` on all 30 scenarios / `0.055549` on 10 unseen holdout scenarios).

| Run ID | Date | Member | Policy Key | Git Commit | Holdout MAE (10 scen) | Full 30-Scen MAE | Kaggle Public LB | Notes |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| `ref_01` | `2026-11-25` | BTC | `bang_bang` | `starter-kit` | `0.242469` | `0.225203` | — | Official reference (`baseline_returns.json`) |
| `ref_02` | `2026-11-25` | BTC | `pid` | `starter-kit` | `0.074086` | `0.067356` | — | Official reference (`baseline_returns.json`) |
| `ref_03` | `2026-11-25` | BTC | `fixed_setpoint` | `starter-kit` | `0.082521` | `0.065915` | — | Official reference (`baseline_returns.json`) |
| `ref_04` | `2026-11-25` | BTC | **`pid_water`** | `starter-kit` | **`0.055549`** | **`0.054141`** | TBD | **Selected primary baseline to beat** (`pid_plus.py`) |

## Kết quả nhóm tự chạy — 27/11/2026

Các dòng `ref_*` phía trên là số tham chiếu trong repo, không phải kết quả nhóm tự tái lập. Điểm của một kịch bản không được điền vào cột trung bình 10/30 kịch bản hoặc Kaggle Public LB.

| Run ID | Mục đích | Building / weather | Bước | Total reward | Điểm riêng kịch bản | Trạng thái |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| `SMOKE_001` | Kiểm tra cài đặt | `building_train_1 / fairbanks_1` | 10 | `0.0` | Không dùng để so sánh | Hoàn thành |
| `SMOKE_002` | Kiểm tra chạy 1 ngày | `building_train_1 / fairbanks_1` | 288 | `-0.014595494140` | Không dùng để so sánh | Hoàn thành |
| `BASE_001` | Baseline đầy đủ 30 ngày | `building_train_1 / fairbanks_1` | 8640 | `-2607.412790940667` | **`0.301783887840`** | Hoàn thành |

- Policy của cả ba lần: `pid_water`; commit thuật toán: `5ecde8e90e0b532ee8902efdff89db0e14193174`.
- Người thực hiện: chưa ghi tên; không suy ra giờ công từ thời gian máy chạy.
- Chưa có kết quả train ML, validation đủ 10 kịch bản hay submission mới trong đợt này.
- Kết quả tham chiếu cùng cặp `building_train_1/fairbanks_1` trong `baseline_returns.json` là `-1828.9035575342423`, khác kết quả vừa chạy. Nguyên nhân chưa xác định; cần đối chiếu cấu hình, phiên bản và tính ngẫu nhiên trước khi dùng số tham chiếu để kết luận cải tiến.

Nhật ký, lệnh chạy, bằng chứng và kế hoạch: [2026-11-27-baseline.md](2026-11-27-baseline.md).

Google Docs theo dõi: [Nhật ký thực hiện, thử nghiệm và kế hoạch báo cáo](https://docs.google.com/document/d/1SCMpxPBIKTViorR_-ry1XxWO6ssqhk10e0wdSNTqZ9w/edit).
