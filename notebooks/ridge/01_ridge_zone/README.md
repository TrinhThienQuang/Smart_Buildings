# 01 — Ridge Zone Baseline (V1, V2, V3 trên nền `pid_water`)

## 1. Tổng quan & kiến trúc
- **Mục tiêu:** Xây dựng bộ điều khiển tuyến tính thuần NumPy cho **tầng Zone** (`damper`, `reheat`) học bắt chước từ teacher chuẩn `pid_water` (`0.07414` Public LB), giữ nguyên tầng Plant của `pid_water`.
- **Đặc trưng độc lập với số phòng:** Mỗi zone được mã hóa thành một vector đặc trưng cố định (không dùng `building_id`/`zone_id`/`weather_id`), giúp mô hình tổng quát hóa sang các tòa nhà chưa từng thấy (`buildings 7, 8` và tập Test Kaggle).
  - `zone-v1` (18 đặc trưng): nhiệt độ phòng, setpoint sưởi/làm mát, độ lệch ngoài băng (`below_heating_k`, `above_cooling_k`), tín hiệu damper/reheat/airflow, nhiệt độ ngoài trời, nhiệt độ cấp AHU, trạng thái AHU, `comfort_now`, `comfort_soon`, `occupancy`, và chu kỳ thời gian $\sin/\cos$ giờ & ngày.
  - `zone-v2` (25 đặc trưng — V3): bổ sung $\Delta T$, ngữ cảnh cùng AHU, `supply_minus_zone_k` và sai số bậc 2 (`below_heating_sq`, `above_cooling_sq`).
- **Nghiệm đóng Ridge (Closed-Form L2):**
  $$W = (X^\top D X + \alpha I)^{-1} X^\top D Y$$
  chia thời gian 80/20 có vùng đệm `purge_steps = 288` (24 giờ), xuất file `zone_ridge.npz` (~5–20 KB, `allow_pickle=False`).

## 2. Danh sách notebook
- `03_train_baseline.ipynb`: Huấn luyện Ridge Zone (hỗ trợ `zone-v1`, `zone-v2`, `zone-v1-tanh`, `zone-v2-linear`, Reward-Weighted Ridge `exp`/`inv`, Regime-Conditioned Ridge `none`/`comfort`/`heating_cooling`/`comfort_hc`, và chạy batch nhiều cấu hình). Sinh bởi `scripts/build_training_notebook.py`.
- `04_submission.ipynb`: Notebook submission độc lập thuần NumPy (`Internet: Off`) cho cấu hình `pid_water` + Ridge Zone. Sinh bởi `scripts/build_submission_policy.py`.

## 3. Kết quả chính (Holdout 10 kịch bản & Kaggle Public LB)

| Phiên bản | Dữ liệu train | Schema / Weighting | Val MAE *(open-loop)* | Holdout10 CV | Public LB | Ghi chú |
|---|---|---|---:|---:|---:|---|
| `pid_water` *(mốc)* | — | Baseline BTC | — | `0.05907` | `0.07414` | Mốc đối chứng Gen-1 |
| **Ridge V1** | 2 kịch bản (`b1`) | `zone-v1` (18), `none` | `0.19950` | `0.05213` (`-11.75%`) | `0.06845` | Thắng 4/10 (`-7.67%` LB vs `pid_water`) |
| **Ridge V2** | 20 kịch bản (`b1,2,4,5`) | `zone-v1` (18), `none` | `0.07343` | **`0.04505`** (`-23.73%`) | **`0.06535`** | Thắng **9/10** (`-11.86%` LB, SHA `ed7584e0...`) |
| Ridge V3b *(trên Plant Final)* | 20 kịch bản | `zone-v1`, `exp (τ=3)` | `0.06789` | `0.04441` *(+7.4% vs V2)* | Không nộp | Ablation 2×2 trên `Plant Final` |
| Ridge V3a *(trên Plant Final)* | 20 kịch bản | `zone-v2` (25), `none` | `0.02887` | `0.05117` *(+23.8% vs V2)* | Không nộp | Chứng minh *Nghịch lý Học bắt chước* |
| Ridge V3c *(trên Plant Final)* | 20 kịch bản | `zone-v2` (25), `exp (τ=3)` | **`0.02766`** | `0.05289` *(+27.9% vs V2)* | Không nộp | Sát teacher nhất nhưng điều khiển kém nhất |

## 4. Phát hiện khoa học rút ra
- **Mở rộng đa dạng dữ liệu (`2 → 20` kịch bản)** là đòn bẩy lớn nhất ở Gen-1A (`0.06845 → 0.06535` LB, Val MAE giảm `2.7×`).
- **Nghịch lý Học bắt chước (Imitation Paradox) ở V3:** Khi học từ teacher yếu `pid_water`, cố gắng giảm open-loop Val MAE xuống `0.0277` (`V3c`) làm mô hình sao chép quá sát dao động xấu của PID, khiến điểm vòng kín tệ đi `+27.9%`. Muốn cải thiện mạnh phải tối ưu **tầng Plant** (`02_ridge_plant/`) và nâng cấp **Teacher** (`03_adaptive_ridge/`).
