# 02 — Ridge Zone + Plant Optimization (`Plant Final` `0.05173` LB)

## 1. Tổng quan & kiến trúc
- **Mục tiêu:** Giữ cố định mô hình tầng Zone **Ridge V2** (`zone-v1`, 18 đặc trưng, SHA `ed7584e0...`) và tối ưu hệ thống điều khiển **tầng Plant** (nhiệt độ khí cấp AHU, áp suất tĩnh quạt, bơm nước nóng) bằng tìm kiếm tọa độ (`Coordinate Search`) hoàn toàn trên tập train (`buildings 1, 2, 4, 5` — 0% leakage `buildings 7, 8`).
- **Cơ chế vật lý tối ưu (`Plant Final`, `config_hash = 074095bf...`):**
  - `use_sensor_band = True`: dùng đúng băng tiện nghi cảm biến thay vì ngưỡng cứng mặc định.
  - `use_worst_zone = True`: điều chỉnh AHU theo zone lệch nhiệt lớn nhất để bảo vệ Comfort.
  - `kp = 0.35`: giảm độ lợi tỷ lệ nhằm triệt tiêu dao động quá điều chỉnh (*overshoot*).
  - `fan_pressure_exponent = 1.25`: định luật quạt phi tuyến giảm điện năng quạt ở tải trung bình.
  - `heating_only_pump = True`: chỉ chạy bơm nước nóng khi có nhu cầu sưởi thực tế, cắt mạnh Energy & Carbon.
  - `occupancy_mode = 'off'`: tắt cơ chế cắt đột ngột theo occupancy thô vì gây phạt Comfort ở tòa nhà lạ.

## 2. Danh sách notebook
- `05_plant_optimization.ipynb`: Notebook chạy `smoke` / `tune` (Coordinate Search trên tập train) / `evaluate` (đối chứng 10 kịch bản holdout, tự động resume từ `receipts/`, tách 4 cột Score/Comfort/Energy/Carbon). Sinh bởi `scripts/build_plant_tuning_notebook.py`.
- `04_submission_plant_final.ipynb`: Notebook submission độc lập thuần NumPy (`Internet: Off`) đóng gói cố định `Ridge V2 + Plant Final` đạt **`0.05173` Public LB** (#1 Thế hệ 1 trên nền `pid_water`).

## 3. Kết quả đối chứng (cố định `zone_ridge.npz` V2)

| Cấu hình tầng Plant | Holdout10 CV | Comfort | Energy | Carbon | Public LB | Δ vs `pid_water` LB |
|---|---:|---:|---:|---:|---:|---:|
| `pid_water` *(mốc BTC)* | `0.05907` | — | — | — | `0.07414` | `0.00%` |
| `baseline` (`Ridge V2`) | `0.04505` | — | — | — | `0.06535` | `-11.86%` |
| `sensor_band` | `0.04647` | `0.05056` | `0.04663` | `0.03405` | `0.05623` | `-24.16%` |
| `sensor_band_worst_zone` (V5) | `0.04745` | `0.03884` | `0.07092` | `0.04979` | `0.05387` | `-27.34%` |
| `soft_fan_econ` | — | — | — | — | `0.05430` | `-26.76%` |
| `occupancy_aware` | — | — | — | — | `0.05720` | `-22.85%` |
| **`Plant Final` (V10 — `tuned`)** | **`0.04134`** | **`0.03646`** | **`0.05603`** | **`0.04129`** | **`0.05173`** | **`-30.23%`** |

## 4. Điểm nhấn
- **Triple-Win trên 10 Holdout (`9/10` thắng V5):** Giảm đồng thời Comfort `-6.1%`, Energy `-21.0%` và Carbon `-17.1%`.
- **Đồng bộ CV–LB gần tuyệt đối:** Local CV10 giảm **`-30.01%`** vs `pid_water` (`0.05907 → 0.04134`), Public LB giảm **`-30.23%`** (`0.07414 → 0.05173`).
