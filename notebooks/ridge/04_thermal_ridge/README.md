# 04 — Thermal Ridge V5 (`0.01261` LB / `0.0095714` CV10, thắng `10/10`)

## 1. Tổng quan & kiến trúc
- **Nền tảng Gen-3 đóng băng:** `FastThermalLoadPolicy` (`0.01269` Public LB / `0.0096281` CV10) sử dụng nhận dạng tải nhiệt trực tuyến RLS 3 tham số (`a, b, c`) kết hợp bộ tối ưu nhiệt–năng lượng `_allocate()`.
- **Đối chứng 2 hướng kiến trúc (V5-A vs V5-B):**
  - **V5-A (Direct Zone Distillation):** Dùng 4-Way Ridge thay trực tiếp lệnh `(damper, reheat)` → sụp nặng `+62.09%` (`0.015606`, thắng `0/10`) dù Val MAE nhỏ (`0.0184`), vì phá vỡ liên kết tối ưu ngược giữa tầng Zone và tầng Plant trong `_allocate()`.
  - **V5-B (Physics-Informed 4-Way Residual-Load Ridge — Đột phá chính):** Không thay lệnh điều khiển mà học **phần dư nhiệt độ tự do 2 bước** mà RLS 3 tham số bị mù (phụ tải người ở, bức xạ mặt trời theo giờ/ngày, quán tính khí cấp):
    $$r_{\text{free}}(t) = (1 + b\cdot g)\big(T_{\text{actual}}(t+2) - \hat{T}_{t+2}(t)\big)$$
    Khi suy luận, chỉ bù nhẹ có chặn Lipschitz:
    $$T_{\text{free}}^{\text{corr}} = T_{\text{free}} + \operatorname{clip}\big(\text{scale}\cdot \hat{r}_{\text{free}},\, -d,\, +d\big)$$
    với mô hình 4-Way Regime `comfort_hc` (`zone-v1`, $\alpha = 5\times 10^4$, chỉ **76 tham số thuần NumPy ~10 KB**), giữ nguyên 100% tính tối ưu của `_allocate()`.

## 2. Danh sách notebook & mã nguồn
- `07_collect_thermal_rollouts.ipynb`: Thu thập song song 4 CPU (`Internet: Off`) đủ 20 kịch bản train (`buildings 1, 2, 4, 5` — 0% leakage `buildings 7, 8`) kèm nhãn chuẩn `r_free` (`MAE = 0.0158K`, `RMSE = 0.0510K`).
- `08_train_eval_ridge_v5.ipynb`: Huấn luyện 6 ứng viên (1 V5-A + 5 V5-B, chia thời gian 80/20 + `purge_steps = 288`, `8.49M` dòng fit) và đánh giá song song 4 CPU trên 10 Holdout.
- `08_submission_ridge_v5.ipynb`: Notebook submission thuần NumPy (`Internet: Off`) đạt **`0.01261` Public LB** (`-0.63%` vs `0.01269`, `-82.99%` vs `pid_water`).
- Mã nguồn & test: `smart_buildings/learning/thermal_teacher.py`, `smart_buildings/learning/thermal_ridge.py`, `scripts/build_thermal_ridge_notebooks.py`, `tests/test_thermal_ridge.py`.

## 3. Kết quả 10 Holdout & Public LB (`0/86.400` fallback)

| Hạng | Model | Kiểu | Schema / Regime | `α` / `s` / `d` | Val $R^2$ | **Holdout10 CV** | Δ vs Teacher | Thắng | Public LB |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|
| **#1** | **`v5b_res_4way_s100_d075`** | **V5-B** | `zone-v1` / **`comfort_hc`** | `5e4 / 1.0 / 0.75K` | `0.5027` | **`0.0095714`** | **`-0.59%`** | **10/10** | **`0.01261`** |
| #2 | `v5b_res_4way_s075_d075` | V5-B | `zone-v1` / `comfort_hc` | `1e5 / 0.75 / 0.75K` | `0.4991` | `0.0095860` | `-0.44%` | **10/10** | — |
| #3 | `v5b_res_global_s075` | V5-B | `zone-v1` / `none` | `1e5 / 0.75 / 0.75K` | `0.3270` | `0.0095954` | `-0.34%` | **10/10** | — |
| #4 | `v5b_res_4way_v2lin_s050` | V5-B | `zone-v2-linear` / `comfort_hc` | `1e5 / 0.50 / 0.50K` | **`0.5048`** | `0.0095995` | `-0.30%` | **10/10** | — |
| #5 | `v5b_res_4way_s050_d050` | V5-B | `zone-v1` / `comfort_hc` | `1e5 / 0.50 / 0.50K` | `0.4991` | `0.0096003` | `-0.29%` | **10/10** | — |
| Mốc | `thermal_teacher` | Frozen | Online RLS + `_allocate` | — | `0.0000` | `0.0096281` | `0.00%` | — | `0.01269` |
| #7 | `v5a_zone_4way` | V5-A | `zone-v1` / `comfort_hc` | `5e4` | *(MAE 0.0184)* | `0.0156061` | `+62.09%` | `0/10` | Không nộp |

## 4. Điểm nhấn khoa học
- **5/5 mô hình V5-B thắng tuyệt đối `10/10` Holdout**, riêng `#1` (SHA `802f07b1...`) đạt **Triple-Win**: Comfort **`-9.67%`**, Energy `-0.15%`, Carbon `-0.23%`.
- **4-Way Regime (`comfort_hc`) nâng Val $R^2$ từ `0.3270` → `0.5027` (`+53.7%` tương đối)** và chứng minh *scale* giảm đơn điệu (`0.0 → 0.5 → 0.75 → 1.0`).
