# 05 — Ridge Thermal Vacancy (CV10 `0.0075403`, Thuần ML thắng `10/10`)

## 1. Tổng quan & kiến trúc
- **Nền tảng Gen-3.5 đóng băng:** `VacancyAwareThermalPolicy` (`v22`, `0.01028` Public LB / `0.0076006` CV10) kế thừa 5 lớp vật lý–kinh tế trên `FastThermalLoadPolicy`:
  `EconomicThermalPolicy → NightBandThermalPolicy (setback 15K) → RampedThermalPolicy (hồi phục 3 giờ) → StoredCoolingPolicy (tích lạnh 2K) → VacancyAwareThermalPolicy (tắt tải phòng trống sau grace=12 bước, nước nóng 350K)`.
- **Tích hợp sạch tại `_update(temperature)`:** Lớp `ResidualVacancyThermalPolicy` chỉ ghi đè đúng `_update()` để cộng hiệu chỉnh bị chặn Lipschitz $\operatorname{clip}(\text{scale}\cdot \hat{r}_{\text{free}},\, -d,\, +d)$ vào `T_free`, giữ nguyên 100% toàn bộ 5 lớp kinh tế–vacancy (đạt tương đương bit-for-bit với `v22` khi `scale = 0.0`).
- **Thiết kế đối chứng 2 nhánh (Zero-Shot vs Vacancy Rollouts):**
  - **Nhánh A — Zero-Shot Transfer (`09_eval_ridge_vacancy_zeroshot.ipynb`):** Ghép thẳng mô hình V5-B (`802f07b1...`, train trên rollout `v21`) lên `v22` (0 phút train lại) + chạy đối chứng tách biến `v22_teacher_m005_g6` không Ridge.
  - **Nhánh B — Huấn luyện trên Vacancy Rollouts mới (`10_collect` + `10_train_eval`):** Thu thập 20 kịch bản train (`buildings 1, 2, 4, 5`, 0% leakage) chạy trực tiếp bằng `VacancyAwareThermalPolicy` (do phân phối sai số `r_free` tăng `+23.8%` MAE so với `v21`: `0.01956K` vs `0.01580K`), rồi huấn luyện 5 ứng viên 4-Way Residual-Load Ridge (`zone-v1`, `zone-v2-linear`, `zone-v1-tanh`).

## 2. Danh sách notebook & mã nguồn
- `09_eval_ridge_vacancy_zeroshot.ipynb`: Đánh giá 8 cấu hình Zero-Shot + ablation `grace/margin` trên 10 Holdout.
- `10_collect_thermal_vacancy_rollouts.ipynb`: Thu thập 20 Vacancy Rollouts + nhãn 2 bước `r_free` song song 4 CPU (`Internet: Off`).
- `10_train_eval_ridge_thermal_vacancy.ipynb`: Huấn luyện 5 ứng viên Ridge Thermal Vacancy (`8.49M` dòng fit, `purge_steps = 288`) & đánh giá 10 Holdout.
- `10_submission_ridge_thermal_vacancy.ipynb`: Notebook submission thuần NumPy (`Internet: Off`) dùng chung cho cả Bản 1 (`_tuned`) và Bản 2 (Thuần ML `10/10`).
- Mã nguồn & test: `smart_buildings/learning/vacancy_teacher.py`, `smart_buildings/learning/thermal_v6.py`, `scripts/build_thermal_v6_notebooks.py`, `tests/test_thermal_v6.py`.

## 3. Kết quả đối chứng 10 Holdout (`0/86.400` fallback)

### Bảng A — Nhánh Zero-Shot (Ridge `v21`, SHA `802f07b1...`)
| Cấu hình | `s` / `grace` / `margin` | Holdout10 CV | Δ vs `v22` | Thắng | Ghi chú |
|---|---:|---:|---:|---:|---|
| `v6_v22_res_s100_m005_g6` | `1.0 / 6 / 0.05` | `0.0075521` | `-0.638%` | 9/10 | Vượt rõ bản không Ridge (`0.0075715`) |
| `v22_teacher_m005_g6` *(không Ridge)* | `0.0 / 6 / 0.05` | `0.0075715` | `-0.383%` | 7/10 | Ablation tách công thuần của Ridge |
| `v6_v22_res_s125` *(thuần Zero-Shot)* | `1.25 / 12 / 0.10` | `0.0075795` | `-0.277%` | 9/10 | Thua `b8/fairbanks_8` (`0.022923`) |
| `v22_vacancy_teacher` *(mốc)* | `0.0 / 12 / 0.10` | `0.0076006` | `0.000%` | — | Mốc `v22` (`0.01028` Public LB) |

### Bảng B — Nhánh Rollout mới (`Ridge Thermal Vacancy`, `fit_rows = 8.49M`)
| Hạng | Cấu hình | Feature | `s` / `d` | `grace` / `margin` | Val $R^2$ | **Holdout10 CV** | Δ vs `v22` | Thắng | SHA-256 |
|---:|---|---|---|---:|---:|---:|---:|---:|---|
| **#1** | **`v6op_4way_v2lin_s100_d075_tuned`** *(Bản 1)* | **`zone-v2-linear` (23)** | `1.0 / 0.75K` | `6 / 0.05` | **`0.4045`** | **`0.0075403`** | **`-0.793%`** | **8/10** | `ac904116...` |
| **#2** | **`v6op_4way_v2lin_s125_d100`** *(Bản 2 — Thuần ML)* | **`zone-v2-linear` (23)** | `1.25 / 1.0K` | `12 / 0.10` | **`0.4045`** | **`0.0075582`** | **`-0.557%`** | **10/10** | `42fa1cfd...` |
| #3 | `v6op_4way_v1_s125_d100` | `zone-v1` (18) | `1.25 / 1.0K` | `12 / 0.10` | `0.3911` | `0.0075597` | `-0.538%` | **10/10** | `efc5b140...` |
| #4 | `v6op_4way_v2lin_s100_d075` | `zone-v2-linear` (23) | `1.0 / 0.75K` | `12 / 0.10` | `0.4045` | `0.0075665` | `-0.448%` | **10/10** | `ac904116...` |
| #5 | `v6op_4way_tanh_s100_d075` | `zone-v1-tanh` (20) | `1.0 / 0.75K` | `12 / 0.10` | `0.3949` | `0.0075670` | `-0.442%` | **10/10** | `a4d99999...` |
| #6 | `v6op_4way_v1_s100_d075` | `zone-v1` (18) | `1.0 / 0.75K` | `12 / 0.10` | `0.3911` | `0.0075676` | `-0.433%` | **10/10** | `7a98f3c9...` |

## 4. Phát hiện khoa học cốt lõi
1. **Huấn luyện khớp phân phối (On-Policy) gấp đôi hiệu quả thuần ML:** Cùng giữ nguyên 100% `v22` gốc, mức cải thiện tăng gấp `2.0×` (`-0.277% → -0.557%`), lật ngược `b8/fairbanks_8` từ thua (`0.022923`) sang thắng (`0.022733`), và **5/5 bản thuần ML thắng tuyệt đối `10/10` Holdout** với **Triple-Win** (Comfort `-1.3%`, Energy `-0.42%`, Carbon `-0.66%`).
2. **`zone-v2-linear` (23 đặc trưng) lần đầu thắng tuyệt đối mọi đối thủ:** Vượt cả `zone-v1` lẫn `zone-v1-tanh` trên cả Val $R^2$ (`0.4045`) và CV10 với `0` nổ OOD nhờ `zone_temp_delta_k` + `supply_minus_zone_k` bắt đúng pha hồi nhiệt 3 giờ & nước `350K`, kết hợp chặn Lipschitz `±d`.
