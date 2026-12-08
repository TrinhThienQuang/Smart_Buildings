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
| `ref_04` | `2026-11-27` | Quang / BTC | **`pid_water`** | `starter-kit` | **`0.055549`** (`0.059071` seed=42) | **`0.054141`** | **`0.07414`** | **Selected primary baseline to beat** (`#59010282`, `pid_plus.py`) |
| `EXP_RIDGE_V1` | `2026-11-28` | Phong | `ridge_zone` (`Ridge v1`, 2 scen, `baseline` plant) | `56de23f` / `864a095` | `0.052133` (`-11.75%`, 4/10 thắng) | — | `0.06845` | Train 2 cặp `building_train_1`; `#59053532` (`-7.67%` vs `pid_water` LB) |
| `EXP_RIDGE_V2` | `2026-11-29` | Phong | `ridge_zone` (`Ridge v2`, 20 scen, `baseline` plant) | `928ade0` / `864a095` | **`0.045053`** (`-23.73%`, **9/10 thắng**) | — | `0.06535` | Train 20 kịch bản (`8.51M` dòng, `ed7584e0...`); `#59094831` (`-11.86%` vs `pid_water` LB) |
| `EXP_RIDGE_V2_REFIT` | `2026-11-30` | Phong | `ridge_zone` (refit `99.9%`, `baseline` plant) | `864a095` | Chờ chạy `evaluate` | — | `0.06554` | `#59120937` — đi ngang so với `EXP_RIDGE_V2` (`+0.29%`) |
| `EXP_PLANT_SENSOR_BAND` | `2026-11-30` | Phong | `ridge_zone` v2 + preset `sensor_band` | `feat/plant-optimization` | `0.046471` (`-21.33%` vs PID) | — | `0.05623` | `#59120382` (`-24.16%` vs `pid_water` LB; `-13.96%` vs `EXP_RIDGE_V2`) |
| `EXP_PLANT_WORST_ZONE` | `2026-11-30` | Phong | `ridge_zone` v2 + preset `sensor_band_worst_zone` | `feat/plant-optimization` | `0.047448` (`-19.68%` vs PID) | — | `0.05387` | `#59120289` (`-27.34%` vs `pid_water` LB) |
| `EXP_PLANT_SOFT_FAN` | `2026-12-02` | Phong | `ridge_zone` v2 + preset `soft_fan_econ` | `feat/plant-optimization` | — | — | `0.05430` | `#59262715` (`+0.80%` so với `sensor_band_worst_zone`) |
| `EXP_PLANT_OCC_AWARE` | `2026-12-03` | Phong | `ridge_zone` v2 + preset `occupancy_aware` | `feat/plant-optimization` | — | — | `0.05720` | `#59263678` (`+6.18%` so với `sensor_band_worst_zone`) |
| `EXP_PLANT_FINAL` | `2026-12-04` | Phong | **`ridge_zone` v2 + `Plant Final` (`kp=0.35, fan^1.25, heat_pump`)** | `00a8ddc` (`feat/ridge-v3`) | **`0.041343`** (`-30.01%` vs PID, **9/10 thắng V5**) | — | **`0.05173`** | **V10 (`-30.23%` vs `pid_water` LB; `-3.97%` vs V5) — tốt nhất nhánh Ridge + PID Plant** |
| `EXP_RIDGE_V3B` | `2026-12-05` | Phong | `ridge_zone` V3b (`zone-v1` 18 feat, `exp τ=3.0`) + `Plant Final` | `00a8ddc` (`feat/ridge-v3`) | `0.044413` (`+7.43%` vs `EXP_PLANT_FINAL`, 0/10) | — | Không nộp | Val MAE `0.06789` (`b00aa38a...`), ESS `95.7%` — giữ đối chứng 2×2 |
| `EXP_RIDGE_V3A` | `2026-12-05` | Phong | `ridge_zone` V3a (`zone-v2` 25 feat, unweighted) + `Plant Final` | `00a8ddc` (`feat/ridge-v3`) | `0.051173` (`+23.78%` vs `EXP_PLANT_FINAL`, 0/10) | — | Không nộp | Val MAE `0.02887` (`db73fec2...`) — chứng minh Nghịch lý Học bắt chước |
| `EXP_RIDGE_V3C` | `2026-12-05` | Phong | `ridge_zone` V3c (`zone-v2` 25 feat, `exp τ=3.0`) + `Plant Final` | `00a8ddc` (`feat/ridge-v3`) | `0.052887` (`+27.92%` vs `EXP_PLANT_FINAL`, 0/10) | — | Không nộp | Val MAE `0.02766` (`4d71ed80...`), ESS `95.7%` — sát teacher nhất nhưng Energy/Carbon cao nhất |
| `EXP_ADAPTIVE_RIDGE_V2` | `2026-12-06` | Phong | `ridge-adaptive-v2` (`zone-v2` 25 feat, `none`) + `AdaptivePlantPolicy` | `feat/ridge-v3` | `0.172188` *(bùng nổ lạnh sâu)* | — | Không nộp | Val MAE `0.06582` (`b57aa051...`), `0 fallback` — `b8/fairbanks_8 = 1.35162` do ngoại suy bậc 2 (`below_heating_sq`) |
| `EXP_ADAPTIVE_RIDGE_V1` | `2026-12-06` | Phong | **`ridge-adaptive-v1` (`zone-v1` 18 feat, `none`, `α=1`) + `AdaptivePlantPolicy`** | `2786341` (`feat/ridge-v3`) | **`0.018574`** (`-6.38%` vs Teacher `0.01984`, `-55.07%` vs Gen 1) | — | **`0.02395`** | **Val MAE `0.07793` (`e569cd29...`), `0 fallback`, 38 tham số thuần NumPy — giảm `-53.70%` LB so với Gen 1 (`0.05173`) & `-67.70%` vs `pid_water` (`0.07414`)** |
| `EXP_RIDGE_V4_V2LIN` | `2026-12-07` | Phong | `ridge-v4-v2lin` (`zone-v2-linear` 23 feat, bỏ `e²`, `α=1`) + `AdaptivePlantPolicy` | `feat/ridge-v4` | `0.039987` (`-76.8%` vs `v2`, nhưng kém `v1`) | — | Không nộp | Val MAE `0.06997` (`3dbadfab...`), `0 fallback` — tách rạch ròi lỗi bậc 2 (`0.172 → 0.040`) vs Exposure Bias 5 đặc trưng động/AHU (`0.040 → 0.0186`) |
| `EXP_RIDGE_V4_REGIME_HC` | `2026-12-07` | Phong | `ridge-v4-regime-hc` (`zone-v1`, `heating_cooling` ngưỡng 15°C) + `AdaptivePlantPolicy` | `feat/ridge-v4` | `0.018574` *(fallback về `v1`)* | — | Không nộp | `regime_counts=[0, 8511840]` (`90e3188c...`) — bắt lỗi OAT bị scale ~`2972°C`, fallback an toàn về global Ridge |
| `EXP_RIDGE_V4_A1E5` | `2026-12-07` | Phong | `ridge-v4-a1e5` (`zone-v1` 18 feat, `none`, `α=1e5`) + `AdaptivePlantPolicy` | `feat/ridge-v4` | **`0.018480`** (`-0.51%` vs `v1`, thắng 6/10) | — | Chưa nộp | Val MAE `0.07841` (`28a24604...`), `0 fallback` — cải thiện cả 3 kịch bản khó nhất (`fairbanks_8`, `phoenix_4`, `fairbanks_7`) nhờ `α/N ≈ 0.012` |
| `EXP_RIDGE_V4_REGIME_COMF` | `2026-12-07` | Phong | `ridge-v4-regime-comf` (`zone-v1` 18 feat, `regime='comfort'`, 76 tham số) + `AdaptivePlantPolicy` | `feat/ridge-v4` | `0.017749` (`-4.44%` vs `v1`, `-10.54%` vs Teacher) | — | `0.02208` | Public LB giảm `-7.81%` vs `v1` (`0.02395`), `-70.22%` vs `pid_water`; Val MAE `0.06099`, `0 fallback`, SHA `f214cc2a...` |
| `EXP_RIDGE_V41_HC_MED` | `2026-12-08` | Phong | `ridge-v41-hc-med` (`zone-v1`, `heating_cooling` median OAT `2952.85`, `α=1e5`) + `AdaptivePlantPolicy` | `feat/ridge-v4` | `0.017994` (`-3.12%` vs `v1`, `b8/phoenix_4=0.02317`) | — | Chưa nộp | Phân bổ sạch `4.25M / 4.26M`, Val MAE `0.07282`, `0 fallback`, SHA `e239ed5f...` |
| `EXP_RIDGE_V41_4WAY_TANH` | `2026-12-08` | Phong | `ridge-v41-4way-tanh` (`zone-v1-tanh` 20 feat bị chặn, `comfort_hc`, `α=5e4`) + `AdaptivePlantPolicy` | `feat/ridge-v4` | `0.017749` (0 bùng nổ OOD, `b8/fb8=0.0475`) | — | Chưa nộp | Val MAE thấp nhất `0.04818` (`17b7cf6a...`) — chứng minh *Bounded `tanh` vs Unbounded `e²`* (an toàn hơn `e²` 28×) |
| `EXP_RIDGE_V41_COMF_A1E5` | `2026-12-08` | Phong | `ridge-v41-comf-a1e5` (`zone-v1`, `comfort`, `α=1e5`) + `AdaptivePlantPolicy` | `feat/ridge-v4` | `0.017639` (`-0.62%` vs `regime-comf`) | — | Chưa nộp | Val MAE `0.06262` (`8cbee833...`), `0 fallback` |
| `EXP_RIDGE_V41_4WAY` | `2026-12-08` | Phong | **`ridge-v41-4way` (`zone-v1` 18 feat, `comfort_hc` 4 chuyên gia, `α=5e4`, 152 tham số) + `AdaptivePlantPolicy`** | `feat/ridge-v4` | **`0.017316`** (**`-12.71%` vs Teacher, `-10.37%` vs Boosting!**) | — | **`0.02120`** | **#1 THẾ HỆ 2 TOÀN NHÓM! Vượt MLP V5 (`0.02122`), LightGBM V3 (`0.02127`) & Teacher (`0.02128`); giảm `-71.41%` LB vs `pid_water`! SHA `b9234516...`** |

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

## Kaggle Ridge simulator validation — 28/11/2026

| Notebook (`fmongnguyn/ridge-baseline`) | Experiment ID | Số cặp validation | Horizon | Thời gian máy chạy | Trạng thái | Kết quả (`pid_water` vs `ridge_zone`) |
| :--- | :--- | ---: | ---: | :--- | :--- | :--- |
| Version 1 (`train only`) | `ridge-zone-v1` | 0 (imitation only) | — | — | Hoàn thành (`Successful`) | Imitation Val MAE `0.1995` (vs train-mean `0.6852`); reload identical |
| Version 2 | `ridge-zone-v1-val2` | 2 | 8640 bước/cặp | ~35 phút | Hoàn thành | Kiểm chứng pipeline simulator vòng kín ổn định |
| Version 3 (`Ridge v1 - 10 scenarios`) | `ridge-zone-v1-val10` | 10 | 8640 bước/cặp | 2 giờ 43 phút | **Hoàn thành** | **`0.059071` vs `0.052133` (`-11.75%`)**, thắng **4/10**, `fallback_steps = 0` |

### Chi tiết 10 kịch bản holdout (`ridge-zone-v1-val10`, `SIMULATION_SEED = 42`)

Nguồn bằng chứng đã lưu local: `results/ridge-zone-v1-val10/validation_results.csv`, `validation_report.json`, `training_report.json` (`model_sha256: d41f21c25a6dbb9b30895be3b7e1f6f879ce0f921d5efac56bafd2b77a75e913`, `source_commit: 56de23fcbaa20c066c1687a8954694f1ddead1b7`).

| Building | Weather | `pid_water` | `ridge_zone` | Delta (`Ridge - PID`) | % thay đổi | Fallback | Kết quả |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `building_train_7` | `atlanta_8` | `0.04722` | `0.05139` | `+0.00417` | `+8.83%` | `0` | Thua |
| `building_train_7` | `denver_5` | `0.03590` | `0.03985` | `+0.00395` | `+11.01%` | `0` | Thua |
| `building_train_7` | `fairbanks_7` | `0.05337` | `0.05821` | `+0.00485` | `+9.08%` | `0` | Thua |
| `building_train_7` | `phoenix_3` | `0.04316` | `0.04998` | `+0.00682` | `+15.81%` | `0` | Thua |
| `building_train_7` | `singapore_6` | `0.03480` | `0.03323` | `-0.00157` | `-4.51%` | `0` | Thắng |
| `building_train_8` | `atlanta_1` | `0.02991` | `0.03195` | `+0.00205` | `+6.85%` | `0` | Thua |
| `building_train_8` | `denver_6` | `0.02045` | `0.02597` | `+0.00552` | `+27.01%` | `0` | Thua |
| `building_train_8` | `fairbanks_8` | `0.11142` | `0.09613` | `-0.01529` | `-13.72%` | `0` | Thắng |
| `building_train_8` | `phoenix_4` | `0.15254` | `0.10162` | `-0.05092` | `-33.38%` | `0` | Thắng |
| `building_train_8` | `singapore_7` | `0.06196` | `0.03299` | `-0.02897` | `-46.76%` | `0` | Thắng |
| **Trung bình 10 kịch bản** | — | **`0.05907`** | **`0.05213`** | **`-0.00694`** | **`-11.75%`** | **`0`** | **4/10 thắng** |

- **Tổng hợp theo building:** `building_train_7` thua **`+8.50%`** (`0.04289` → `0.04653`, thắng 1/5); `building_train_8` thắng **`-23.28%`** (`0.07525` → `0.05773`, thắng 3/5).
- **Tổng hợp theo thời tiết:** Thua cả **4/4** ở thời tiết ôn hòa/chuyển mùa không có trong tập train (`denver` `+16.81%`, `atlanta` `+8.06%`); thắng **2/2** ở `singapore` (`-31.56%`) và thắng đậm trên `building_train_8` ở `phoenix_4` (`-33.38%`), `fairbanks_8` (`-13.72%`).
- **Imitation metrics (`training_report.json`, 516.672 fit rows / 134.784 val rows):** Fit MAE `0.1865` / MSE `0.0754`; Temporal Val MAE **`0.1995`** / MSE **`0.0800`** (damper MAE `0.2277`, reheat MAE `0.1712`) so với train-mean MAE `0.6852` / MSE `0.5576`.
- **Giới hạn & bước tiếp theo:** Đây là điểm holdout local, chưa phải điểm leaderboard Kaggle; thời gian 2h43p là thời gian máy chạy Kaggle, không tính là giờ công cá nhân. Bước tiếp theo theo Phương án 1: thu `rollouts-v2-full` (đủ 20 cặp train buildings `1/2/4/5` × 5 thời tiết) đồng thời đóng gói `04_submission` để submit mốc Ridge v1.

Chi tiết trạng thái và giới hạn bằng chứng: [2026-11-27-baseline.md](2026-11-27-baseline.md), mục “10–11. Theo dõi và kết quả notebook Kaggle — 28/11/2026”.

Google Docs theo dõi: [Nhật ký thực hiện, thử nghiệm và kế hoạch báo cáo](https://docs.google.com/document/d/1SCMpxPBIKTViorR_-ry1XxWO6ssqhk10e0wdSNTqZ9w/edit).

## Kết quả đối chứng Ridge v2 (20 kịch bản train) & tối ưu tầng Plant — 29/11 đến 03/12/2026

- **Model Ridge v2 (`ridge-zone-v2-val10`):** Train trên đủ 20 kịch bản thuộc `buildings 1, 2, 4, 5` (`exp-quang-collect-rollouts`, `8.511.840` dòng fit, `model_sha256 = ed7584e04ac015b4e4ed8192cecd0cffa38dc1010821c51253e3ca5693b0a458`).
- **Imitation metrics:** Temporal Val MAE giảm từ `0.1995` (v1) xuống **`0.0734`** (damper `0.0972`, reheat `0.0497`).
- **Holdout 10 kịch bản (`SIMULATION_SEED = 42`, `fallback_steps = 0`):** Giảm từ `0.05907` (`pid_water`) và `0.05213` (Ridge v1) xuống **`0.04505`** (`-23.73%` vs `pid_water`, `-13.58%` vs v1, thắng **9/10** kịch bản; chỉ còn `building_train_8/denver_6` thua nhẹ `0.02295` vs `0.02045`).
- **Đối chiếu Public Leaderboard các preset tầng Plant (giữ cố định `zone_ridge.npz` v2):**
  - `baseline`: `0.06535` (`#59094831`)
  - `sensor_band`: `0.05623` (`#59120382`, `-13.96%` vs `baseline`)
  - `sensor_band_worst_zone`: **`0.05387`** (`#59120289`, `-17.57%` vs `baseline`, `-27.34%` vs `pid_water`)
  - `soft_fan_econ`: `0.05430` (`#59262715`, `+0.80%` vs `sensor_band_worst_zone`)
  - `occupancy_aware`: `0.05720` (`#59263678`, `+6.18%` vs `sensor_band_worst_zone`)
- **Bước tiếp theo trên nhánh `feat/plant-optimization`:** Dùng `notebooks/05_plant_optimization.ipynb` chạy `RUN_MODE = 'tune'` (trên `TUNE_SCENARIOS` tập train) và `RUN_MODE = 'evaluate'` (trên `EVAL_SCENARIOS` 10 holdout, tách đủ 4 chỉ số `Score`, `Comfort`, `Energy`, `Carbon`) để chốt cứng cấu hình `plant_config.json` trước khi chuyển sang cải tiến ML tầng Zone.

## Chốt Plant Final (`0.05173` LB) & Bảng 2×2 Ablation Ridge V3 — 04/12 đến 05/12/2026

- **Coordinate Search trên 5 kịch bản TRAIN (`plant-tune-v1` + `plant-tune-v1-resume`, 0% leakage, `0 fallback`):** Giảm từ `0.08372` (`sensor_band_worst_zone`) xuống **`0.07469`** (`-10.79%`, thắng 4/5 kịch bản, giảm đồng thời Comfort `-10.4%`, Energy `-15.4%`, Carbon `-6.8%`). Bộ tham số tối ưu `Plant Final` (`config_hash = 074095bf...`): `use_sensor_band=True`, `use_worst_zone=True`, `kp=0.35`, `fan_pressure_exponent=1.25`, `heating_only_pump=True`, `occupancy_mode='off'`.
- **Kiểm chứng độc lập 10 Holdout (`plant-eval-v1`, `buildings 7, 8`, `SIMULATION_SEED = 42`, `0 fallback`):**
  - `sensor_band` (V6): `0.04647` (`Comfort 0.05056 | Energy 0.04663 | Carbon 0.03405`)
  - `sensor_band_worst_zone` (V5): `0.04745` (`Comfort 0.03884 | Energy 0.07092 | Carbon 0.04979`)
  - **`tuned` (`Plant Final`):** **`0.04134`** (`Comfort 0.03646 | Energy 0.05603 | Carbon 0.04129`) — giảm **`-12.86%`** so với V5 (**thắng 9/10 holdout**), giảm đồng thời Comfort `-6.1%`, Energy `-21.0%`, Carbon `-17.1%`, và giảm **`-30.01%`** so với `pid_water` (`0.05907`).
  - **Public LB (`Ridge submit` V10 — `Ridge V2 + Plant Tuning`):** **`0.05173`** (`-3.97%` vs V5 `0.05387`, `-20.84%` vs Ridge v2 gốc `0.06535`, **`-30.23%`** vs `pid_water` `0.07414` — đồng bộ gần tuyệt đối với `-30.01%` Local CV).
- **Bảng 2×2 Ablation Ridge V3 trên cùng `Plant Final` (`074095bf`, 10 holdout, `0 fallback`):**

| Phiên bản | Đặc trưng | Trọng số Loss | ESS | Val MAE *(Open-loop)* | Val MSE | **10 Holdout Score** | Comfort | Energy | Carbon | Model SHA-256 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Ridge v2`** | `zone-v1` (18) | `none` | `1.000` | `0.07343` | `0.02386` | **`0.04134`** | **`0.03646`** | **`0.05603`** | **`0.04129`** | `ed7584e0...` |
| **`V3b`** | `zone-v1` (18) | `exp (τ=3.0)` | `0.957` | `0.06789` | `0.02376` | `0.04441` *(+7.43%)* | `0.03975` | `0.05933` | `0.04348` | `b00aa38a...` |
| **`V3a`** | `zone-v2` (25) | `none` | `1.000` | `0.02887` | `0.00687` | `0.05117` *(+23.78%)* | `0.04142` | `0.07495` | `0.05666` | `db73fec2...` |
| **`V3c`** | `zone-v2` (25) | `exp (τ=3.0)` | `0.957` | **`0.02766`** | **`0.00675`** | `0.05289` *(+27.92%)* | `0.04272` | `0.07744` | `0.05882` | `4d71ed80...` |

- **Kết luận khoa học:** Chứng minh tương quan ngược 100% (*Nghịch lý Học bắt chước*) ngay trong cùng 1 họ Ridge khi học từ teacher yếu `pid_water` (`0.07414`). Nút thắt nằm ở chất lượng Teacher — bước tiếp theo là thử nghiệm **Ridge (`zone-v1` & `zone-v2`) trên nền Adaptive Teacher `0.02128`** (đồng bộ cùng nhánh MLP `0.02122` của Quang và Boosting `0.02157` của Nguyên).

## Chưng cất Ridge trên Thế hệ 2 (`Adaptive Teacher 0.02128`) — Đột phá `0.01857` & Giải mã Ngoại suy Bậc 2 — 06/12/2026

- **Dữ liệu & Teacher đóng băng:** Huấn luyện trên bộ rollout 20 kịch bản train (`buildings 1, 2, 4, 5`, `8.511.840` dòng fit, `2.220.480` dòng temporal validation, `purge_steps = 288`, 0% leakage) từ `exp-quang-adaptive-rollouts` (`adaptive_teacher`, frozen champion `0.02128` LB / `0.01984` Holdout10; `best_config.json` SHA `a4b5ef33...`, `adaptive_plant_policy.py` SHA `1b243673...`).
- **Đánh giá vòng kín 10 kịch bản Holdout (`buildings 7, 8`, `8640` bước, `SIMULATION_SEED = 42`, `0 / 86.400 fallback`):**
  - Nguồn bằng chứng local: `results/ridge-adaptive-v1-eval/` (`model_sha256 = e569cd298390a2bb6d932897fc118c8af4da405da8696a47673d89950705478a`) và `results/ridge-adaptive-v2-eval/` (`model_sha256 = b57aa0511b5b2dfb798075ab4dd7747aa6b835709274aebea4cf504342a0fe39`).

| Building | Weather | `ridge-adaptive-v2` (`zone-v2`, 25 feat) | **`ridge-adaptive-v1` (`zone-v1`, 18 feat)** | Delta (`v1 - v2`) | % thay đổi | Comfort (`v1`) | Energy (`v1`) | Carbon (`v1`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `building_train_7` | `atlanta_8` | `0.09706` | **`0.01889`** | `-0.07818` | `-80.54%` | `0.01597` | `0.01565` | `0.03088` |
| `building_train_7` | `denver_5` | `0.01558` | **`0.01183`** | `-0.00374` | `-24.03%` | `0.00847` | `0.02674` | `0.00703` |
| `building_train_7` | `fairbanks_7` | `0.12040` | **`0.02321`** | `-0.09719` | `-80.72%` | `0.02088` | `0.01617` | `0.03725` |
| `building_train_7` | `phoenix_3` | `0.02119` | **`0.01607`** | `-0.00511` | `-24.14%` | `0.01205` | `0.03561` | `0.00861` |
| `building_train_7` | `singapore_6` | `0.01893` | **`0.01494`** | `-0.00399` | `-21.06%` | `0.01049` | `0.03502` | `0.00821` |
| `building_train_8` | `atlanta_1` | `0.02191` | **`0.01062`** | `-0.01129` | `-51.53%` | `0.00667` | `0.01203` | `0.02106` |
| `building_train_8` | `denver_6` | `0.01125` | **`0.00792`** | `-0.00333` | `-29.60%` | `0.00428` | `0.02062` | `0.00614` |
| `building_train_8` | `fairbanks_8` | `1.35162` | **`0.04353`** | `-1.30808` | **`-96.78%`** | `0.02743` | `0.03935` | `0.09602` |
| `building_train_8` | `phoenix_4` | `0.04384` | **`0.02611`** | `-0.01774` | `-40.45%` | `0.01514` | `0.06885` | `0.01626` |
| `building_train_8` | `singapore_7` | `0.02010` | **`0.01260`** | `-0.00750` | `-37.30%` | `0.00747` | `0.03279` | `0.00782` |
| **Trung bình 10 Holdout** | — | `0.17219` | **`0.01857`** | **`-0.15361`** | **`-89.21%` (10/10 thắng)** | **`0.01289`** | **`0.03028`** | **`0.02393`** |

- **Phát hiện khoa học đột phá:**
  1. **Ridge tuyến tính 38 tham số vượt cả Teacher và Boosting trên 10 Holdout:** `ridge-adaptive-v1` đạt **`0.01857`**, vượt `adaptive_teacher` (`0.01984`, `-6.38%`), vượt `Adaptive + ColdGated HGB` của Nguyên (`0.01932`, `-3.86%`) và giảm **`-55.07%`** so với Thế hệ 1 `Plant Final` (`0.04134`). Hiệu ứng làm mượt tuyến tính (*Linear Action Smoothing*) lọc bỏ dao động bật-tắt cao tần ở tầng Zone mà không đánh mất cấu trúc điều khiển tối ưu của Teacher.
  2. **Bùng nổ ngoại suy đa thức trên khí hậu lạnh OOD (`zone-v2`):** Dù `zone-v2` giảm Open-loop Val MAE `-15.5%` (`0.07793 → 0.06582`) và Val MSE `-30.8%` (`0.02713 → 0.01878`), hai đặc trưng bậc 2 không chặn (`below_heating_sq`, `above_cooling_sq`) gây ngoại suy bùng nổ khi gặp lệch nhiệt sâu trên `b8/fairbanks_8` (`Comfort = 2.18568`, `Score = 1.35162`). Bỏ đặc trưng bậc 2 (`zone-v1` có tính ổn định Lipschitz toàn cục) kéo `fairbanks_8` giảm `-96.78%` và thắng **10/10** kịch bản holdout.
  3. **Quyết định thực nghiệm:** KHÔNG nộp `ridge-adaptive-v2`, KHÔNG chạy `exp` weighting (làm giảm trọng số đúng các bước lạnh sâu cần học) và KHÔNG chạy lại `Plant Tuning` trên `AdaptivePlantPolicy` (để giữ kiểm soát biến số với MLP/Boosting). Đã nộp `ridge-adaptive-v1` lên Kaggle (`Adaptive Ridge Submit` Version 1) và đạt **`0.02395` Public LB** (`-53.70%` vs Gen 1 `0.05173`, `-67.70%` vs `pid_water` `0.07414`).

## Đột phá Ridge V4 (`feat/ridge-v4`) — `ridge-v4-regime-comf` đạt `0.01775` Holdout10 & Chuỗi Ablation 3 điểm — 07/12/2026

- **Nâng cấp kỹ thuật trên `feat/ridge-v4` (68/68 unit test PASS):** Thêm schema `zone-v2-linear` (23 đặc trưng bỏ `e²`), `Regime-Conditioned Ridge` (`none` | `heating_cooling` | `comfort`), train batch 4 model trong 1 phiên `03` (~3 phút CPU, `Internet: Off`) và chạy song song 4 CPU workers (`NUM_WORKERS = 4`, `fork`) trong `06_eval` (~35 phút/model).
- **Nguồn bằng chứng local:** `results/ridge-adaptive-v4-train/batch_training_summary.json` và `results/ridge-adaptive-v4-eval/{evaluation_summary.csv, evaluation_results.csv, evaluation_report.json}` (`10 holdout`, `8640` bước, `seed = 42`, `0 / 86.400 fallback` cho cả 4 model).

| Model | Schema / Regime / `α` | Val MAE *(open)* | Val MSE | **10-Holdout CV** | Comfort | Energy | Carbon | Model SHA-256 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`ridge-v4-regime-comf`** | `zone-v1` (18) / **`comfort`** (5.30M / 3.21M) / `1.0` | **`0.06099`** | **`0.01843`** | **`0.01775`** *(thắng 8/10 vs `v1`; **LB `0.02208`**)* | **`0.01131`** | `0.03094` | **`0.02388`** | `f214cc2a...` *(V2 — **`-7.81%` LB vs `v1`**)* |
| **`ridge-v4-a1e5`** | `zone-v1` (18) / `none` / **`1e5`** | `0.07841` | `0.02735` | **`0.01848`** *(thắng 6/10 vs `v1`)* | `0.01278` | **`0.03017`** | **`0.02388`** | `28a24604...` |
| `ridge-adaptive-v1` *(mốc)* | `zone-v1` (18) / `none` / `1.0` | `0.07793` | `0.02713` | `0.01857` *(LB `0.02395`)* | `0.01289` | `0.03028` | `0.02393` | `e569cd29...` |
| `ridge-v4-regime-hc` | `zone-v1` (18) / `heating_cooling` (`[0, 8.51M]`) / `1.0` | `0.07793` | `0.02713` | `0.01857` *(fallback)* | `0.01289` | `0.03028` | `0.02393` | `90e3188c...` |
| `ridge-v4-v2lin` | `zone-v2-linear` (23, bỏ `e²`) / `none` / `1.0` | `0.06997` | `0.02123` | `0.03999` (`b8/fb8=0.1021`) | `0.03338` | `0.05036` | `0.04945` | `3dbadfab...` |
| `ridge-adaptive-v2` *(mốc)* | `zone-v2` (25, có `e²`) / `none` / `1.0` | `0.06582` | `0.01878` | `0.17219` (`b8/fb8=1.3516`) | `0.25619` | `0.04921` | `0.04315` | `b57aa051...` |

- **4 phát hiện chính:**
  1. **`regime='comfort'` (76 tham số thuần NumPy) lập kỷ lục CV10 mới `0.01775`:** Giảm đồng thời Val MAE `-21.7%`, Val MSE `-32.1%` và 10-Holdout `-4.44%` (Comfort `-12.2%`), vượt `Adaptive Teacher` (`0.01984`) `-10.54%` và `ColdGated Boosting` (`0.01932`) `-8.13%`. Chỉ thua nhẹ `v1` trên đúng 2 kịch bản cực trị `b8/fairbanks_8` (`0.04640` vs `0.04353`) và `b8/phoenix_4` (`0.02833` vs `0.02611`).
  2. **Điều chuẩn L2 thực chất (`alpha = 1e5`, `α/N ≈ 0.012`):** Cải thiện `0.01857 → 0.01848` và thắng đúng 3 kịch bản cực trị (`b8/fairbanks_8: 0.04306`, `b8/phoenix_4: 0.02585`, `b7/fairbanks_7: 0.02266`).
  3. **Chuỗi Ablation 3 điểm (`0.17219 → 0.03999 → 0.01857`):** Tách rõ **76.8%** cú sập đến từ bậc 2 không chặn `e²`, phần còn lại đến từ *Exposure Bias* vòng kín của 5 đặc trưng động/ngữ cảnh AHU trong mô hình tuyến tính.
  4. **Kiểm toán `regime_counts` bắt lỗi OAT:** `ridge-v4-regime-hc` có `regime_counts = [0, 8511840]` vì `outside_air_temperature_sensor` bị double-scale lên ~`2972°C`; định hướng V4.1 sẽ dùng ngưỡng trung vị tự học từ `X_train` (`np.median`), kết hợp `comfort × heating_cooling` (4 chuyên gia) + `alpha=1e5` và tùy chọn `tanh` bị chặn Lipschitz.
