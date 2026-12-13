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
| `EXP_RIDGE_V5B_4WAY` | `2026-12-08` | Phong | **`v5b_res_4way_s100_d075` (`zone-v1`, `comfort_hc`, `α=5e4`, `s=1.0`, `d=0.75K`, 76 tham số) + `FastThermalLoadPolicy`** | `feat/ridge` | **`0.009571`** (`-0.59%` vs Gen-3 Teacher, **10/10 thắng**) | — | **`0.01261`** | **Vượt `FastThermalLoadPolicy` (`0.01269`, `-0.63%` LB), giảm `-82.99%` LB vs `pid_water`; Triple-Win (Comfort `-9.7%`); SHA `802f07b1...`** |
| `EXP_RIDGE_V6_ZS_TUNED` | `2026-12-09` | Phong | `v6_v22_res_s100_m005_g6` (Zero-Shot V5-B `802f07b1...`, `grace=6, margin=0.05`) + `VacancyAwareThermalPolicy` | `feat/ridge` | `0.007552` (`-0.64%` vs `v22`, 9/10 thắng) | — | Không nộp | Đối chứng Zero-Shot vượt rõ bản không Ridge `v22_teacher_m005_g6` (`0.007571`) |
| `EXP_RIDGE_V6_PURE_ML` | `2026-12-09` | Phong | **`v6op_4way_v2lin_s125_d100` (`zone-v2-linear` 23 feat, `comfort_hc`, `s=1.25, d=1.0K`, giữ nguyên `v22` gốc)** | `feat/ridge` | **`0.007558`** (`-0.56%` vs `v22`, **10/10 thắng**) | — | **`0.01023`** | **V2 (`-0.49%` vs `v22` `0.01028`) — Thuần ML mạnh gấp 2× Zero-Shot, Triple-Win, chữa dứt điểm `b8/fairbanks_8`; SHA `42fa1cfd...`** |
| `EXP_RIDGE_V6_TUNED` | `2026-12-09` | Phong | **`v6op_4way_v2lin_s100_d075_tuned` (`zone-v2-linear`, `comfort_hc`, `s=1.0, d=0.75K`, `grace=6, margin=0.05`)** | `feat/ridge` | **`0.007540`** (**`-0.79%` vs `v22`, `-87.23%` vs `pid_water`**) | — | **`0.01018`** | **V1 (`-0.97%` vs `v22`, `-86.27%` vs `pid_water`) — Kỷ lục CV10 & Public LB toàn dự án (`0.0075403`, Val $R^2=0.4045$, `0 fallback`); SHA `ac904116...`** |
| `REF_ADAPTIVE_V1` | `2026-12-03` | Quang | `adaptive_plant` (`TEAM_ADAPTIVE_V1_CONFIG`) | `feat/mlp` | **`0.01984`** | — | **`0.02128`** | Mốc anchor của nhóm (`exp-quang-adaptive-plant-opt` / `exp-quang-submit-adaptive`) |
| `EXP_ADAPTIVE_BOOST_V2` | `2026-12-04` | `ngynkybyrd` | `contextual_adaptive_boosting` (`load_margin_plus_cold_boost`) | `048710b` / `1587569` | **`0.01932`** (`-2.62%` vs `0.01984`) | — | **`0.02157`** | `13b-validate-adaptive-boosting` v2; `zone_boosting_distilled.npz` (`8280d111...`); `14-submission-adaptive-boosting` v1 (`+1.36%` vs `0.02128` LB); chi tiết tại `2026-12-05-adaptive-boosting.md` |
| `EXP_ADAPTIVE_BOOST_V3` | `2026-12-08` | `ngynkybyrd` | **`adaptive_boosting_v3` (`lgbm_cold_gated` trên 100% Frozen Plant)** | `c30b69b` (`feat/adaptive-boosting`) | **`0.019776`** (`-0.31%` vs `0.019837`, PASS 2 gate) | — | **`0.02127`** (`#59511514`) | Train 20 scen × 8640 từ `exp-quang-adaptive-rollouts` (`4.26M` dòng, Val MAE `0.00317`, `ed84a743...`); vượt cả V2 (`0.02157`, `-1.39%`) lẫn Anchor (`0.02128`); `lgbm_direct=0.02195`, `hgb_direct=0.02460`; `20-submission-adaptive-boosting-v3` v1 (`scriptVersionId=379570525`); chi tiết tại `2026-12-08-adaptive-boosting-v3.md` |
| `EXP_THERMAL_BOOST_V4` | `2026-12-09` | `ngynkybyrd` | **`thermal_boosting_v4` (`hgb_l2_s100_d075` trên Gen-3 `FastThermalLoadPolicy`)** | `9fcfdc3` (`feat/adaptive-boosting`) | **`0.009570`** (`-0.60%` vs `0.009628`, **10/10 wins**, PASS 2 gate) | — | **`0.01261`** (`#59597486`) | Train 20 scen × 8640 từ `fmongnguyn/collect-thermal-rollouts` (`4.25M` fit / `1.11M` val, `zone-v4-thermal` 30 features; Val MAE `0.00396K`, Val $R^2=0.9392$, `1bdf7860...`); vượt `thermal_teacher` (`0.01269` LB) và ngang Thermal Ridge V5-B (`0.01261` LB) với `0` fallback; `23-submission-thermal-boosting-v4` v1; chi tiết tại `2026-12-09-thermal-boosting-v4.md` |
| `EXP_THERMAL_BOOST_V5` | `2026-12-10` | `ngynkybyrd` | **`thermal_boosting_v5` (`v5c_occ_aware_soft`: HGB+LGBM Ensemble + Reward-Aligned Allocator + Occupancy-Aware Soft Eco)** | `5f4b767` (`feat/adaptive-boosting`) | **`0.008106`** (`-15.30%` vs V4 `0.009570`, **`-15.81%`** vs teacher, **10/10 wins**, `worst_reg -7.96%`) | — | **`0.01159`** (`#59613291`) | NB 24 (`24-ablate-thermal-boosting-v5`, v1) & NB 25 (`25-submission-thermal-boosting-v5`, v1): 50/50 `HGB L2 + LGBM L2`, 11 setpoints, `COP=3.5`, pump pressure modulation, reward-aligned `_cost()`, `eco_cost_weight=0.05`, `margin=0.05K`, `0` fallback; `-8.09%` Public LB vs V4 `0.01261` |
| `EXP_THERMAL_BOOST_V51` | `2026-12-10` | `ngynkybyrd` | **`thermal_boosting_v51` (`v51e_full_combo` / `v51c_boiler_boost` / `v51d_2d_pressure`)** | `5f4b767` (`feat/adaptive-boosting`) | **`0.007770`** (`-4.14%` vs V5 `0.008106`, **`-19.30%`** vs teacher) | — | — *(chuyển sang V6 Gen-3.5)* | NB 26 (`26-ablate-thermal-boosting-v51`, v1, `0` fallback): `v51c_boiler_boost = 0.007774` giảm Comfort `-59.2%` (`fairbanks_8` `-10.4%`); `v51d_2d_pressure = 0.007878` thắng `10/10` (`worst_reg -0.45%`) |
| `EXP_THERMAL_BOOST_V6` | `2026-12-10` | `ngynkybyrd` | **`thermal_boosting_v6` (`v6_ens_g6_m005_s125` trên Gen-3.5 `VacancyAwareThermalPolicy`)** | `1c4917d` (`feat/adaptive-boosting`) | **`0.0075302`** (`-0.926%` vs `v22` `0.0076006`, **9/10 wins**, PASS gate, **#1 mới toàn nhóm**, vượt Ridge V6 `0.0075403`) | — | `PENDING` (`#59661591`, NB 30 v1) | NB 27 (20 Vacancy Rollouts, `r_free MAE 0.01959K`), NB 28 (`zone-v6-vacancy` 33 features: `v6_lgbm_huber` Val $R^2=0.9134$ `-74.31%` MAE, `v6_hgb_l2` $R^2=0.8907$), NB 29 (`v6_ens_g6_m005_s125 = 0.0075302`, `v6_hl_g6_m005_2d_s125 = 0.0075310`, `v6_pure_hl_s100 = 0.0075613` `10/10` wins, `0` fallback), NB 30 gateway `building_train_1/atlanta_2` reward `-26.2442` (`-2.18%` vs `v22` `-26.8300`) |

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

## Kaggle Ridge-anchored MLP validation — 02/12/2026

- **Training notebook (`exp-quang-ridge-mlp-controlled`)**: `status = trained_not_closed_loop_validated`, `train_rows = 1,059,840`, `valid_rows = 276,480`, `epochs = 12`, `hidden_dim = 64`, `num_blocks = 1`, `best_val_mae = 0.021017`, `residual_target_clipped_fraction = 0.140802`, `torch_numpy_max_abs_error = 4.17e-7`. Anchor Ridge hash khóa theo submission V5: `ed7584e04ac015b4e4ed8192cecd0cffa38dc1010821c51253e3ca5693b0a458`, `mlp_sha256 = 597a264f76e55f022301e02a23d5ccb1866acfdd5ad761fb211bdd472f6e914b`.
- **Validation notebook (`exp-quang-validate-anchored-mlp`)**: `status = complete_holdout_10`, `10` kịch bản × `5` controller × `8,640` bước, chạy CPU `26,665.7s`, `fallback_steps = 0`, `reference_parity_check = true`. Tất cả dùng Plant `USE_SENSOR_BAND = True`, `USE_WORST_ZONE = True`, `pump_fix = False` (trừ đối chứng `ridge_pumpfix`).

| Controller | Mean Score (10 scen) | Delta vs `ridge_reference` | Cải thiện tương đối | Thắng | Worst rel. regression | Worst LOO mean delta | Gate (`mean>=5%`, `wins>=7/10`, `worst<=10%`, `LOO>0`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`ridge_reference`** | **`0.047448`** | — | — | — | — | — | Reference (V5 config) |
| `ridge_pumpfix` | `0.047544` | `+0.000096` | `-0.20%` | 2/10 | `+1.75%` | `+0.000181` | `False` |
| `mlp_alpha025` | `0.047981` | `+0.000534` | `-1.12%` | 3/10 | `+5.88%` | `+0.000807` | `False` |
| `mlp_alpha050` | `0.048641` | `+0.001193` | `-2.51%` | 2/10 | `+10.69%` | `+0.001616` | `False` |
| `mlp_alpha100` | `0.050485` | `+0.003037` | `-6.40%` | 1/10 | `+14.88%` | `+0.003586` | `False` |

### Chi tiết 10 kịch bản (`paired_comparison.csv`)

| Building | Weather | `ridge_reference` | `mlp_alpha025` | `mlp_alpha050` | `mlp_alpha100` | `ridge_pumpfix` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `building_train_7` | `atlanta_8` | `0.025509` | `0.025510` | `0.025749` | `0.027241` | `0.025585` |
| `building_train_7` | `denver_5` | `0.034715` | `0.035227` | `0.034366` | `0.036416` | `0.035322` |
| `building_train_7` | `fairbanks_7` | `0.034924` | `0.034682` | `0.035495` | `0.038012` | `0.034976` |
| `building_train_7` | `phoenix_3` | `0.043445` | `0.044076` | `0.044134` | `0.045081` | `0.043166` |
| `building_train_7` | `singapore_6` | `0.037655` | `0.038784` | `0.039220` | `0.043259` | `0.038277` |
| `building_train_8` | `atlanta_1` | `0.018761` | `0.019187` | `0.019527` | `0.021391` | `0.018836` |
| `building_train_8` | `denver_6` | `0.024645` | `0.022717` | `0.022029` | `0.022743` | `0.024821` |
| `building_train_8` | `fairbanks_8` | `0.105806` | `0.108162` | `0.111297` | `0.119060` | `0.106007` |
| `building_train_8` | `phoenix_4` | `0.098731` | `0.098222` | `0.098927` | `0.100482` | `0.098825` |
| `building_train_8` | `singapore_7` | `0.050285` | `0.053244` | `0.055661` | `0.051165` | `0.049621` |

- **Kết luận & quyết định:** Ba cấu hình MLP residual đều **không đạt gate** và tệ dần đơn điệu theo `alpha` (`0.047448` → `0.047981` → `0.048641` → `0.050485`); `ridge_pumpfix` cũng kém hơn `ridge_reference` (`0.047544` vs `0.047448`, thắng 2/10). **Không submit MLP**; giữ `ridge_reference` (V5) làm baseline hiện tại và chuyển hướng khỏi imitation PID. Tài liệu thiết kế: [2026-12-01-mlp-next-experiment.md](2026-12-01-mlp-next-experiment.md).

## Kaggle Direct-Reward Optimization & `AdaptivePlantPolicy` — 02/12/2026

- **Notebook (`exp-quang-adaptive-plant-opt`, Version 1 / `scriptVersionId=376954461`)**: `status = complete_holdout_10`, `10` kịch bản × `4` controller × `8,640` bước, chạy CPU `36,812.0s` (`10h 13m 32s`).
- **Tối ưu trực tiếp trên 8 kịch bản train (`building_train_1/2/4/5`, `fast_steps=864`, `confirm_steps=2880`, `n_iterations=8`, `pop_size=4`, `workers=4`)**:
  - `adaptive_default` (confirm): `mean_score = 0.033152`, `max_score = 0.118125`, `objective = 0.050870`.
  - `adaptive_optimized` (confirm `candidate_rank=1`): `mean_score = 0.026099`, `max_score = 0.093434`, `objective = 0.040114`.

| Controller | Mean Score (10 scen) | Delta vs `ridge_reference` | Cải thiện tương đối | Thắng | Worst rel. regression | Worst LOO mean delta | Gate (`mean>=5%`, `wins>=7/10`, `worst<=10%`, `LOO>0`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `ridge_reference` | `0.047448` | — | — | — | — | — | Reference (V5 config) |
| `pid_water` | `0.059071` | `+0.011624` | `-24.50%` | 3/10 | `+85.12%` | `+0.013382` | `False` |
| `adaptive_default` | `0.027047` | `-0.020401` | **`+43.00%`** | **10/10** | **`-5.13%`** | `-0.015493` | **`True`** |
| **`adaptive_optimized`** | **`0.019837`** | **`-0.027610`** | **`+58.19%`** | **10/10** | **`-45.39%`** | `-0.023392` | **`True`** |

### Chi tiết 10 kịch bản (`adaptive-val-full/paired_comparison.csv`)

| Building | Weather | `ridge_reference` | `pid_water` | `adaptive_default` | `adaptive_optimized` | Delta (`opt - ridge`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `building_train_7` | `atlanta_8` | `0.025509` | `0.047222` | `0.023813` | `0.013931` | `-0.011578` |
| `building_train_7` | `denver_5` | `0.034715` | `0.035902` | `0.018060` | `0.012256` | `-0.022459` |
| `building_train_7` | `fairbanks_7` | `0.034924` | `0.053367` | `0.033134` | `0.017587` | `-0.017337` |
| `building_train_7` | `phoenix_3` | `0.043445` | `0.043157` | `0.023808` | `0.016574` | `-0.026871` |
| `building_train_7` | `singapore_6` | `0.037655` | `0.034801` | `0.023799` | `0.016392` | `-0.021262` |
| `building_train_8` | `atlanta_1` | `0.018761` | `0.029906` | `0.013999` | `0.009365` | `-0.009396` |
| `building_train_8` | `denver_6` | `0.024645` | `0.020446` | `0.011597` | `0.006906` | `-0.017739` |
| `building_train_8` | `fairbanks_8` | `0.105806` | `0.111418` | `0.067866` | `0.056390` | `-0.049417` |
| `building_train_8` | `phoenix_4` | `0.098731` | `0.152535` | `0.034156` | `0.033157` | `-0.065573` |
| `building_train_8` | `singapore_7` | `0.050285` | `0.061958` | `0.020235` | `0.015814` | `-0.034471` |

- **Kết luận & quyết định:** Cả `adaptive_default` và `adaptive_optimized` đều **đạt gate tuyệt đối (thắng 10/10 kịch bản holdout)**; `adaptive_optimized` giảm mean score tới **58.19%** so với V5 `ridge_reference` (`0.047448` → `0.019837`) và kịch bản yếu nhất vẫn tốt hơn `ridge_reference` **45.39%**. Bước tiếp theo: submit `notebooks/12_submit_adaptive_policy.ipynb` gắn Input `Smart Buildings Competition` + Output của `exp-quang-adaptive-plant-opt` (`adaptive-opt-full/best_config.json`), sau đó có thể tối ưu thêm `fairbanks_8` (nút cổ chai còn lại ở `0.056390`) nếu cần nâng tiếp trên leaderboard.

## Kaggle efficiency screen đủ30 ngày — 05/12/2026

Notebook `soraking2k6/exp-quang-optimize`, version1/run378309374, runtime2h09m28s.
Hoàn tất20 episode trên5 train pairs,8.640 bước/episode, seed42,4 workers.
Các số sau là **mean5 train**, không thuộc các cột validation10 hoặc Public LB.

| Controller | Mean5 train | Thay đổi score vs champion | Thắng | Train gate |
| --- | ---: | ---: | ---: | --- |
| champion | 0.030440097 | — | — | Đối chứng |
| pressure_reset | 0.029934130 | -1,66% | 4/5,1 hòa | Không đạt5% |
| lead1 | 0.044767912 | +47,07% | 0/5 | Không đạt |
| lead2_margin03 | 0.042045537 | +38,13% | 0/5 | Không đạt |

Đã đối chiếu20 receipt/SHA/source và tái tính report từ Output tải xuống.
Không candidate nào đạt train gate; validation10 không chạy và không xuất bundle
submission. Không nộp notebook19 từ Output này; giữ Public0,02122 hiện tại.
Kết quả chưa đạt mục tiêu0,01. Chi tiết và provenance:
[2026-12-05-efficiency-research.md](2026-12-05-efficiency-research.md#kaggle-notebook18-v1-hoàn-tất--run378309374).

## Kaggle full-reward search V1/run378359282 — 05/12/2026

Runtime theo ảnh1h48m55s. Report ghi8 trial sàng lọc trên2 train pairs,
22 episode mới đủ8640 bước và tái dùng baseline notebook18. Bảng cuối trên5
train pairs: champion0,030440097; pressure_reset0,029934130(-1,66%);
trial03=0,030220214(-0,72%,thắng3/5,LOO delta dương);
trial05=0,034087056(+11,98%,thắng2/5,worst regression43,57%).

Không ứng viên đạt gate,selected=null; validation10 không chạy và không xuất
bundle. Chưa nộp19,giữ Public0,02122. Đây là mean train5,không phải Public mới;
mục tiêu0,01 chưa đạt. Đã cập nhật Mốc18 vào Nhật ký Quang trên Google Docs.
Bằng chứng đọc từ JSON preview và tỷ lệ đã tính lại, chưa audit receipt từng
episode: [provenance](evidence/reward-search-378359282/provenance.json).

## Thermal load controller — đối chứng local đủ30 ngày, 05/12/2026

Sau hai vòng dò tham số chưa đạt, thay điều khiển zone bằng nhận dạng tải nhiệt
online và tính ngược action, ghép đúng sensor trễ và chặn lưu lượng tại giới hạn
công suất coil. Source/config cố định trước development; không dùng trạng thái
simulator, building/weather ID hoặc thời tiết tương lai khi inference.

| Panel local,8640 bước/episode,seed42 | Champion | Load v2 | Giảm mean | Thắng |
| --- | ---: | ---: | ---: | ---: |
| Train5,10 episode | 0.030440097 | 0.017762564 | 41.65% | 5/5 |
| Development10,20 episode | 0.019837183 | 0.009628108 | 51.46% | 10/10 |

Cả hai gate đạt. Development: cặp ít cải thiện nhất giảm35.09%, worst LOO mean
delta=-0.008338551; comfort/energy/carbon mean giảm95.10%/25.54%/12.34%.
Các episode dở do khởi động lại máy được lưu riêng và chạy lại cùng seed;
không tính trajectory ngắn vào mean. Development dùng cùng môi trường local,
không nhập score Kaggle làm baseline. Đây là panel đã dùng trước đây.

Đã đóng gói `notebooks/21_submit_thermal_load.ipynb`, chỉ Input Competition,
CPU/None,InternetOff; không cần train offline hoặc Output notebook20. Bản tính
nhanh khớp mọi action trên15 trajectory candidate đầy đủ;66 unittest qua.
**Mean local đã dưới0.01; chưa có Public mới, chưa xác nhận mục tiêu Public.**

[Report](evidence/thermal-controller/development_report.json),
[paired CSV](evidence/thermal-controller/development_paired.csv),
[biểu đồ](evidence/thermal-controller/development30.png),
[nghiên cứu và giới hạn](2026-12-05-efficiency-research.md).


## V26: tiếp tục phân tích lỗi — 10/12/2026

Public đã ghi nhận vẫn0,01028; chưa xác nhận mục tiêu<0,0095.
Hai thử nghiệm đã kiểm tra raw/source/reward và loại theo gate có trước:

| Thử nghiệm | Phạm vi local | V22 cùng độ dài | Candidate | Giảm score | Quyết định |
| --- | --- | ---: | ---: | ---: | --- |
| Dự báo chọn lịch chuẩn bị | Phoenix14ngày |0.013593442|0.013537601|0.4108%|Trượt5% và0/10 lần chọn lịch mới |
| Làm lạnh từng đợt0.5K | Phoenix7ngày |0.012349300|0.012857534|-4.1155%|Loại; lưu lượng tăng6.94%, thời gian chạy không giảm |

Năm ca train30ngày của sửa cảm biến trễ lúc đổi lịch đang được chạy lại
vào thư mục mới sau khởi động lại máy; các ca dở trước đây giữ nguyên và
không gán điểm cuối. Chỉ sau khi đủ5ca và đạt gate cố định mới chạy stress
4ca quán tính nhiệt0.5x/1.5x. Không đổi gate, chưa xuất hoặc nộp notebook.
Chi tiết và đường dẫn bằng chứng: [nghiên cứu V26](2026-12-10-v26-research.md).


## V28: đổi lịch đã kiểm chứng đủ development10 — 10/12/2026

Đủ10ca×8640bước: V22 mean0.007600565→Aligned0.007439643, giảm2.1172%, thắng10/10. Raw/source/exogenous/reward đã kiểm tra độc lập, component gate đạt; final combined10% gate chưa đạt. Khoảng98.1% phần giảm đến từ comfort, năng lượng/carbon gần như giữ nguyên.

Bộ kiểm tra dự báo online theo độ trễ cảm biến trượt vì các đợt hồi nhiệt sau cuối tuần có lỗi6–8K ở vài phòng. Thay oracle forcing vẫn còn lỗi; ràng buộc hệ số HVAC cũng trượt prescreen. Không dùng các mô hình này trong bản nộp. Đang kiểm tra bản sao simulator/RNG để đo tiềm năng tiết kiệm năng lượng bằng thí nghiệm nhánh local. Không thay simulator/reward chính thức.

Public vẫn0.01028, chưa xác nhận<0.0095; chưa xuất notebook mới. Chi tiết: [nghiên cứu V28](2026-12-10-v28-research.md).


## V29: các nhánh năng lượng đã chốt — 10/12/2026

Oracle hồi nhiệt sớm: đủ15nhánh24h/5gốc, baseline/root khớp, mean mức giảm local1.4824%; không là điểm tháng hoặc cận vật lý. CalibratedMargin7ngày giảm0.5848%<gate1%; HeldCooling Phoenix tăng3.0502%; TriggeredHeating7ngày có false positive vì0lần hồi sớm. Lượt16ngày phủ hồi cuối tuần chỉ giảm1.3376%<2%, comfort Fairbanks tăng0.000322508>0.0002: loại, không chạy train tháng. Public vẫn0.01028, chưa xuất notebook mới.

Nhật ký Quang đã bổ sung Mốc33–43, giữ nguyên toàn bộ nội dung cũ qua đối chiếu export. [Biên nhận](evidence/diary-20261210-followup/update_receipt.json); [nghiên cứu V29](2026-12-10-v29-research.md).

## V30: tiếp tục sau khi người thực hiện mở lại goal — 10/12/2026

PressureFrontier replay đủ5train×8640bước: mọi action reference khớp; proxy allocation giảm0.4287%<gate2%, không mở rollout reward. Hai profile sưởi muộn0.5giờ/ramp1giờ đã khóa source và gate trước4screen16ngày trên Fairbanks/Denver. Hiện đang chạy, chưa có score cuối. Không coi energy trong giờ chuẩn bị là toàn bộ tiết kiệm. [Nghiên cứu V30](2026-12-10-v30-research.md); [trạng thái hiện hành](evidence/v30-continuation-20261210/state.json).


## V30 đã chốt và V31 giả thuyết kết hợp — 10/12/2026

Bốn screen16ngày timing hoàn tất: late0.5h giảm mean2.5765%, ramp1h giảm3.0660%,
nhưng cả hai trượt comfort gate; giữ nguyên kết luận này, không gọi là đạt.
Classifier vacancy logistic không có threshold calibration hợp lệ nên trượt
coverage. Exact-state probe đủ20gốc/60nhánh, oracle local giảm2.1799%<5%; đã
kiểm tra độc lập raw/source/reward và phân tách sai số gain. Nhật ký Quang
đã lưu Mốc44–48. [Nghiên cứu V30](2026-12-10-v30-research.md).

V31 là giả thuyết nguồn mới: kết hợp sửa band trễ, margin nhân quả, timing1h,
pressure frontier và grace3bước. Mọi standalone gate cũ giữ kết luận trượt.
Protocol mới dùng official total reward (comfort vẫn có trọng số0.6), công khai
component deltas; min5%train screen và final10%development, cộng pair/LOO và
stress quán tính/sparse arrival trước export. Năm screen16ngày đang chạy,
chưa có score cuối; không cộng tỷ lệ từng component thành dự báo Public.


## V31 kết luận và V32 đối chứng pressure — 10/12/2026

V31 đủ5ca16ngày: v22 mean0.01533553914→0.01507335512, giảm1.70965%, thắng5/5,
trượt5%gate. Đã kiểm tra độc lập raw/source/metadata/exogenous/reward và tất cả
row/comfortdelta. Không fulltrain hoặc export cấu hình này.

V32 chỉ tắt pressure_frontier, giữ nguyên mọi option/mã khác: Fairbanks16ngày
0.04663904510, giảm5.5731%vs v22 và4.6684%vs bản có pressure. Comfort thấp hơn
v22 0.000263113, nhưng cao hơnAligned0.000405761. Cold prescreen5%đạt;
4ca còn lại đang chạy cùng cấu hình để xétwholepanel5%, chưa có kết luận toàn
panel. Lõi standalone đã action-exact trênPython3.13.15/NumPy2.1.3 (13824action
cópressure,4608khôngpressure,reset288mỗi profile); không làRPC/container hoặc
chứng nhậnscore. Nhật ký Quang đã lưuMốc50–52. [Nghiên cứuV32](2026-12-10-v32-research.md),
[trạng thái mới nhất](evidence/v32-continuation-20261210/state.json).

## V32 toàn panel đã chốt; V33 nonlinear vacancy không đạt — 10/12/2026

V32 đủ5×4608bước, raw/source/metadata/exogenous/reward kiểm tra độc lập:
v22 mean0.0153355391413→0.0146148331510, giảm4.6995804%, thắng5/5, LOO tốt;
vẫn trượt cổng5%đã khóa. Comfort tốt hơnv22 nhưng xấu hơnAligned ở cả5ca.
Không fulltrain/stress/development/export. [Nghiên cứuV32](2026-12-10-v32-research.md).

V33 khóa trước mộtMLP20→24→12→1 cùng spatial residual centering và arrival
guard3call; dùng audit building1cũ, labelsoccupancy chỉ offline.4test qua.
Train114777/calibration54405; optimizer chạm300vòng chưa hội tụ, cảguarded và
unguarded không có threshold hợp lệ precision99.5% nên abstain toàn bộ,
trượtcoverage. Không hạthreshold/đổiarchitecture/thêmiteration sau kết quả;
không kết luận mọi modelvacancy đều bất khả thi. Checkpoint/metrics được kiểm
tra lại; chưa có control gain. [Nghiên cứuV33](2026-12-10-v33-research.md).

Nhật ký Quang đã lưu/xuất đọc lại Mốc53–54, bảo toàn chính xác toàn bộ nội
dung trước đó. Receipt: `evidence/diary-v33-20261210/update_receipt.json`.
Trạng thái tiếp nối: [V33](evidence/v33-continuation-20261210/state.json).

## V34 kiểm tra chi phí còn lại — đêm10–11/12/2026

Đối chiếu proxy với reward thật trên hai audit8640bước: hệ số danh định gần
cùng thang, chưa thấy lỗi cost bậc lớn. Tinh COP/lưới đã thất bại nên không
lặp lại. Phân chia theo comfort/count/soon chỉ là chẩn đoán quan sát; không
nhầm count0 ở sensor trễ với zerooccupancy trong reward cùng bước.

Pure outside-air purge khác nhánh làm lạnh sâu: rule nhân quả đã khóa, gate
>=72AHU-step và ngân sách lạc quan>=2%scoremộtpair. Phoenix562AHU-step,
ngân sách0.000215970751=1.4988983%; Fairbanks0, trượtgate.1testqua,562command
giả địnhfloat32 được kiểmtra zero compressor/reheat vàphysicalequations;
khôngcontrolrollout. Gross heatingfloor-ventilation budgetlạnh1.77848%,
chưa trừ replacementairflow/thermalrepayment, khôngphải savings/boundtoàncục;
không tạo candidatepulse. [Nghiên cứuV34](2026-12-11-v34-research.md).

Nhật ký Quang đã lưu và đọc lại Mốc55–57, bảo toàn exactprefix cũ.
Receipt:`evidence/diary-v34-20261211/update_receipt.json`;
trạng thái tiếp nối:[V34](evidence/v34-continuation-20261211/state.json).

## V35 controlled excitation hoàn tất nhưng model không đạt — 11/12/2026

4309rootstep+10nhánh×38step, baseline khớp hoàn toàn raw/action/reward. Fit ba
origin, test hai origin sau cuối tuần, khôngđọc true room/mass/occupancy đểfit.
Ba mode positive cố định có test RMSE3.75757K vsARX1.37197K (xấu173.88%),
P957.48474K, worstroomP9530.8001K, trượtgate.39/39room cófitdesignrank3,
condition15.8–18.7 nhưng input ở vàiroom test vượtfit hàngchụclần. Khôngrefit
hoặcđổigate. Verifier độc lập qua toànraw/sources/branchmutations/reward,
4309referenceactions+theta, sensorforcing, NNLSKKT1.19e−12 vàmetric/gate.

Device-method diagnostic360rows: legacythermalpower RMSerror11.735W/room,
max33.151W, córoundingrho*cp1206vs1207.2; không phải bằng chứng lỗiheatinput
bậclớn. Đây là điều kiệnresponse cófutureforcing, khôngphảiabsolute forecast
hoặcscore. [Nghiên cứuV35](2026-12-11-v35-research.md).

## V36 tái dựng hai nguồn nhiệt xác nhận một giới hạn model — 11/12/2026

Tái dựng geometry ban đầu gộpnetheat vào diffuser, RMSE0.299289K>0.05K,
giữ nguyên thất bại. Đọc source thấy coil trải đều CV, airstream đi qua diffuser;
sửa riêng diagnostic ởsource/directory mới, không simulator/reward. Hai nguồn
đúng cho pooledRMSE0.0000162979K, max0.0000528432K trên5origin V35, qua
ngưỡng0.05K giữ nguyên. Verifier raw/source/hash/metric và coilmap1W ở39VAVs
khớp chính xác. Giữ chỉ contribution cùngphòng cóRMSE0.327–0.654K; đây là
phân rã tuyến tính cóđiềukiện trênheatthật, khôngcanthiệpcommand mới.

Privategeometry impulse coil/airgainratio0.940–0.988, khôngđưa vào controller.
Chỉ ủng hộ thử modelnhânquả tách coil/air và kiểmtra ảnhhưởngphòngkhác;
khôngphải forecast/scoregain. Diskguard8GiB ban đầu chặnlaunch; dọn128MiB
bytecode táitạo được của2taskvenvs, giữdata/source/versions; dùng
PYTHONDONTWRITEBYTECODE=1 vềsau. [Nghiên cứuV36](2026-12-11-v36-research.md).

Nhật ký Quang đã lưu/xuất đọc lại Mốc58–61, exactprefix cũ được bảo toàn.
Receipt:`evidence/diary-v36-20261211/update_receipt.json`.
Trạng thái tiếp nối:[V36](evidence/v36-continuation-20261211/state.json).

## V37 observer nhân quả hai nguồn không đạt — 11/12/2026

Observer chỉ đọc metadata/sensor/history command thực, không lấy hệ sốgeometry
đặc quyền.4testqua; tắtflag khớp modelgốc8639prediction/theta. Coldfullmonth
causalreplay sauweek1: recoveryRMSE0.14244245→0.16589279K, xấu16.4630%,
trượtgate≥10%improvement; recoveryP950.251258→0.259983K.8940samples,
coverage100%. Khôngtest4pairkhác hoặccontrolrollout. Verifierraw/source/env/
arrayhash/metric/gate qua; khôngretune. DeltaCoil/deltaAir có|corr|≥.98 ở38/39
room hồi nhiệt; chỉ là chẩn đoán, khôngchứngminhnguyênnhânduynhất.
[Nghiên cứuV37](2026-12-11-v37-research.md).

Nhật ký Quang đã lưu và đọc lại Mốc62–63, bảo toàn exactprefix cũ;
receipt:`evidence/diary-v37-20261211/update_receipt.json`.
Trạng thái tiếp nối:[V37](evidence/v37-continuation-20261211/state.json).

## V38 giữ nguyên nhiệt độ cuối bước, giảm energy quá nhỏ — 11/12/2026

Truegeometry hai source map và freestate offline, tốiưu39flowgiữnguyên mỗi
baselineendT trên20V30states, sameAHU/run/SAT/recirc/water350.18mẫueligible,
17hộitụ;2testsyntheticqua. Fixed5%headroomgate trượt: predictedsampledtotal
giảm0.04357395%; verifier device-methods độc lập0.04357511%. Baselineenergy
reconstructmax3.06e−8; lệnhfloat32 giữnextT đến1.28e−6K theoverifier.
Khôngfreshsimulator/control/notebook, khôngcậntoàncụchoặcscoremonth/Public.
Giữfailurevàdừngcùngkhônggianlưuluongtứcthời. [Nghiên cứuV38](2026-12-11-v38-research.md).

Nhật ký Quang đã lưu/xuất đọc lại Mốc64–65, bảo toàn exactprefix cũ.
Receipt:`evidence/diary-v38-20261211/update_receipt.json`;
trạng thái tiếp nối:[V38](evidence/v38-continuation-20261211/state.json).

## V39 kiểm chứng môi trường nhánh nội sinh — 11/12/2026

5nhánh×36step+60one-step: nhiệt độRMSE0.000010826K,max0.000030407K;watererror0,qua gate cố định. Dùng thiết bị thật tự tính coil/air từ currentroom/water mới; futurecandidate sensor chỉ để chấm sau sinh trạng thái. Không dùng geometry/futurebaseline trong policy. Rewardrebuild8640auditrow exact;240candidate rewardrow totalRMSE0.0000005215,maxcomponenterror0.0000061095,qua gate riêng. Alignedreference8640actionexact với3inputvariants,129fieldsgiữ,223fieldsmask±1234. Đã kiểm tra độc lập hash/metric/sensor delay. Chưa kiểm chứng >=24hbranch, fullobservationAPI hoặc policy mới, chưa scoregain/Public. [Nghiên cứuV39](2026-12-11-v39-research.md).

Nhật ký Quang đã lưu và xuất đọc lại Mốc66–68, bảo toàn exactprefix cũ. Receipt:`evidence/diary-v39-20261211/update_receipt.json`; trạng thái tiếp nối:[V39](evidence/v39-continuation-20261211/state.json).

## V40 nhánh24h hoàn tất sau tạm dừng — 11/12/2026

Resume giữ nguyên hash564và852baseline; chỉ sinh852modifiedbranch còn thiếu, replay853rootstep do không còn checkpointRAM. Hai24hcases qua fixed/feedbackgates: fixedroommax1.57268e-5K, feedbackmax0.000219589K, maxmeanlossdifference1.7592e-9. Baseline/rootcommands/obs/reward và actualperroomoccupancy exact; terminalair/massdifference errors<7e-8K.2unit tests và independentverifierqua. Hạ tầng chỉ được kiểm chứng trên coldgeometry/regimes này; không scoregain. [V40](2026-12-11-v40-research.md).

## V41 targetoffset nghi ngờ nhưng không xảy ra — 11/12/2026

8640referenceactions exact;9828preparationroomcalls có target294.1K khớp observedcomforttarget.0difference, trượt coverage>=72calls/5rooms. Không tạo policy/rollout, không coi syntheticfixtureoffset là lỗitrain. [V41](2026-12-11-v41-research.md).

## V42 tích nhiệt cuối buổi không đạt — 11/12/2026

Rule1K/2htrướcknownclose, coldOAT ởtrailingwarmquartile;16dayprivateenvironment, final2daysdisablecharging, giữevolvedstate. Modeledloss0.04874234596→0.04890504566, xấu0.3337954%; comfortgiảm6.1591e-7.1872zonecallschỉ2days<3gate; massdebt−.0208518K<−.02.83hsauactivationcuốiđãtính. Giữthấtbại,khôngretune/officialrollout/export.2tests,inputscope8640disabledexact/±unusedfieldexact,4608ownobsactionreplay/metrics verified. [V42](2026-12-11-v42-research.md).

Nhật ký Quang đã lưu và xuất đọc lại Mốc69–73, bảo toàn exactprefix cũ. Receipt:`evidence/diary-v42-20261211/update_receipt.json`; trạng thái tiếp nối:[V42](evidence/v42-continuation-20261211/state.json).

## V43 observedcolddebt earlyrecovery không đạt — 11/12/2026

Giữ15Ksetback/V32no-pressurejoint, thêm3hramp khi observedroom thiếu>4K.3testsqua; disabled4608actions exactV32, enabled±unused223fields exact.16dayprivateENV, final24hmoduleoffwithstatepreserved: loss.04707627224 vsV32.04663904510, xấu.9374702%; vsV22gain4.6878569%<5.12006zonecalls includesweekends7/14. Comfort−.00057462648,energy+.00027893911,carbon+.00073291456; khôngđángchi phí. Independent4608ownobsactionreplay/hash/metrics/packagesgateverified. Giữfailure, khôngretune/officialrollout/export; khôngchọnsubwindowday7cólợi. [V43](2026-12-11-v43-research.md).

Nhật ký Quang đã lưu và xuất đọc lại Mốc74–75, bảo toàn exactprefix cũ. Receipt:`evidence/diary-v43-20261211/update_receipt.json`; trạng thái tiếp nối:[V43](evidence/v43-continuation-20261211/state.json).

## V44 — Kiểm tra hạng dữ liệu đầu vào trên ba đoạn huấn luyện V35

108 bước, hạng hiệu dụng của lệnh 27/78 và của nguồn nhiệt 46/78. Cả 39 van gió đều có cùng lệnh giữa hai nhánh. Dừng khớp mô hình đầy đủ trên dữ liệu này. Đã ghi và đọc lại Mốc 76 trong Nhật ký Quang. Xem `experiments/evidence/v44-spatial-input-rank-20261211/`.

## V45 — Kích thích độc lập hai loại van tại Fairbanks

Hai đoạn huấn luyện và một đoạn chấm mới trên simulator có cùng điều kiện ngoại sinh giữa các nhánh. Lệnh và nguồn nhiệt đạt hạng 78/78. Dự báo liên phòng giảm RMSE từ 0,091971 K xuống 0,091716 K (0,277% so với ngưỡng 10%). Loại mô hình ở bước dự báo. Phép giải độc lập tái lập hai chuỗi dự báo. Chi tiết và biên nhận Nhật ký Quang Mốc 77–78 ở `experiments/evidence/v45-orthogonal-spatial-20261211/`.


## Notebook24 — chọn hướng đầu giờ thích nghi, 11/12/2026

Đã tạo `notebooks/24_submit_adaptive_opening.ipynb` để người dùng nộp.
Bù tải theo giai đoạn riêng lẻ thắng3ca nhưng chỉ giảm0,06876% trên hai ca
trọn tháng, nên không coi đó là bước đủ mạnh tới mục tiêu. Hai hướng sàng
nhanh được dừng: MPC làm lạnh hai bước không chọn lệnh nào; classifier phòng
vắng không đủ precision/coverage. Không chạy phản hồi dài cho hai hướng đó.

Ứng viên cuối học thời điểm có người đầu buổi, giữ khoảng bảo vệ tối đa12call
khi chưa có3buổi có người; sau đó dùng max5mốc đầu tiên gần nhất+2call,
giới hạn3..12, chỉ ngừng bảo vệ khi count hiện tại bằng0. Kiểm tra15trajectory
cũ có64call hết khoảng bảo vệ, khôngcall nào thuộc buổi sau đó có người đến;
đây chỉ là evidence timing. Đã đo phản hồi chính thức đủ30ngày ca lạnh,
14ngày ca chuyển bố cục và7ngày ở hai ca nóng/nhiệt đới.

Bản cuối thắng4/4: Fairbanks1 0.04208479708→0.04201879659 (0,157%);
Phoenix5 7ngày0.01219705686→0.01219078251 (0,051%); Singapore1 7ngày
0.00433972079→0.00433229619 (0,171%); Atlanta8 14ngày
0.00505383381→0.00500189312 (1,028%). Không cộng các tỷ lệ hoặc gộp các
chu kỳ thành dự báo Public. Comfort có tăng nhẹ ở hai ca lạnh/ôn hòa, nhưng
tổng reward có trọng số tốt hơn; giữ đầy đủ component deltas.

Source notebook cuối khớp toàn bộ command của các run lạnh/nóng/nhiệt đới
được tái dùng; ca Atlanta chạy trực tiếp đúng bản ghép. Kiểm tra xuất chỉ gồm
source/hash, syntax, tự chứa controller, gateway/setup giữ nguyên và Output
trống. Không nộp Kaggle hộ. Public<0,0095 chưa được xác nhận, notebook23
còn pending theo cập nhật người dùng. Evidence/receipt/handoff ở
`experiments/evidence/submission24-adaptive-opening-final-20261211/`.


## Final notebook24 audit in isolated runtime — 11/12/2026

Đã tạo `.venv-final24`: Python3.12.14 / NumPy2.0.2 / Numba0.60.0, dùng
thư viện đã cài sẵn trên máy, tách riêng môi trường kiểm tra. Không đổi
notebook24 (SHA256 `6a252f104ec382e410214048a7e41f4e02e032f812ce6f8a0e09bf33a42e0efa`).

Hai ca mới đều đủ8640bước/30ngày, cùngseed42 và môi trường với baselineV22;
initial observation và toàn bộ chuỗi exogenous khớp hoàn toàn:

| Ca | Notebook24 local | V22 local | Giảm loss |
|---|---:|---:|---:|
| building8 / Phoenix4 |0.009400464|0.009548394|1.55%|
| building7 / Fairbanks7 |0.007116684|0.007907384|10.00%|

Ước lượng Kaggle tương đối khoảng **0.0096**, khoảng tham khảo **0.0093–0.0100**.
Hiệu chuẩn từ PublicV21=0.01269 và PublicV22=0.01028; cập nhật2ca fullmonth
vào panelnềnV78,8ca còn lại là proxy cũ. Phép tỷ lệ trực tiếp cho0.00956468;
hiệu chỉnh theo mức chuyển giao lịch sử cho0.00964039. Không phải điểm Kaggle
đã chấm hoặc khoảng tin cậy thống kê; chưa nên cam kết Public<0.0095.

Review độc lập không tìm thấy lỗi code/đóng gói chặn nộp. Đã kiểm tra giao diện
server đã tải về, reset, dtype/shape/range và hàng đợi cảm biến. Chưa chạy RPC
Kaggle thật. Rủi ro còn lại: buổi đến muộn/thưa khác lịch sử; một ca lạnh cũ
đánh đổi tăngcomfortpenalty khoảng6.3%để giảm tổngloss. Giữ nguyên bản đã test.

Evidence: `experiments/evidence/final24-local-audit-20261211/` gồm environment,
hai kết quả fullmonth, `prediction.json`, `review.json`, `summary.json`.

## 12/12/2026 — Cập nhật Nhật ký Quang đến notebook 25

Đã đọc lại thẻ Nhật ký Quang trên Google Docs, xác định nội dung cũ dừng ở Mốc 80 về thiết kế V47. Bổ sung Mốc 81–98, gồm kết quả V47 và các hướng V48–V95, ghép notebook 23, quá trình thử V96–V113 và chọn V108 cho notebook 24 final, hiệu chỉnh dự đoán theo điểm Public 23 = 0,00965 và Public 24 = 0,00958, nghiên cứu V114 và các lượt thử notebook 25. Phân biệt sáu ca có kết quả mô phỏng khớp với lệnh bản cuối và bốn ca tính lại điện trên lịch sử đã đo. Điểm notebook 25 khoảng 0,00949 là dự đoán, chưa có Public xác nhận. Đã lưu vào Drive và xuất đọc lại, bảo toàn chính xác nội dung cũ. [Biên nhận](evidence/diary-20261212-complete/update_receipt.json).

## Cập nhật từ nhánh Ridge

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

## Chốt Thế hệ 2 — Ridge V4.1 4-Way Regime Vô địch `#1` Toàn nhóm (`0.02120` LB / `0.01732` CV10) — 08/12/2026

- **Nguồn bằng chứng local:** `results/ridge-adaptive-v41-train/` và `results/ridge-adaptive-v41-eval/` (`feat/ridge-v4` đẩy lên `origin` tại `4fe2f76`, 69/69 unit test PASS).
- **Cải tiến cốt lõi:** Thay ngưỡng OAT cứng bằng ngưỡng trung vị bất biến affine $\theta_{\text{OAT}} = \text{median}(X_{\text{train}}[:, \text{OAT}]) = 2952.85$, thêm chế độ 4 chuyên gia `comfort_hc` (152 tham số thuần NumPy, ~20 KB) và đối chứng đặc trưng phi tuyến bị chặn Lipschitz `zone-v1-tanh` ($\tanh(e/2)$).
- **Kết quả 10 Holdout (`0/86.400` fallback):**
  - **`ridge-v41-4way` (`zone-v1`, `comfort_hc`, `α=5e4`, SHA `b9234516...`):** **`0.01732` CV10** (`-12.71%` vs Teacher `0.01984`; Comfort `0.01085`, Energy `0.03072`, Carbon `0.02331`) → **`0.02120` Public LB** — **#1 Thế hệ 2 toàn nhóm** (vượt MLP V5 `0.02122`, ColdGated LightGBM V3 `0.02127`, Teacher `0.02128`; giảm `-71.41%` vs `pid_water` `0.07414`).
  - `ridge-v41-comf-a1e5` (`comfort`, `α=1e5`): `0.01764` CV10.
  - `ridge-v41-4way-tanh` (`zone-v1-tanh`, `comfort_hc`, `α=5e4`): `0.01775` CV10 (Val MAE thấp nhất `0.04818`, 0 nổ OOD — an toàn gấp 28× so với `e²` trên `b8/fairbanks_8`).
  - `ridge-v41-hc-med` (`heating_cooling`, `α=1e5`, phân bổ cân bằng `4.25M / 4.26M`): `0.01799` CV10 (`b8/phoenix_4 = 0.02317`).

## Đột phá Thế hệ 3 (`feat/ridge-v5-thermal`) — Physics-Informed Residual-Load Ridge (`0.009571` CV10, thắng `10/10` Holdout) — 08/12/2026

- **Nền tảng Teacher Gen-3 đóng băng:** Kế thừa nguyên văn `FastThermalLoadPolicy` (`0.01269` Public LB / `0.009628` CV10 của Trịnh Thiện Quang, `teacher_config_sha256 = fa9cb1998547...913a6`).
- **Thu thập Rollout Gen-3 (`07_collect_thermal_rollouts.ipynb`, 4 CPU `Internet: Off`):**
  - Nguồn bằng chứng local: `results/ridge-v5-thermal-collect/{collection_summary.csv, collection_report.json}`.
  - Đủ **20/20 kịch bản train** (`buildings 1, 2, 4, 5` — 0% leakage `buildings 7, 8`), `8.640` bước/tập, `8.624/8.640` bước residual hợp lệ/tập; điểm trung bình tập train `0.00863`.
  - Sai số tự do 2 bước $r_{\text{free}}(t) = (1 + b\cdot g)\big(T_{\text{actual}}(t+2) - \hat{T}_{t+2}(t)\big)$ trên 20 tập train: `MAE = 0.0158 K`, `RMSE = 0.0510 K` (`RMSE/MAE = 3.23×` — đuôi nặng tập trung ở khí hậu lạnh `fairbanks`/`denver` và các bước chuyển chế độ).
- **Huấn luyện & Đánh giá 10 Holdout (`08_train_eval_ridge_v5.ipynb`, 80/20 temporal split, `purge_steps = 288`, `8.493.850` dòng fit residual, `0/86.400` fallback):**
  - Nguồn bằng chứng local: `results/ridge-v5-thermal-train/training_summary.json` và `results/ridge-v5-thermal-eval/{evaluation_summary.csv, evaluation_results.csv, evaluation_report.json}`.

| Hạng | Model | Kiểu | Schema / Regime | `α` / `scale` / `d` | Val $R^2$ (`r_free`) | **10-Holdout CV** | Δ vs Teacher | Thắng | Comfort / Energy / Carbon | SHA-256 |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **#1** | **`v5b_res_4way_s100_d075`** | **V5-B Residual** | `zone-v1` / **`comfort_hc`** | `5e4` / `1.00` / `0.75K` | **`0.5027`** | **`0.0095714`** | **`-0.59%`** | **10/10** | **`0.000616`** / **`0.023827`** / **`0.022181`** | `802f07b1...` (**`0.01261` LB**) |
| #2 | `v5b_res_4way_s075_d075` | V5-B Residual | `zone-v1` / `comfort_hc` | `1e5` / `0.75` / `0.75K` | `0.4991` | `0.0095860` | `-0.44%` | **10/10** | `0.000633` / `0.023836` / `0.022193` | `8ec2d270...` |
| #3 | `v5b_res_global_s075` | V5-B Residual | `zone-v1` / `none` | `1e5` / `0.75` / `0.75K` | `0.3270` | `0.0095954` | `-0.34%` | **10/10** | `0.000651` / `0.023832` / `0.022191` | `421cb1c3...` |
| #4 | `v5b_res_4way_v2lin_s050` | V5-B Residual | `zone-v2-linear` / `comfort_hc` | `1e5` / `0.50` / `0.50K` | **`0.5048`** | `0.0095995` | `-0.30%` | **10/10** | `0.000649` / `0.023845` / `0.022205` | `5dbbd932...` |
| #5 | `v5b_res_4way_s050_d050` | V5-B Residual | `zone-v1` / `comfort_hc` | `1e5` / `0.50` / `0.50K` | `0.4991` | `0.0096003` | `-0.29%` | **10/10** | `0.000650` / `0.023845` / `0.022206` | `1c70cd9a...` |
| #6 | `thermal_teacher` *(mốc)* | Frozen Gen-3 | Online RLS + `_allocate` | — | `0.0000` | `0.0096281` | `0.00%` | — | `0.000682` / `0.023862` / `0.022231` | `fa9cb199...` |
| #7 | `v5a_zone_4way` | V5-A Zone | `zone-v1` / `comfort_hc` | `5e4` | *(MAE 0.0184)* | `0.0156061` | `+62.09%` | `0/10` | `0.011583` / `0.023054` / `0.020226` | `c9b75a9a...` |

- **Phát hiện khoa học cốt lõi:**
  1. **V5-B thắng 10/10 Holdout với Triple-Win (chỉ 76 tham số, ~10 KB):** `v5b_res_4way_s100_d075` giảm đồng thời Comfort `-9.67%` (lên tới `-32.3%` ở `b8/singapore_7`, `-30.9%` ở `b8/phoenix_4`), Energy `-0.15%` và Carbon `-0.23%`.
  2. **Đối chứng V5-A vs V5-B:** Chưng cất trực tiếp lệnh Zone (`v5a_zone_4way`) sụp `+62.1%` dù Val MAE rất nhỏ (`0.0184`) vì phá vỡ liên kết tối ưu ngược giữa `(damper, reheat)` và `(setpoint, pressure, recirc)` trong `_allocate()`. Học phần dư nhiệt `r_free` (V5-B) giữ nguyên cấu trúc vật lý tối ưu và bù chính xác phần ngoại sinh mà RLS 3 tham số bị mù (`Val R² = 0.5027`).
  3. **Hiệu quả 4-Way Regime (`comfort_hc`) vs Global (`none`):** Tách 4 chế độ đẩy `Val R²` từ `0.3270` lên `0.5027` (`+53.7%` tương đối) và cải thiện Val MAE từ `-5.20%` (tệ hơn 0) thành `+13.84%` (tốt hơn 0).
  4. **Đường cong `scale` giảm đơn điệu:** `0.00` (`0.009628`) → `0.50` (`0.009600`) → `0.75` (`0.009586`) → `1.00` (`0.009571`); đã nộp Kaggle và đạt **`0.01261` Public LB** (`-0.63%` vs `0.01269`, `-82.99%` vs `pid_water`).

## Đột phá Thế hệ 3.5 (`feat/ridge`) — Ridge Thermal Vacancy (`0.0075403` CV10, Thuần ML thắng `10/10`) — 09/12/2026

- **Nền tảng Gen-3.5 đóng băng:** `VacancyAwareThermalPolicy` (`v22`, `0.01028` Public LB / `0.0076006` CV10 của Trịnh Thiện Quang).
- **Nhánh A — Zero-Shot Transfer (`09_eval_ridge_vacancy_zeroshot.ipynb`, `results/ridge-v6-vacancy-eval/`, `0/86.400` fallback):**
  - Thuần Zero-Shot (`grace=12, margin=0.10`): `s=1.25` đạt `0.0075795` (`-0.28%`, 9/10 — thua `b8/fairbanks_8` `0.022923`).
  - Ghép `grace=6, margin=0.05`: `v6_v22_res_s100_m005_g6` đạt `0.0075521` (`-0.64%`, 9/10), vượt rõ đối chứng không Ridge `v22_teacher_m005_g6` (`0.0075715`, `-0.38%`, 7/10).
- **Nhánh B — Huấn luyện trên 20 Vacancy Rollouts mới (`10_collect` + `10_train_eval`, `results/ridge-v6-onpolicy-{collect,train,eval}/`, `8.493.850` dòng fit, `0/86.400` fallback):**
  - 20/20 tập train `v22` có `r_free MAE = 0.01956K` (`+23.8%` vs `v21`), `RMSE = 0.05772K` (`+13.3%`).

| Hạng | Model | Feature | `s` / `d` | `grace` / `margin` | Val $R^2$ | **10-Holdout CV** | Δ vs `v22` | Thắng | Comfort / Energy / Carbon | SHA-256 |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **#1** | **`v6op_4way_v2lin_s100_d075_tuned`** | **`zone-v2-linear` (23)** | `1.0 / 0.75K` | `6 / 0.05` | **`0.4045`** | **`0.0075403`** | **`-0.793%`** | **8/10** | `0.000395` / **`0.018902`** / **`0.017615`** | `ac904116...` (**`0.01018` LB**) |
| **#2** | **`v6op_4way_v2lin_s125_d100`** | **`zone-v2-linear` (23)** | `1.25 / 1.0K` | `12 / 0.10` | **`0.4045`** | **`0.0075582`** | **`-0.557%`** | **10/10** | **`0.000333`** / `0.019032` / `0.017761` | `42fa1cfd...` (**`0.01023` LB**) |
| #3 | `v6op_4way_v1_s125_d100` | `zone-v1` (18) | `1.25 / 1.0K` | `12 / 0.10` | `0.3911` | `0.0075597` | `-0.538%` | **10/10** | `0.000334` / `0.019033` / `0.017764` | `efc5b140...` |
| #4 | `v6op_4way_v2lin_s100_d075` | `zone-v2-linear` (23) | `1.0 / 0.75K` | `12 / 0.10` | `0.4045` | `0.0075665` | `-0.448%` | **10/10** | `0.000333` / `0.019048` / `0.017784` | `ac904116...` |
| #5 | `v6op_4way_tanh_s100_d075` | `zone-v1-tanh` (20) | `1.0 / 0.75K` | `12 / 0.10` | `0.3949` | `0.0075670` | `-0.442%` | **10/10** | `0.000333` / `0.019049` / `0.017786` | `a4d99999...` |
| #6 | `v6op_4way_v1_s100_d075` | `zone-v1` (18) | `1.0 / 0.75K` | `12 / 0.10` | `0.3911` | `0.0075676` | `-0.433%` | **10/10** | `0.000334` / `0.019049` / `0.017787` | `7a98f3c9...` |
| #7 | `v22_vacancy_teacher` *(mốc)* | — | `0.0` | `12 / 0.10` | `0.0000` | `0.0076006` | `0.000%` | — | `0.000337` / `0.019112` / `0.017879` | `v22` (`0.01028` LB) |

- **Phát hiện chính:** Huấn luyện khớp phân phối trên 20 Vacancy Rollouts **gấp đôi** mức cải thiện thuần ML (`-0.557%` vs `-0.277%` Zero-Shot), lật ngược `b8/fairbanks_8` từ thua (`0.022923`) sang thắng (`0.022733` / `0.022624` tuned), toàn bộ **5/5 bản thuần ML thắng `10/10`**, và `zone-v2-linear` (23 đặc trưng) lần đầu vượt cả `zone-v1` lẫn `zone-v1-tanh` nhờ `zone_temp_delta_k` + `supply_minus_zone_k` kết hợp chặn Lipschitz `±d`.

## Đóng băng cuối nhánh Ridge (`feat/ridge`, 10–12/12/2026) — Gen-4.5: Ridge V7.1 Unified On-Policy (`0.00959` Public LB / `0.0070087` CV10, thắng `10/10`)

- **Bước 1 — Sàng lọc Gen-4A & Gen-4B trên `train5` (`buildings 1, 2, 4, 5`, 0% leak Holdout):**
  - `results/ridge-v7-econ-ablation-train5/` (45 eps): **Exact Reward-Aligned Cost** đạt `0.014462` (`-1.13%` vs V6 `0.014628`, `fairbanks_1 -1.82%`), **Dynamic Boiler** thắng sạch `3/5` (`0` thua). Loại bỏ dứt khoát các mảnh gây hại: cắt áp suất 2D mùa đông (`+1.29%`), xung sưởi mùa đông (`+4.15%`), cắt vacancy bất đối xứng + EOD coasting (`0/5` thắng).
  - `results/ridge-v7-mpc-eval-train5/` (20 eps): **6h TOU/Carbon Economic 1D-DP MPC** thắng cả 3 kịch bản nóng (`phoenix_5 -0.89%`, `singapore_1 -1.23%`, `atlanta_6 -2.26%`) nhưng tiền sưởi MPC gây hại mạnh trên `denver_2` (`+10.6% → +20.6%`) → chuyển sang **Cooling-Only 6h MPC** (`preheat=0`, ngưỡng đỉnh OAT 24h `≥ 24°C`).
- **Bước 2 — Hợp nhất sạch V7.1 (`train5` + Zero-Shot `holdout10`, `0/86.400` fallback):**
  - Nguồn bằng chứng local: `results/ridge-v71-unified-eval-train5/` (40 eps) và `results/ridge-v71-unified-eval-holdout10/` (40 eps).
  - Trên `train5`: `v6_baseline_ref` (`0.014628`) → `+ Econ/Pump + Dynamic Boiler` (`0.014460`, `-1.15%`) → `+ AlignedBand` (`0.014220`, `-2.79%`, `5/5`) → `+ Deep Heating Setback 30K + Adaptive Optimum-Start Ramp 8.5 K/h` (`0.013891`, `-5.04%`, `5/5`, `denver_2 -10.82%`).
  - Nâng ngưỡng ấm Cooling-Only MPC lên `297.15 K` (`24°C`) loại hoàn toàn `528` replan nhầm trên `denver_2`, giúp **Zero-Shot `holdout10`** đạt **`0.0070113`** (`-7.02%` vs V6, thắng **10/10** kịch bản).
- **Bước 3 — On-Policy V7.1 (`20` rollout mới `buildings 1, 2, 4, 5`) + Kiểm chứng `holdout10` & Chốt Public LB (`results/ridge-v71-onpolicy-train-holdout10/`):**
  - Huấn luyện **On-Policy 4-Way Residual-Load Ridge** (`8.493.850` dòng fit / `2.217.910` dòng val, `zone-v2-linear`, `α=50000`, `SHA b30faad3...`): **Val $R^2 = 0.3562$**, **Val MAE `-19.85%`** (`0.01790 K → 0.01435 K`).
  - Huấn luyện đối chứng **Multi-Horizon Ridge** (`h = 2, 6, 12, 24`, `SHA 1231db75...`): Val $R^2$ offline rất cao (`0.683 / 0.536 / 0.535 / 0.466`), nhưng trong vòng kín DP kém nhẹ (`0.0070157` vs `0.0070087`) do đếm trùng trôi nhiệt vòng kín (closed-loop drift double-counting) → tắt `USE_MULTI_HORIZON = False`.

| Hạng | Cấu hình (`Holdout10`, 0 fallback) | Model ML (`SHA`) | **10-Holdout CV** | Δ vs `v71_no_ridge` | Δ vs V6 (`0.007540`) | Thắng | Comfort / Energy / Carbon | **Public LB** |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **#1** | **`v71op_1step_s100_coolmpc`** *(FINAL)* | On-Policy 1-Step (`b30faad3`) | **`0.0070087`** | **`-0.48%` (10/10)** | **`-7.05%` (10/10)** | **10/10** | **`0.0000807`** / `0.018249` / `0.016553` | **`0.00959`** |
| #2 | `v71_full_coolmpc_bal_s115` *(Zero-Shot)* | V6 Ridge (`ac904116`) | `0.0070113` | `-0.44%` (10/10) | `-7.02%` (10/10) | **10/10** | `0.0000840` / **`0.018246`** / `0.016558` | *(không nộp)* |
| #3 | `v71op_1step_s125_coolmpc_mh` | On-Policy + MH (`s=1.25`) | `0.0070156` | `-0.38%` (9/10) | `-6.96%` (10/10) | 9/10 | `0.0000992` / `0.018247` / **`0.016533`** | *(ablation)* |
| #4 | `v71op_1step_s100_coolmpc_mh` | On-Policy + MH (`s=1.00`) | `0.0070157` | `-0.38%` (9/10) | `-6.96%` (10/10) | 9/10 | `0.0000881` / `0.018260` / `0.016554` | *(ablation)* |
| #5 | `v71_no_ridge_ref` *(không Ridge)* | Thuần vật lý V7.1 + Cool-MPC | `0.0070425` | `0.00%` | `-6.60%` (10/10) | — | `0.0000901` / `0.018301` / `0.016641` | *(đối chứng)* |
| Mốc | `v6_baseline_ref` *(V6 Gen-3.5)* | V6 On-Policy (`ac904116`) | `0.0075403` | — | `0.00%` | — | `0.0003948` / `0.018902` / `0.017615` | `0.01018` |

- **Chốt đóng băng nhánh Ridge (12/12/2026):** `Ridge V7.1 Unified Submit - V7.1 On-Policy, scale 100, Cool MPC` chính thức đạt **`0.00959` Public LB** (`-5.80%` vs V6 `0.01018`, **`-87.06%`** vs `pid_water` `0.07414`; `-88.13%` CV10; `102/102` unit test PASS). Chính thức dừng tối ưu nhánh Ridge tại đây để chốt Báo cáo PDF chuẩn NeurIPS (14/12) và Vấn đáp (17/12).





## Contextual Margin + Regime-Gated Pure-NumPy Boosting (V2) — 04/12/2026

- **Nhánh / commit:** `feat/adaptive-boosting` (`048710b`, `1587569`), người thực hiện `ngynkybyrd`.
- **Cấu hình thắng tốt nhất (`13b-validate-adaptive-boosting` Version #2):** `load_margin_plus_cold_boost` (`load_gated_margin` kết hợp `cold_gated` Pure-NumPy Tree Boosting dùng `zone_boosting_distilled.npz`, SHA-256 `8280d1111e580b1131864d29f6f76388b9dfa669b906fa079541a93cfd78f7d3`).
- **Kết quả Holdout 10 kịch bản & Public LB:** Holdout 10 = **`0.01932`** so với mốc anchor `AdaptivePlantPolicy` **`0.01984`** (giảm **`-2.62%`**); Kaggle Public LB = **`0.02157`** (`14-submission-adaptive-boosting` v1, `+1.36%` so với anchor `0.02128`, vượt Adaptive Ridge V2 `0.02208`). Bảng từng kịch bản (Score/Comfort/Energy/Carbon) đang chờ bổ sung từ Kaggle Output.
- **Nâng cấp V3 chuẩn 1-biến trên nền chung (08/12/2026):** Đã train NB 18 (`4.26M` fit rows từ `exp-quang-adaptive-rollouts`, LightGBM Val MAE `0.00317`, HistGBM `0.00384`), validate 10 holdout trên NB 19 (**`lgbm_cold_gated = 0.019776`** thắng `adaptive_teacher = 0.019837` trên cả Comfort/Energy/Carbon, PASS cả 2 gate với `worst_reg +0.26%`; trong khi `lgbm_direct = 0.021948` và `hgb_direct = 0.024600`), và nộp NB 20 (`#59511514`) đạt **Public LB = `0.02127`** (giảm `-1.39%` so với V2 `0.02157`, vượt mốc Anchor `0.02128` trên cả Holdout 10 lẫn Public LB). Chi tiết: [2026-12-08-adaptive-boosting-v3.md](2026-12-08-adaptive-boosting-v3.md).
- Chi tiết triển khai, kiểm thử, giới hạn và kế hoạch V3: [2026-12-05-adaptive-boosting.md](2026-12-05-adaptive-boosting.md).
