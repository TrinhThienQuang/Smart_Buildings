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

| `EXP_RIDGE_V1` | `2026-11-28` | TBD | `ridge_zone` (`Ridge v1`, `alpha=1.0`, 18 features) | `56de23f` (source) / `f7c305b` (nb) | **`0.052133`** (`-11.75%` vs `0.059071` `pid_water`) | — | TBD | Train trên `rollouts-v1-full` (2 cặp `building_train_1`); thắng **4/10** kịch bản, `fallback_steps=0`; lưu tại `results/ridge-zone-v1-val10/` |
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

## Contextual Margin + Regime-Gated Pure-NumPy Boosting (V2) — 04/12/2026

- **Nhánh / commit:** `feat/adaptive-boosting` (`048710b`, `1587569`), người thực hiện `ngynkybyrd`.
- **Cấu hình thắng tốt nhất (`13b-validate-adaptive-boosting` Version #2):** `load_margin_plus_cold_boost` (`load_gated_margin` kết hợp `cold_gated` Pure-NumPy Tree Boosting dùng `zone_boosting_distilled.npz`, SHA-256 `8280d1111e580b1131864d29f6f76388b9dfa669b906fa079541a93cfd78f7d3`).
- **Kết quả Holdout 10 kịch bản & Public LB:** Holdout 10 = **`0.01932`** so với mốc anchor `AdaptivePlantPolicy` **`0.01984`** (giảm **`-2.62%`**); Kaggle Public LB = **`0.02157`** (`14-submission-adaptive-boosting` v1, `+1.36%` so với anchor `0.02128`, vượt Adaptive Ridge V2 `0.02208`). Bảng từng kịch bản (Score/Comfort/Energy/Carbon) đang chờ bổ sung từ Kaggle Output.
- **Nâng cấp V3 chuẩn 1-biến trên nền chung (08/12/2026):** Đã train NB 18 (`4.26M` fit rows từ `exp-quang-adaptive-rollouts`, LightGBM Val MAE `0.00317`, HistGBM `0.00384`), validate 10 holdout trên NB 19 (**`lgbm_cold_gated = 0.019776`** thắng `adaptive_teacher = 0.019837` trên cả Comfort/Energy/Carbon, PASS cả 2 gate với `worst_reg +0.26%`; trong khi `lgbm_direct = 0.021948` và `hgb_direct = 0.024600`), và nộp NB 20 (`#59511514`) đạt **Public LB = `0.02127`** (giảm `-1.39%` so với V2 `0.02157`, vượt mốc Anchor `0.02128` trên cả Holdout 10 lẫn Public LB). Chi tiết: [2026-12-08-adaptive-boosting-v3.md](2026-12-08-adaptive-boosting-v3.md).
- Chi tiết triển khai, kiểm thử, giới hạn và kế hoạch V3: [2026-12-05-adaptive-boosting.md](2026-12-05-adaptive-boosting.md).
