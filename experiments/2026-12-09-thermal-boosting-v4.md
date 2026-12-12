# Nhật ký Thermal Boosting V4 (Gen-3 Physics-Informed Residual-Load GBDT) — 09/12/2026

- **Người thực hiện:** `ngynkybyrd`
- **Nhánh Git:** `feat/adaptive-boosting` (`2c5a14f` triển khai, `9fcfdc3` ghim bản thắng cuộc NB 23)
- **Mục tiêu:** Nâng cấp nhánh Tree Boosting từ Gen-2 Direct Zone Control (`0.02127` LB) lên **Gen-3 Physics-Informed Residual-Load Boosting** trên nền `FastThermalLoadPolicy` (`0.009628` Holdout 10 / `0.01269` Public LB, `teacher_config_sha256 = fa9cb19985479d6fc61f8491b01499bd36725c81c6d972d89b7f52acd97913a6`):
  - **Dữ liệu train chung Gen-3:** Đọc trực tiếp **20/20 kịch bản train × 8.640 bước** (`buildings 1, 2, 4, 5`, 0 leakage) từ `fmongnguyn/collect-thermal-rollouts` (`collection_report_sha256 = 50b2b6a79b31...`).
  - **Kiến trúc Residual-Load:** Dự báo 1 đại lượng vật lý duy nhất `r_free_hat` (Kelvin) và tiêm vào `free_for_alloc = clip(free + residual_scale * clip(r_hat, -max_delta_k, max_delta_k), temp - 10, temp + 10)` **trước** bộ phân bổ liên tục `FastThermalLoadPolicy._allocate()` — triệt tiêu hoàn toàn hiện tượng rung van rời rạc (valve chatter) của Gen-2 `direct` trees và giữ parity bit-for-bit khi `residual_scale = 0.0`.
  - **Đặc trưng (`zone-v4-thermal`, 30 feature nhân quả sạch):** Kế thừa 27 feature vật lý °C của `zone-v3-phys` (`_physical_kelvin`, `delta_temp_1step_k`, `delta_temp_6step_k`, `delta_outdoor_6step_k`, ngữ cảnh AHU) + 3 feature động lực người dùng (`est_occupants_norm`, `delta_occupants_1step`, `delta_occupants_6step`).
  - **Biên dịch thuần NumPy (`CompiledResidualForestV4`, `allow_pickle=False`):** 1 đầu ra duy nhất, 0 import `sklearn`/`lightgbm`/`torch` lúc suy luận.

---

## 1. Kết quả Train — Notebook 21 (`ngynkibi/21-train-thermal-boosting-v4`, v1)

- **Link Kaggle:** https://www.kaggle.com/code/ngynkibi/21-train-thermal-boosting-v4 (`COMPLETE`, CPU, `Internet: Off`, ~9 phút)
- **Dữ liệu fit / temporal val (`80/20`, `purge=288`, `stride=2`, lọc `valid_mask`):** **`4.246.925`** dòng fit / **`1.108.955`** dòng val (Zero baseline Val MAE = `0.01438K`, Val RMSE = `0.04071K`).
- **Kiểm tra vật lý:** `OAT_C = [-42.0, 46.1] °C`, `SAT_C = [11.9, 31.9] °C`.

| Model (Pure-NumPy 1-output) | File & SHA-256 | Thời gian train | Sai số biên dịch (`max_abs_diff`) | Val MAE (K) | Giảm MAE vs Zero | Val RMSE (K) | Val $R^2$ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **LightGBM Huber V4** (`alpha=0.10`) | `thermal_boosting_lgbm_huber.npz` (`5714d67d...`) | `135.0s` | `2.78e-17` | `0.00396` | `+72.45%` | **`0.00988`** | **`0.9411`** |
| **HistGBM L2 V4** (`squared_error`) | `thermal_boosting_hgb_l2.npz` (`1bdf7860...`) | `226.0s` | `2.08e-17` | **`0.00396`** | **`+72.50%`** | `0.01004` | `0.9392` |
| **LightGBM L2 V4** (`regression`) | `thermal_boosting_lgbm_l2.npz` (`1066e29c...`) | `135.7s` | `6.94e-17` | `0.00400` | `+72.19%` | `0.01004` | `0.9392` |
| *Đối chiếu: Thermal Ridge V5-B (4-way)* | *Phong (`fmongnguyn`)* | — | — | *`0.01301`* | *`~+9.5%`* | — | *`0.505`* |

- **Top Feature Splits (`HistGBM L2 V4`):** `zone_temperature_c` (`1804`), `delta_temp_6step_k` (`1312`), `delta_temp_1step_k` (`1219`), `hod_sin` (`824`), `outdoor_temperature_c` (`683`), `hod_cos` (`563`), `temp_minus_supply_k` (`532`), `oat_minus_zone_k` (`520`), `delta_outdoor_6step_k` (`426`), `reheat_position_signal` (`406`), `occupancy_signal` (`392`).

---

## 2. Kết quả Validation vòng kín 10 kịch bản Holdout — Notebook 22 (`ngynkibi/22-validate-thermal-boosting-v4`, v1)

- **Link Kaggle:** https://www.kaggle.com/code/ngynkibi/22-validate-thermal-boosting-v4 (`COMPLETE`, 4 CPU workers, `8640` bước/kịch bản, `seed = 42`, **`0` fallback** trên toàn bộ 50 episodes, `8626/8640` bước kích hoạt cây).

### Tổng hợp 5 ứng viên trên 10 Holdout (`buildings 7, 8`)

| Hạng | Policy | Model & SHA-256 | Holdout 10 MAE | Δ vs Teacher | Thắng | Worst Rel Reg | Comfort | Energy | Carbon | Improvement Gate |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **`hgb_l2_s100_d075`** | `thermal_boosting_hgb_l2.npz` (`1bdf7860...`) | **`0.009570`** | **`-0.600%`** (`-5.77e-5`) | **10/10** | **`-0.084%`** | **`0.000604`** | `0.023841` | `0.022200` | **PASS** (`LOO < 0`) |
| 2 | `lgbm_l2_s100_d075` | `thermal_boosting_lgbm_l2.npz` (`1066e29c...`) | `0.009574` | `-0.561%` (`-5.40e-5`) | 8/10 | `+0.072%` | `0.000611` | `0.023840` | `0.022198` | PASS (`LOO < 0`) |
| 3 | `lgbm_huber_s100_d075` | `thermal_boosting_lgbm_huber.npz` (`5714d67d...`) | `0.009575` | `-0.549%` (`-5.29e-5`) | 7/10 | `+0.097%` | `0.000611` | `0.023842` | `0.022200` | PASS (`LOO < 0`) |
| 4 | `lgbm_l2_s075_d075` | `thermal_boosting_lgbm_l2.npz` (`s=0.75`) | `0.009583` | `-0.467%` (`-4.49e-5`) | 8/10 | `+0.043%` | `0.000622` | `0.023846` | `0.022205` | PASS (`LOO < 0`) |
| ref | `thermal_teacher` | `FastThermalLoadPolicy` (`fa9cb199...`) | `0.009628` | Mốc chuẩn | — | `0.000%` | `0.000682` | `0.023862` | `0.022231` | Ref |

### Chi tiết 10 kịch bản (`thermal_teacher` vs `hgb_l2_s100_d075` vs `lgbm_l2_s100_d075`)

| Scenario | `thermal_teacher` | `lgbm_l2_s100_d075` | **`hgb_l2_s100_d075`** | Delta (`hgb - teacher`) | % thay đổi |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `building_train_7/atlanta_8` | `0.008896` | `0.008896` | **`0.008879`** | `-0.000017` | `-0.19%` |
| `building_train_7/denver_5` | `0.004818` | `0.004777` | **`0.004780`** | `-0.000038` | `-0.79%` |
| `building_train_7/fairbanks_7` | `0.010632` | `0.010640` | **`0.010620`** | `-0.000012` | `-0.12%` |
| `building_train_7/phoenix_3` | `0.006605` | `0.006545` | **`0.006550`** | `-0.000055` | `-0.83%` |
| `building_train_7/singapore_6` | `0.007113` | `0.007007` | **`0.007018`** | `-0.000096` | `-1.35%` |
| `building_train_8/atlanta_1` | `0.006079` | `0.006072` | **`0.006054`** | `-0.000025` | `-0.41%` |
| `building_train_8/denver_6` | `0.003611` | `0.003561` | **`0.003562`** | `-0.000049` | `-1.37%` |
| `building_train_8/fairbanks_8` | `0.029346` | `0.029351` | **`0.029321`** | `-0.000025` | `-0.08%` |
| `building_train_8/phoenix_4` | `0.012393` | `0.012257` | **`0.012270`** | `-0.000122` | `-0.99%` |
| `building_train_8/singapore_7` | `0.006788` | `0.006634` | **`0.006650`** | `-0.000138` | `-2.03%` |
| **Trung bình 10 Holdout** | `0.009628` | `0.009574` | **`0.009570`** | **`-0.000058`** | **`-0.60%` (10/10 thắng)** |

### Phân tích khoa học rút ra
1. **Triệt tiêu hoàn toàn điểm yếu rung van của Gen-2 Direct Boosting:** Khi chuyển từ dự báo trực tiếp `(damper, reheat)` (Gen-2 `lgbm_direct` thua `+10.64%`, `hgb_direct` thua `+24.01%`) sang dự báo phần dư nhiệt `r_free` trước bộ tối ưu vật lý `_allocate()`, **100% ứng viên cây (4/4)** đều vượt `thermal_teacher` và PASS cả 2 gate.
2. **Sức mạnh phi tuyến vượt trội so với tuyến tính (Ridge):** GBDT trên 30 đặc trưng vật lý nhân quả đạt **Val $R^2 = 0.939\text{–}0.941$** (so với $R^2 = 0.505$ của 4-way Ridge), giảm Comfort Regret vòng kín tới **`-11.5%`** (`0.000682` → `0.000604`) đồng thời giảm cả Energy lẫn Carbon.
3. **Ổn định tuyệt đối của `hgb_l2_s100_d075`:** Thắng trọn **10/10 kịch bản** bao gồm cả 2 kịch bản lạnh sâu `fairbanks_7` và `fairbanks_8` (mức yếu nhất vẫn cải thiện `-0.084%`), đạt Holdout 10 **`0.009570`** (nhỉnh hơn mốc Phong Thermal Ridge V5-B `0.009571`).

---

## 3. Đóng gói & Submit Kaggle — Notebook 23 (`ngynkibi/23-submission-thermal-boosting-v4`, v1)

- **Link Kaggle:** https://www.kaggle.com/code/ngynkibi/23-submission-thermal-boosting-v4 (`COMPLETE`, CPU, `Internet: Off`, thuần NumPy, 0 import ML).
- **Cấu hình nộp:** `thermal_boosting_hgb_l2.npz` (`1bdf7860d74e9af54389bb2fc017b1aa97fa673182db3870cebb1ad068510a81`), `RESIDUAL_SCALE = 1.0`, `MAX_DELTA_K = 0.75`, `teacher_config_sha256 = fa9cb19985479d6fc61f8491b01499bd36725c81c6d972d89b7f52acd97913a6`.
- **Gateway check (`building_train_1/atlanta_2`, 8.641 bước):** `Total reward = -29.3384`, `mean reward = -0.0034` (`845s`), `submission.parquet` (`946 B`) hợp lệ.
- **Submission ID:** **`#59597486`** (`2026-12-09 10:52:00 UTC`, trạng thái `COMPLETE`) → **Kaggle Public LB = `0.01261`** (giảm `-0.00008` so với Gen-3 `thermal_teacher` `0.01269`, ngang mốc Thermal Ridge V5-B `0.01261`, giảm **`-40.7%`** so với Gen-2 Boosting V3 `0.02127`).

---

## 4. Bước nhảy Thermal Boosting V5 — Notebook 24 (`ngynkibi/24-ablate-thermal-boosting-v5`, v1)

- **Link Kaggle:** https://www.kaggle.com/code/ngynkibi/24-ablate-thermal-boosting-v5 (`COMPLETE`, 4 CPU workers, `0` fallback trên toàn bộ 60 episodes).
- **Vô địch:** **`v5c_occ_aware_soft`** (Ensemble 50/50 `HGB L2 + LGBM L2`, 11 setpoints mịn, `COP=3.5`, điều tốc bơm nước nóng `wp ∝ max_valve²`, Reward-Aligned `_cost()`, Occupancy-Aware Soft Eco `eco_cost_weight=0.05`, `comfort_margin_k=0.05K`):
  - **Holdout 10 MAE = `0.008106`** (**`-15.30%`** vs V4 `0.009570`, **`-15.81%`** vs `thermal_teacher` `0.009628`).
  - **Thắng 10/10 kịch bản**, `worst_rel_regression = -7.96%`, Energy giảm `-19.6%` (`0.02384` → `0.01916`), Carbon giảm `-21.8%` (`0.02220` → `0.01736`).
  - Các ứng viên khác: `v5d_occ_aware_idle = 0.008112` (10/10), `v5e_occ_idle_oat = 0.008413` (8/10), `v5b_reward_aligned = 0.009331` (10/10), `v5a_ens_fine_pump = 0.009345` (10/10).
