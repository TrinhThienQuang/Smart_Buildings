# Nhật ký Adaptive Boosting V3 (20 kịch bản chung + Frozen Plant) — 08/12/2026

- **Người thực hiện:** `ngynkybyrd`
- **Nhánh Git:** `feat/adaptive-boosting`
- **Mục tiêu:** Thực hiện đối chứng 1-biến chuẩn khoa học trên **đúng 1 nền chung Thế hệ 2** với Quang (`MLP V5`, `0.02122` LB) và Phong (`Adaptive Ridge V2`, `0.02208` LB):
  - Dữ liệu train: bộ rollout chung **`soraking2k6/exp-quang-adaptive-rollouts`** (đủ **20/20 kịch bản train × 8.640 bước**, buildings `1, 2, 4, 5`, 0 leakage, `rollout_collection_sha256 = 3e041dbb93c2d5c9...`).
  - Tầng Plant: **100% Frozen `AdaptivePlantPolicy`** (`config_sha256 = a4b5ef33...`, `policy_sha256 = 1b243673...`, bỏ hoàn toàn `load_gated_margin` của V2).
  - Đặc trưng: **`zone-v3-phys`** (27 feature nhân quả, chuẩn hóa vật lý °C qua `_physical_kelvin`, bổ sung `delta_temp_1step_k`, `delta_temp_6step_k`, `delta_outdoor_6step_k`, `temp_minus_supply_k`, `oat_minus_zone_k`, và ngữ cảnh cùng AHU).
  - Huấn luyện: **unweighted** (`HistGBM` & `LightGBM`, `max_iter=300`, `lr=0.05`, `max_leaf_nodes=31`, `max_depth=6`, `min_samples_leaf=200`, `L2=10.0`), biên dịch mảng phẳng thuần NumPy (`allow_pickle=False`).

---

## 1. Kết quả Train — Notebook 18 (`ngynkibi/18-train-adaptive-boosting-v3`, v1)

- **Link Kaggle:** https://www.kaggle.com/code/ngynkibi/18-train-adaptive-boosting-v3 (`COMPLETE`, CPU, `Internet: Off`)
- **Dữ liệu fit / temporal val (`80/20`, `purge=288`, `stride=2`, toàn bộ zone):** **`4.255.920`** dòng fit / **`1.110.240`** dòng temporal val (Baseline train-mean Val MAE = `0.20922`).

| Model (Pure-NumPy compiled) | File & SHA-256 | Thời gian train | Sai số biên dịch (`max_abs_diff`) | Val MAE (tổng) | Val Damper MAE | Val Reheat MAE | Val MSE |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **HistGBM V3** | `zone_boosting_hgb.npz` (`dd2b0969...`) | `394.2s` | `7.77e-16` | `0.00384` | `0.00549` | `0.00220` | `0.000144` |
| **LightGBM V3** | `zone_boosting_lgbm.npz` (`ed84a743...`) | `242.2s` | `1.78e-15` | **`0.00317`** | **`0.00505`** | **`0.00129`** | **`0.000090`** |

- **Top Feature Splits (`LightGBM V3`):**
  - *Damper:* `zone_temperature_c` (`1835`), `delta_temp_1step_k` (`1093`), `damper_position_signal` (`797`), `above_cooling_k` (`652`), `below_heating_k` (`611`), `signed_band_error_k` (`577`), `temp_minus_supply_k` (`521`), `comfort_soon` (`518`), `comfort_now` (`500`), `delta_temp_6step_k` (`369`).
  - *Reheat:* `zone_temperature_c` (`2020`), `delta_temp_1step_k` (`1093`), `below_heating_k` (`900`), `reheat_position_signal` (`668`), `hod_sin` (`637`), `comfort_soon` (`578`), `comfort_now` (`560`), `temp_minus_supply_k` (`485`), `delta_temp_6step_k` (`373`).

---

## 2. Kết quả Validation vòng kín 10 kịch bản Holdout — Notebook 19 (`ngynkibi/19-validate-adaptive-boosting-v3`, v1)

- **Link Kaggle:** https://www.kaggle.com/code/ngynkibi/19-validate-adaptive-boosting-v3 (`COMPLETE`, 4 CPU workers, `8640` bước/kịch bản, `seed = 42`, **`0` fallback** trên toàn bộ 40 episodes).

### Tổng hợp 4 ứng viên trên 10 Holdout (`buildings 7, 8`)

| Policy (nền 100% Frozen `AdaptivePlantPolicy`) | Mode | Holdout 10 MAE | Delta vs Teacher | Comfort | Energy | Carbon | Active steps TB | Worst Rel Reg | Retention Gate | Improvement Gate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | ---: | :---: | :---: | :---: |
| **`lgbm_cold_gated`** (`ed84a743...`) | `cold_gated` | **`0.019776`** | **`-0.31%`** (`-6.1e-5`) | **`0.01388`** | **`0.03200`** | **`0.02525`** | `809.2` (`9.4%`) | **`+0.26%`** | **PASS** | **PASS** (`LOO < 0`) |
| `adaptive_teacher` (`a4b5ef33...`) | `teacher_only` | `0.019837` | Mốc chuẩn | `0.01393` | `0.03205` | `0.02536` | `0.0` | — | Ref | Ref |
| `lgbm_direct` (`ed84a743...`) | `direct` | `0.021948` | `+10.64%` | `0.01591` | `0.03483` | `0.02718` | `8640.0` | `+34.34%` | FAIL | FAIL |
| `hgb_direct` (`dd2b0969...`) | `direct` | `0.024600` | `+24.01%` | `0.01853` | `0.03791` | `0.02949` | `8640.0` | `+66.39%` | FAIL | FAIL |

### Chi tiết 10 kịch bản (`adaptive_teacher` vs `lgbm_direct` vs `lgbm_cold_gated`)

| Scenario | `adaptive_teacher` | `lgbm_direct` | **`lgbm_cold_gated`** | Delta (`cold_gated - teacher`) | `tree_active_steps` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `building_train_7/atlanta_8` | `0.013931` | `0.014586` | **`0.013856`** | **`-0.000075`** (`-0.54%`) | `299` |
| `building_train_7/denver_5` | `0.012256` | `0.014582` | `0.012256` | `0.000000` | `0` |
| `building_train_7/fairbanks_7` | `0.017587` | `0.018304` | `0.017589` | `+0.000002` (`+0.01%`) | `804` |
| `building_train_7/phoenix_3` | `0.016574` | `0.019466` | `0.016574` | `0.000000` | `0` |
| `building_train_7/singapore_6` | `0.016392` | `0.020167` | `0.016392` | `0.000000` | `0` |
| `building_train_8/atlanta_1` | `0.009365` | `0.009421` | `0.009389` | `+0.000024` (`+0.26%`) | `277` |
| `building_train_8/denver_6` | `0.006906` | `0.007521` | `0.006906` | `0.000000` | `0` |
| `building_train_8/fairbanks_8` | `0.056390` | `0.055082` | **`0.055827`** | **`-0.000562`** (`-1.00%`) | `6712` |
| `building_train_8/phoenix_4` | `0.033157` | `0.039106` | `0.033157` | `0.000000` | `0` |
| `building_train_8/singapore_7` | `0.015814` | `0.021244` | `0.015814` | `0.000000` | `0` |
| **Trung bình 10 Holdout** | `0.019837` | `0.021948` | **`0.019776`** | **`-0.000061` (`-0.31%`)** | **`809.2`** |

### Phân tích khoa học rút ra cho báo cáo
1. **Hạn chế nội tại của cây quyết định trong vòng kín liên tục (`direct`):** Dù `LightGBM V3` đạt Open-loop Val MAE rất thấp (`0.00317`, thấp hơn Ridge `0.0779` tới ~24 lần), hàm bậc thang rời rạc của cây gây dao động vi mô ở biên comfort trong khí hậu nóng/ôn hòa (`singapore`, `phoenix`, `denver`), làm `lgbm_direct` tăng loss `+10.64%` (`0.02195`) và `hgb_direct` tăng `+24.01%` (`0.02460`). Ngược lại, **trong chế độ sưởi lạnh sâu (`fairbanks_8`)**, cả `hgb_direct` (`0.05435`) và `lgbm_direct` (`0.05508`) đều **vượt Teacher (`0.05639`)** trên cả 3 thành phần Comfort, Energy và Carbon.
2. **Giá trị của cơ chế Regime-Gated Boosting (`lgbm_cold_gated` trên 100% Frozen Plant):** Chỉ kích hoạt cây LightGBM khi trời lạnh sâu đang sưởi (`9.4%` tổng số bước, `0` bước ở Phoenix/Singapore/Denver), giúp giữ trọn độ mượt liên tục của Plant ở vùng nóng/ôn hòa và khai thác ưu thế phi tuyến của cây ở vùng lạnh sâu — **cải thiện đồng thời cả Comfort, Energy và Carbon**, đạt cả `passes_retention_gate` lẫn `passes_improvement_gate`, với mức hồi quy xấu nhất chỉ **`+0.26%`**.

---

## 3. Đóng gói & Submit Kaggle — Notebook 20 (`ngynkibi/20-submission-adaptive-boosting-v3`, v1)

- **Link Kaggle:** https://www.kaggle.com/code/ngynkibi/20-submission-adaptive-boosting-v3 (`scriptVersionId=379570525`, CPU, `Internet: Off`, thuần NumPy).
- **Cấu hình nộp:** `zone_boosting_lgbm.npz` (`ed84a743803053fe72f0cbeec6b5eec6f41984edac976ae187a523015b82e3f9`), `BOOSTING_MODE = "cold_gated"`, `COLD_BOOST_ALPHA = 1.0`, Frozen Teacher `a4b5ef33...` / `1b243673...`.
- **Gateway check (`building_train_1/atlanta_2`, 8.641 bước):** `Total reward = -48.6748`, `mean reward = -0.0056` (`761s`), `submission.parquet` (`946 B`) hợp lệ.
- **Submission ID:** **`#59511514`** (`2026-12-07 21:57:34 UTC`, trạng thái `COMPLETE`) → **Kaggle Public LB = `0.02127`** (giảm **`-0.00030` / `-1.39%`** so với Boosting V2 `0.02157`, **vượt mốc Anchor `0.02128`** trên cả Holdout 10 lẫn Public LB).
