# Nhật ký thí nghiệm Tree Boosting & Contextual Adaptive Boosting — 30/11 đến 05/12/2026

- **Người thực hiện:** `ngynkybyrd`
- **Nhánh Git:** `feat/adaptive-boosting` (đã gộp `feat/tree-boosting` tại `f9e191e`)
- **Commit thuật toán mới nhất:** `1587569` (trên nền `048710b`, `b4afb44`, `2b2ab10`, `1a1cc5b`)
- **Mốc đối chiếu chính:** `AdaptivePlantPolicy` (`TEAM_ADAPTIVE_V1_CONFIG`, Holdout 10 = `0.01984`, Public LB = `0.02128`)

> **Lưu ý về phạm vi bằng chứng:** Các chỉ số dưới đây tổng hợp từ mã nguồn, commit và cấu hình đã khóa trong repo. Bảng chi tiết từng kịch bản (10 kịch bản holdout, Comfort/Energy/Carbon) từ Kaggle Output `13b-validate-adaptive-boosting` Version #2 và điểm Kaggle Public LB của Notebook 14 đang ở trạng thái `TBD` — sẽ bổ sung nguyên văn từ `holdout10_per_scenario.csv` / `holdout10_report.json` và trang Submissions sau khi tải về.

---

## 1. Tiến trình triển khai đã hoàn thành

### Giai đoạn 1 — Pure-NumPy Tree Boosting trên nền `pid_water` (`feat/tree-boosting`, 30/11/2026)

- **Commit:** `1a1cc5b`
- **Mã nguồn & notebook:**
  - `smart_buildings/learning/zone_boosting.py`
  - `scripts/build_boosting_notebooks.py`, `scripts/validate_boosting_policy.py`
  - `notebooks/07_train_boosting.ipynb`, `notebooks/08_submission_boosting.ipynb`
  - `tests/test_zone_boosting.py`
- **Nội dung chính:**
  - Train `HistGradientBoostingRegressor` (hoặc `LightGBM`) dự đoán 2 hành động tầng zone (`damper`, `reheat`) và biên dịch sang mảng phẳng thuần NumPy (`_eval_flat_forest`, leaf self-loop traversal, `allow_pickle=False`) để chạy submission Kaggle `Internet: Off` không cần `sklearn`/`lightgbm`.
  - Hỗ trợ 2 bộ đặc trưng: `zone-v1` (18 feature khớp Ridge) và `zone-v2-ahu` (21 feature, thêm ngữ cảnh cùng AHU: `ahu_max_below_heating`, `ahu_max_above_cooling`, `ahu_mean_error`).
- **Kết luận chuyển hướng:** Boosting V1 học bắt chước `pid_water` bị giới hạn bởi trần của teacher `pid_water` (ghi nhận mốc V1 ~`0.07506` trong ghi chú Notebook 13); khi nhóm có anchor mới `AdaptivePlantPolicy` (`0.01984` holdout / `0.02128` Public LB), toàn bộ nhánh Boosting được chuyển sang xây dựng trực tiếp trên nền `AdaptivePlantPolicy`.

### Giai đoạn 2 — Contextual Margin + Regime-Gated Pure-NumPy Boosting trên nền `AdaptivePlantPolicy` (`feat/adaptive-boosting`, 03–04/12/2026)

- **Các commit chính:**
  - `f9e191e`: gộp `feat/tree-boosting` vào `feat/adaptive-boosting`.
  - `2b2ab10`: xây dựng `smart_buildings/learning/adaptive_contextual.py`, `scripts/build_adaptive_boosting_notebooks.py`, `notebooks/13_train_adaptive_boosting.ipynb`, `notebooks/14_submission_adaptive_boosting.ipynb`, `tests/test_adaptive_boosting.py`.
    - Nhúng nguyên bản `AdaptivePlantPolicy` với `TEAM_ADAPTIVE_V1_CONFIG` (đảm bảo neutral parity bit-for-bit).
    - **V1 Contextual Margin (3 nút):** `occ_empty_margin_scale`, `cold_margin_delta_k`, `hot_margin_delta_k` nhắm vào phần loss Energy + Carbon còn lại.
    - **Pure-NumPy Boosting (`zone-v3-ctx`, 24 feature nhân quả):** thêm `zone_temp_delta_k`, `oat_minus_zone_k`, `est_occupants_norm`; train cây nông điều chuẩn mạnh (`max_depth=4`, `max_leaf_nodes=15`, `min_samples_leaf=500`, `l2_regularization=20.0`) có `compute_reward_sample_weights`, xuất 2 artifact `zone_boosting_distilled.npz` (`direct`) và `zone_boosting_residual.npz` (`residual`, chặn biên `±0.20`).
    - Thêm cổng kiểm định cặp `evaluate_development_gate` và hàm chặn leakage `assert_no_holdout_leakage` (cấm `building_train_7`, `building_train_8` trong tập train).
  - `b4afb44`: song song hóa validation 10 kịch bản holdout trên tối đa 4 CPU workers (`ProcessPoolExecutor` với `fork`) + lưu receipt nguyên tử theo từng `(policy, building, weather)`.
  - `048710b` (**V2 Regime-Gated**):
    - **`load_gated_margin`:** chỉ nới `comfort_margin_k` (`cold_margin_delta_k=-0.35`, `hot_margin_delta_k=-0.45`) khi AHU thực sự chịu tải cao (`_ahu_load_ema > 0.50`, cửa sổ EMA ~100 phút), giữ nguyên comfort ở tải nhẹ.
    - **`cold_gated` Boosting:** chỉ blend output của `zone_boosting_distilled.npz` vào hành động tầng zone trong chế độ sưởi trời rất lạnh (`mean_t - oat_k > 18K` và `u_smooth > 0.30`).
    - Preset kết hợp **`load_margin_plus_cold_boost`** (`cold_boost_alpha=1.00`, `occ_empty_margin_scale=1.0`).
  - `1587569`: cấu hình `notebooks/14_submission_adaptive_boosting.ipynb` chạy `PRESET_NAME = "load_margin_plus_cold_boost"`, khóa `EXPECTED_MODEL_SHA256 = "8280d1111e580b1131864d29f6f76388b9dfa669b906fa079541a93cfd78f7d3"`, bổ sung `_locate_competition_folder()` và truyền `competition_data_folder` vào `SmartBuildingsInferenceServer`.

---

## 2. Kết quả & trạng thái kiểm thử hiện có

| Phiên bản / Cấu hình | Tập đánh giá | Holdout 10 MAE | So với Anchor (`0.01984`) | Kaggle Public LB | Model SHA-256 / Ghi chú |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `AdaptivePlantPolicy` (`TEAM_ADAPTIVE_V1_CONFIG`) | 10 holdout (`buildings 7, 8`, 8640 bước) | `0.01984` | Mốc chuẩn | `0.02128` | Nền anchor của nhóm (`exp-quang-adaptive-plant-opt`) |
| `load_margin_plus_cold_boost` (V2, `13b-validate-adaptive-boosting` v2) | 10 holdout (`buildings 7, 8`, 8640 bước) | **`0.01932`** | **`-2.62%`** | **`0.02157`** | `zone_boosting_distilled.npz` (`8280d1111e580b11...`); `14-submission-adaptive-boosting` v1 (`+1.36%` vs `0.02128` LB) |

- **Kiểm thử đơn vị (`tests/test_adaptive_boosting.py`):** **7/7 PASS** (`test_neutral_matches_adaptive_plant_bit_for_bit`, `test_three_margin_knobs_work_as_expected`, `test_causal_encoder_online_matches_batch`, `test_compiled_tree_save_load_direct_and_residual`, `test_leakage_guard_weights_and_gate`, `test_notebooks_syntax_and_zero_ml_imports_in_submission`, `test_load_gated_margin_and_cold_gated_boosting`).

---

## 3. Hạn chế kỹ thuật đã nhận diện trong đợt rà soát 05/12/2026

1. **Dữ liệu train cây còn hẹp & lệch teacher:**
   - `MODE == "train_boosting"` mới dùng `DEFAULT_TRAIN_PANEL` (8/20 kịch bản train) và `TRAIN_STEPS_PER_SCENARIO = 2880` (sau khi cắt `80% - 288` chỉ còn `2016` bước ≈ 7 ngày đầu / 30 ngày mỗi kịch bản), chưa dùng 12 kịch bản train còn lại (gồm `fairbanks_2`, `fairbanks_5`) và 23 ngày thời tiết còn lại.
   - Cây `zone_boosting_distilled.npz` được distill từ teacher `ctx_occ_climate`, trong khi runtime V2 dùng `load_gated_margin` (`occ_empty_margin_scale=1.0`, `load_gate_threshold=0.50`).
2. **Thang đo vật lý của 2 feature cũ trong `ContextualZoneFeatureEncoder`:**
   - `outdoor_temperature_c` và `supply_temperature_c` đang gọi `_native()` lên cảm biến AHU vốn ở Kelvin thô (không qua `StandardScoreObservationNormalizer`), dẫn tới giá trị quy đổi lớn bất thường (~`2972°C` / `~1477°C`); chỉ `oat_minus_zone_k` dùng `_physical_kelvin()`. Cần chuẩn hóa thống nhất bằng `_physical_kelvin()` ở phiên bản feature kế tiếp để đảm bảo tính diễn giải cho báo cáo.
3. **Giám sát & đồng bộ phụ trợ:**
   - `prediction_steps` tăng ở mọi bước kể cả khi `blend == 0` ở chế độ `cold_gated`; cần tách thêm `tree_active_steps` để đo chính xác tỷ lệ kích hoạt theo từng khí hậu.
   - Cây ghi đè `reheat` sau khi `AdaptivePlantPolicy.get_action()` đã quyết định `need_water` (an toàn trong `cold_gated` vì `u_heat > 0.30` đã bật bơm, nhưng cần đồng bộ lại `need_water` nếu mở rộng sang `direct`/`residual`/regime khác).
   - Cell Markdown giới thiệu của Notebook 13 và 14 cần cập nhật khớp bộ preset V2.

---

## 4. Kế hoạch bước tiếp theo

1. **Chốt bằng chứng V2:** Nộp Notebook 14 (`load_margin_plus_cold_boost`) lấy điểm Public LB; tải `holdout10_per_scenario.csv`, `holdout10_report.json` và `boosting_training_report.json` từ Kaggle Output để bổ sung đầy đủ vào `results_log.md`.
2. **Mở rộng & đồng bộ dữ liệu train Boosting (V3):** Thu rollout trên đủ **20 kịch bản train (`buildings 1, 2, 4, 5`) × 8.640 bước** (có thể stride 2–3 để gọn RAM) với chính teacher `load_gated_margin`; chuẩn hóa `_physical_kelvin()`, thêm `tree_active_steps`, và thử nghiệm **Hot-Regime Gated Boosting** / **Best-of-K reward-weighted distillation**.
3. **Tối ưu có kiểm soát trên tập train & stress-test tổng quát hóa:** Tối ưu các ngưỡng contextual/gating chỉ trên `buildings 1, 2, 4, 5` (cấm chạm 7, 8) và kiểm tra độ bền trên các building mới sinh từ `run_floor_generator.py` trước khi chốt bản nộp cuối cùng và đồng bộ với các nhánh nhóm (`feat/mlp`, `feat/plant-optimization`, `feat/ridge-v3`).
