# 03 — Adaptive Ridge V4 / V4.1 (`0.02120` LB — #1 Thế hệ 2)

## 1. Tổng quan & kiến trúc
- **Mục tiêu:** Chuyển từ teacher `pid_water` (`0.07414` LB) sang chưng cất **tầng Zone** từ teacher Thế hệ 2 `AdaptivePlantPolicy` (`0.02128` Public LB / `0.01984` Holdout10) trên bộ dữ liệu 20 kịch bản train (`exp-quang-adaptive-rollouts`, `8.51M` dòng fit, 0% leakage `buildings 7, 8`).
- **Đột phá phương pháp (Ridge V4 → V4.1):**
  - **Linear Action Smoothing:** Ridge tuyến tính làm mượt tín hiệu điều khiển cao tần ở tầng Zone nhưng giữ nguyên tính ổn định Lipschitz toàn cục trên khí hậu OOD.
  - **4-Way Regime-Conditioned Ridge (`comfort_hc`):** Tách không gian hoạt động thành 4 chuyên gia tuyến tính theo tích Đề-các `{Eco, Comfort} × {Heating, Cooling}` với ngưỡng OAT trung vị bất biến affine $\theta_{\text{OAT}} = \text{median}(X_{\text{train}}[:, \text{OAT}]) = 2952.85$, điều chuẩn L2 thực chất $\alpha = 5\times 10^4$ (`α/N ≈ 0.012`), tổng chỉ **152 tham số thuần NumPy (~20 KB)**.
  - **Chuỗi Ablation 3 điểm về OOD & Exposure Bias:**
    - `zone-v2` (25 feat có bậc 2 `e²`): nổ ngoại suy trên `b8/fairbanks_8` (`1.3516` → CV10 `0.17219`).
    - `zone-v2-linear` (23 feat, bỏ `e²`): giảm `76.8%` lỗi (`0.03999`), cô lập phần *Exposure Bias* của 5 đặc trưng động/AHU.
    - `zone-v1-tanh` (20 feat bị chặn Lipschitz $\tanh(e/2)$): `0` nổ OOD (`0.01775`), an toàn hơn `e²` gấp `28×`.
    - `zone-v1` + `comfort_hc` (`ridge-v41-4way`): tối ưu nhất toàn nhóm Gen-2 (**`0.01732` CV10 / `0.02120` Public LB**).

## 2. Danh sách notebook
- `06_eval_adaptive_ridge.ipynb`: Đánh giá song song 4 CPU (`NUM_WORKERS = 4`, `Internet: Off`) trên 10 kịch bản Holdout (`buildings 7, 8`), có resume theo `receipts/` và xuất bảng đối chứng + regime metrics. Sinh bởi `scripts/build_adaptive_ridge_notebooks.py`.
- `06_submission_adaptive_ridge.ipynb`: Notebook submission độc lập thuần NumPy (`Internet: Off`) kết hợp `AdaptivePlantPolicy` + `zone_ridge.npz` (hỗ trợ cả Global và 2-Way / 4-Way Regime Ridge).
- *(Huấn luyện batch các model V4 / V4.1 dùng `../01_ridge_zone/03_train_baseline.ipynb` gắn input `exp-quang-adaptive-rollouts`.)*

## 3. Kết quả chính (Holdout 10 kịch bản & Kaggle Public LB, `0` fallback)

| Model | Schema / Regime / `α` | Val MAE *(open)* | Holdout10 CV | Public LB | Ghi chú |
|---|---|---:|---:|---:|---|
| `adaptive_teacher` *(mốc Gen-2)* | Teacher đóng băng | — | `0.01984` | `0.02128` | Mốc Thế hệ 2 |
| `ridge-adaptive-v2` | `zone-v2` (25, có `e²`) / `none` / `1` | `0.06582` | `0.17219` | Không nộp | Nổ ngoại suy bậc 2 (`b8/fb8=1.352`) |
| `ridge-v4-v2lin` | `zone-v2-linear` (23) / `none` / `1` | `0.06997` | `0.03999` | Không nộp | Tách lỗi `e²` vs Exposure Bias |
| `ridge-adaptive-v1` (V1) | `zone-v1` (18) / `none` / `1` | `0.07793` | `0.01857` | `0.02395` | 38 tham số (`-53.7%` LB vs Gen-1) |
| `ridge-v4-a1e5` | `zone-v1` (18) / `none` / `1e5` | `0.07841` | `0.01848` | — | Thắng cả 3 kịch bản cực trị |
| `ridge-v41-hc-med` | `zone-v1` / `heating_cooling` (median) / `1e5` | `0.07282` | `0.01799` | — | Phân bổ sạch `4.25M / 4.26M` |
| `ridge-v4-regime-comf` (V2) | `zone-v1` / `comfort` / `1` | `0.06099` | `0.01775` | `0.02208` | `-7.81%` LB vs V1 (`-70.22%` vs PID) |
| `ridge-v41-4way-tanh` | `zone-v1-tanh` (20) / `comfort_hc` / `5e4` | **`0.04818`** | `0.01775` | — | 0 nổ OOD (an toàn gấp 28× `e²`) |
| `ridge-v41-comf-a1e5` | `zone-v1` / `comfort` / `1e5` | `0.06262` | `0.01764` | — | SHA `8cbee833...` |
| **`ridge-v41-4way` (V3)** | **`zone-v1` / `comfort_hc` / `5e4`** | `0.05692` | **`0.01732`** | **`0.02120`** | **#1 Gen-2 toàn nhóm** (vượt MLP `0.02122`, LGBM `0.02127`, Teacher `0.02128`) |
