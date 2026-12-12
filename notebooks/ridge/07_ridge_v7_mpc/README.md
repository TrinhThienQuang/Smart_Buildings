# Gen-4B: Ridge V7-MPC (Multi-Horizon Residual Ridge + 6h TOU/Carbon Economic 1D-DP MPC)

Thư mục này chứa toàn bộ notebook Kaggle (`Internet: Off`, thuần NumPy + stdlib) cho phiên bản **Gen-4B (`Ridge V7-MPC`)**, nâng cấp Tầng 3 từ tối ưu thiển cận 1 bước (myopic) lên **Receding-Horizon Economic MPC 6 giờ** kết hợp dự báo tải đa bước (**M7 + M8**).

## 1. Hai trụ cột mới trên nền Gen-4A (`thermal_v7_mpc.py`)

| Mã | Tên kỹ thuật | Tầng | Cơ chế cốt lõi |
| :--- | :--- | :---: | :--- |
| **M7** | **Multi-Horizon Residual Ridge + 2-State RC + Diurnal OAT** | Tầng 3 (Predictive ML) | Dự báo OAT nhân quả 6h tới chỉ từ 24h quá khứ (`DiurnalOATForecaster`), theo dõi nhiệt dung chậm tòa nhà `T_mass` (hằng số thời gian ~3h), và mô hình 4-Way Ridge đa chân trời (`10m / 30m / 1h / 2h`, thuần NumPy `.npz`, `allow_pickle=False`). |
| **M8** | **TOU/Carbon Economic 1D-DP MPC** (`solve_ahu_economic_mpc_dp`) | Tầng 3 (Control / MPC) | Giải quy hoạch động 1 chiều (vectorized NumPy, 12 khối × 30p = 6h, replan mỗi 15p → `< 0.3 ms/bước`) tối thiểu hóa tổng **Comfort + Giá điện TOU (`16/18/20¢`) + Carbon theo giờ (`88–104.7 kg/MWh`) + Free-Cooling Economizer + Phạt gió lạnh mùa đông**. Tự động tích lạnh giờ rẻ trên mọi khí hậu rồi trượt qua khung cao điểm `12h–18h`. |

## 2. Thứ tự chạy trên Kaggle

1. **`12_eval_ridge_v7_mpc.ipynb` (chạy đối chứng ngay với Gen-4A):**
   - Gắn Competition + Output chứa `thermal_residual_ridge.npz` (`ac904116...` hoặc bản On-Policy V7-Econ).
   - Chạy `EVAL_PANEL = 'train5'` trước (0% leakage), sau đó xác nhận ứng viên thắng trên `EVAL_PANEL = 'holdout10'`.
2. **`12_train_multi_horizon_ridge.ipynb` (tùy chọn nâng cấp M7, ~2 phút CPU, `Internet: Off`):**
   - Gắn bộ 20 rollout train từ Notebook `10_collect` (hoặc `11_train_eval`) để xuất `multi_horizon_ridge.npz`, sau đó gắn vào `12_eval_ridge_v7_mpc.ipynb` và `12_submission_ridge_v7_mpc.ipynb`.
3. **`12_submission_ridge_v7_mpc.ipynb`:** Notebook nộp bài Kaggle độc lập (`Internet: Off`, CPU).

## 3. Tái sinh notebook từ mã nguồn
```powershell
python scripts/build_thermal_v7_mpc_notebooks.py
```
