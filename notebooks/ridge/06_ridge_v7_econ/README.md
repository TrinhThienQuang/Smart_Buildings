# Gen-4A: Ridge V7-Econ (M1–M6 Exact-Reward Plant/Zone + Residual-Load Ridge)

Thư mục này chứa toàn bộ notebook Kaggle (`Internet: Off`, thuần NumPy + stdlib) cho phiên bản **Gen-4A (`Ridge V7-Econ`)**, nhắm trực tiếp vào **96.9% điểm lỗi Energy + Carbon** còn lại ở mốc Gen-3.5 (`0.01018` Public LB / `0.00754` CV10).

## 1. 6 nâng cấp độc lập (M1–M6) trong `thermal_v7_econ.py`

| Mã | Tên kỹ thuật | Tầng | Cơ chế cốt lõi |
| :--- | :--- | :---: | :--- |
| **M1** | `use_reward_aligned_cost` | Tầng 1 (Plant) | Thay `/6000`, `/10000`, `COP=3.0` bằng hàm phạt khớp tuyệt đối `SetpointEnergyCarbonRegretFunction` (`80 kW/AHU` điện, `205 kW/AHU` gas, `COP=3.5`, giá điện TOU `16/18/20¢`, carbon lưới theo giờ `88–104.7 kg/MWh`) + kiểm tra đồng thời `recirc=0.7` vs economizer. |
| **M2** | `use_2d_pressure_opt` | Tầng 1 (Plant) | Tối ưu 2 chiều `(setpoint, pressure_cap)` (`factors=(1.0, 0.65, 0.40, 0.22)`) ngăn 1 phòng biên kéo áp suất quạt $P^{3/2}$ và 30% gió lạnh ngoài trời trên cả AHU. |
| **M3** | `use_dynamic_boiler` | Tầng 1 (Plant) | Hạ setpoint bồn nước nóng `350 K → 310 K` lúc `eco`/vắng người/cuối tuần để cắt tổn thất tĩnh $Q_{\text{loss}}$, tự nạp lại 1 giờ trước pha hồi nhiệt sáng. |
| **M4** | `use_winter_pulse_coast` | Tầng 1 + 2 | Bật sưởi nạp xung `pulse_charge_k=0.60 K` khi trời siêu lạnh (`OAT < T_mean − 10 K`) để tăng số bước tắt hẳn AHU (`run=0`, 0% gió đóng băng). |
| **M5** | `use_asymmetric_vacancy` | Tầng 2 (Zone) | Máy trạng thái nhân quả theo ngày (`saw_occupants_today`): chiều tan tầm tắt ngay ở `grace=1` (5 phút), ngày lễ `grace=3`, buổi sáng giữ an toàn `grace=6`. |
| **M6** | `use_end_of_day_coasting` | Tầng 2 (Zone) | Thả lỏng `comfort_margin → 0.0 K` trong 60 phút cuối ngày làm việc (`comfort_now=1, comfort_soon=0`, trùng giá điện cao điểm `20¢`). |

## 2. Thứ tự chạy nhanh trên Kaggle (0% Holdout Leakage)

1. **`11_eval_ridge_v7_econ_ablation.ipynb` (ưu tiên chạy ngay — 0 phút train):**
   - Gắn Competition + Output của Notebook `10` (chứa `thermal_residual_ridge.npz` SHA `ac904116...`).
   - Bước 1: để `EVAL_PANEL = 'train5'` (~1h trên 4 CPU) → chọn tổ hợp M1–M6 thắng rõ nhất trên 5 kịch bản TRAIN.
   - Bước 2: đổi `EVAL_PANEL = 'holdout10'` (~2h trên 4 CPU) để kiểm chứng độc lập 10 Holdout (`buildings 7, 8`).
2. **`11_submission_ridge_v7_econ.ipynb` (nộp Zero-Shot ngay nếu thắng V6):**
   - Cập nhật `V7_ECON_OPTIONS` theo tổ hợp thắng nhất từ bước 1, để `Internet: Off`, chạy `Save & Run All` và Submit!
3. **`11_train_eval_ridge_v7_econ_onpolicy.ipynb` (tùy chọn nâng tiếp):**
   - Thu lại 20 rollout On-Policy đúng phân phối V7-Econ (`buildings 1, 2, 4, 5`) và train lại 4-Way Residual-Load Ridge (`zone-v2-linear`) rồi cập nhật SHA vào `11_submission_ridge_v7_econ.ipynb`.

## 3. Tái sinh notebook từ mã nguồn
```powershell
python scripts/build_thermal_v7_econ_notebooks.py
```
