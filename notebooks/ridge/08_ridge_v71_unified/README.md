# 08 — Ridge V7.1 Unified (Nâng cấp hợp nhất từ V6 `0.01018` LB)

Phiên bản hợp nhất sạch trên nền `Ridge Thermal Vacancy` (V6), bổ sung **5 cải tiến có bằng chứng định lượng** (100% nhân quả, thuần NumPy, loại bỏ toàn bộ nhánh gây hại ở thử nghiệm trước):
1. **Hàm chi phí khớp reward simulator + điện bơm nước nóng** (`80/205 kW/AHU`, `COP=3.5`, PG&E TOU, Carbon theo giờ, `recirc=0.7`).
2. **Bình nước nóng động (`Dynamic Boiler`)** hạ `350 K → 310 K` khi không có người.
3. **Đồng bộ dải nhiệt độ ở biên lịch (`AlignedBand`)** sửa trễ 1-step cảm biến setpoint.
4. **Hạ sàn sưởi đêm `30 K` + khởi động sưởi buổi sáng thích ứng (`Adaptive Optimum-Start Ramp`)**.
5. **Điều khiển dự báo kinh tế 6 giờ chỉ cho làm mát (`Cooling-Only 6h TOU/Carbon MPC`)**, tắt hẳn nhánh tiền sưởi.

## Danh sách Notebook (`Internet: Off`, CPU, thuần NumPy)
1. `13_eval_ridge_v71_unified.ipynb` — Đánh giá xếp tầng 8 cấu hình trên `train5` (`-5.04%`, `5/5` thắng) và top 4 trên `holdout10` (`0.0070113` Zero-Shot, `-7.02%` vs V6, `10/10` thắng).
2. `13_train_onpolicy_ridge_v71.ipynb` — Thu 20 rollout On-Policy V7.1 (`buildings 1, 2, 4, 5`, 0% leak Holdout) + huấn luyện đồng thời `4-Way Residual-Load Ridge` (`SHA b30faad3`, Val $R^2=0.3562$, Val MAE `-19.85%`) & `Multi-Horizon Ridge` (`10p/30p/1h/2h`) + kiểm chứng `holdout10` (`#1` **`0.0070087`**, `-7.05%` vs V6, `-88.13%` vs `pid_water`, `10/10` thắng).
3. `13_submission_ridge_v71_unified.ipynb` — Notebook nộp Kaggle chính thức khóa đúng bản vô địch `#1` (`v71op_1step_s100_coolmpc`, `USE_MULTI_HORIZON = False`, `SHA b30faad3...`).
