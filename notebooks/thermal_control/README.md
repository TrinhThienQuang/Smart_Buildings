# Nhánh Điều khiển nhiệt / Plant / Adaptive (`notebooks/thermal_control/`)

Toàn bộ quá trình tối ưu trực tiếp tầng Plant, điều khiển nhiệt trực tuyến và mở cửa thích nghi của Quang — chốt **`0.00958` Public LB** (NB 24) và ứng viên NB 25:

| Giai đoạn | Notebook | Ghi chú / Public LB |
| --- | --- | --- |
| **Adaptive Plant** | `11_optimize_and_validate_plant.ipynb`, `12_submit_adaptive_policy.ipynb`, `13_audit_frozen_adaptive.ipynb` | Tối ưu direct-reward tầng Plant & kiểm toán đóng băng |
| **Efficiency & Full Reward** | `18_optimize_efficiency.ipynb`, `19_submit_efficiency.ipynb`, `20_search_full_reward.ipynb` | Giảm năng lượng & tìm tham số theo tổng reward |
| **Thermal Load & Vacancy** | `21_submit_thermal_load.ipynb`, `22_candidate_vacancy_thermal.ipynb` | Nhận dạng tải nhiệt trực tuyến & vắng người (`0.01028` LB) |
| **Startup & Phase Load** | `23_candidate_startup_load.ipynb`, `24_candidate_phase_load.ipynb` | Bù tải & bảo vệ đầu giờ (`0.00965` LB) |
| **Adaptive Opening (NB 24)** | `24_submit_adaptive_opening.ipynb` | Học thời điểm mở cửa & phân phối sưởi (**`0.00958` LB**) |
| **Thermal Control (NB 25)** | `25_submit_thermal_control.ipynb` | Điều chỉnh nước theo tải, nghỉ đúng bước đóng cửa, gió ngoài |
