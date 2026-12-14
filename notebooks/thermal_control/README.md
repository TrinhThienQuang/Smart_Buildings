# Nhánh Điều khiển nhiệt / Plant / Adaptive (`notebooks/thermal_control/`)

Toàn bộ quá trình tối ưu trực tiếp tầng Plant, nhận dạng nhiệt RLS, lịch vắng và mở cửa thích nghi của Quang — chốt **`0.00952` Public Score** ở bản 25 (phương án chính `#1` của nhóm):

| Giai đoạn | Notebook | Ghi chú / Public LB |
| --- | --- | --- |
| **Adaptive Plant** | `11_optimize_and_validate_plant.ipynb`, `12_submit_adaptive_policy.ipynb`, `13_audit_frozen_adaptive.ipynb` | Tối ưu direct-reward tầng Plant & kiểm toán đóng băng |
| **Efficiency & Full Reward** | `18_optimize_efficiency.ipynb`, `19_submit_efficiency.ipynb`, `20_search_full_reward.ipynb` | Giảm năng lượng & tìm tham số theo tổng reward |
| **Thermal Load & Vacancy** | `21_submit_thermal_load.ipynb`, `22_candidate_vacancy_thermal.ipynb` | Nhận dạng tải nhiệt trực tuyến & vắng người (`0.01028` LB) |
| **Startup & Phase Load** | `23_candidate_startup_load.ipynb`, `24_candidate_phase_load.ipynb` | Bù tải & bảo vệ đầu giờ (`0.00965` LB) |
| **Adaptive Opening (NB 24)** | `24_submit_adaptive_opening.ipynb` | Học thời điểm mở cửa & phân phối sưởi (**`0.00958` LB**) |
| **Thermal Control (NB 25)** | `25_submit_thermal_control.ipynb` | Điều chỉnh nước kinh tế, nghỉ đúng bước đóng cửa, gió ngoài (**`0.00952` LB — Bản chính #1**) |
