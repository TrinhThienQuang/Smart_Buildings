# Tổng quan nhánh Ridge (`feat/ridge`) — Toàn bộ các phiên bản (Gen-1 → Gen-4.5)

Nhánh `feat/ridge` tổng hợp toàn bộ mã nguồn, notebook Kaggle (`Internet: Off`, thuần NumPy + stdlib) và tài liệu của nhánh **Hồi quy tuyến tính Ridge** qua các giai đoạn phát triển liên tục:

## 1. Cấu trúc thư mục theo phiên bản

| Thư mục | Phiên bản | Kiến trúc cốt lõi | Holdout10 CV | Public LB | Tài liệu chi tiết |
|---|---|---|---:|---:|---|
| [`01_ridge_zone/`](01_ridge_zone/) | **Gen-1A: Ridge Zone (V1 / V2 / V3)** | Ridge Zone `zone-v1` (18 feat) & ablation V3 `zone-v2` / Reward-Weighted trên nền `pid_water` | `0.04505` | `0.06535` | [01_ridge_zone/README.md](01_ridge_zone/README.md) |
| [`02_ridge_plant/`](02_ridge_plant/) | **Gen-1B: Ridge Zone + Plant (`Plant Final`)** | Cố định Ridge V2 + Coordinate Search tầng Plant (`kp=0.35`, `fan^1.25`, `heating_only_pump`) | `0.04134` | `0.05173` | [02_ridge_plant/README.md](02_ridge_plant/README.md) |
| [`03_adaptive_ridge/`](03_adaptive_ridge/) | **Gen-2: Adaptive Ridge (V4 / V4.1)** | `AdaptivePlantPolicy` + 4-Way Regime Ridge (`comfort_hc`, median OAT, 152 tham số) — **#1 Gen-2** | `0.01732` | `0.02120` | [03_adaptive_ridge/README.md](03_adaptive_ridge/README.md) |
| [`04_thermal_ridge/`](04_thermal_ridge/) | **Gen-3: Thermal Ridge V5** | `FastThermalLoadPolicy` + Physics-Informed 4-Way Residual-Load Ridge (`r_free`, 76 tham số) — **10/10 thắng** | `0.00957` | **`0.01261`** | [04_thermal_ridge/README.md](04_thermal_ridge/README.md) |
| [`05_ridge_thermal_vacancy/`](05_ridge_thermal_vacancy/) | **Gen-3.5: Ridge Thermal Vacancy** | `VacancyAwareThermalPolicy` (`v22`) + Zero-Shot vs On-Policy 4-Way Residual-Load Ridge (`zone-v2-linear`) | `0.00754` | **`0.01018`** (V1) / `0.01023` (V2) | [05_ridge_thermal_vacancy/README.md](05_ridge_thermal_vacancy/README.md) |
| [`06_ridge_v7_econ/`](06_ridge_v7_econ/) | **Gen-4A: Ridge V7-Econ (M1–M6)** | Exact-Reward Cost (`80/205 kW/AHU`, `COP=3.5`, TOU/Carbon), 2D Pressure Cap, Dynamic Boiler, Winter Pulse-and-Coast, Asymmetric Vacancy (`grace=1`), EOD Coasting + Residual Ridge | `train5`: M1 `-1.13%`, M3 `3/5` thắng | *(đã lọc sang V7.1)* | [06_ridge_v7_econ/README.md](06_ridge_v7_econ/README.md) |
| [`07_ridge_v7_mpc/`](07_ridge_v7_mpc/) | **Gen-4B: Ridge V7-MPC (M7 + M8)** | Gen-4A + Multi-Horizon Residual Ridge (`10m/30m/1h/2h`) + 2-State RC Mass + Diurnal OAT + 6h TOU/Carbon Economic 1D-DP MPC | `train5` nóng: `-0.89% → -2.26%` | *(đã lọc sang V7.1)* | [07_ridge_v7_mpc/README.md](07_ridge_v7_mpc/README.md) |
| [`08_ridge_v71_unified/`](08_ridge_v71_unified/) | **Gen-4.5: Ridge V7.1 Unified (FINAL FREEZE)** | Nâng cấp từ V6: Hàm chi phí khớp reward + điện bơm (`scale=1.15`), bình nước nóng động, đồng bộ biên lịch (`AlignedBand`), hạ sàn sưởi đêm `30K` + hồi nhiệt thích ứng (`8.5 K/h`), Cooling-Only 6h MPC (`>= 24°C`) + On-Policy 4-Way Residual Ridge (`SHA b30faad3`) | **`0.00701`** (`10/10` thắng) | **`0.00959`** (`-87.06%` vs BTC) | [08_ridge_v71_unified/README.md](08_ridge_v71_unified/README.md) |

*(Mốc baseline gốc BTC `pid_water`: `0.05907` Holdout10 CV / `0.07414` Public LB. Tổng mức giảm nhánh Ridge từ `pid_water` → Ridge V7.1 Unified đạt **`-88.13%` trên Holdout10** và **`-87.06%` trên Public LB** — **đóng băng nhánh ngày 12/12/2026**.)*

## 2. Nguyên tắc kỹ thuật xuyên suốt
- **0% Holdout Leakage:** Mọi quá trình thu thập rollout, huấn luyện Ridge và tìm kiếm tham số chỉ dùng `buildings 1, 2, 4, 5`; `buildings 7, 8` (10 kịch bản) chỉ dùng đánh giá vòng kín độc lập.
- **Chia thời gian an toàn:** 80/20 temporal split với `purge_steps = 288` (24 giờ) để loại rò rỉ tương quan chuỗi thời gian.
- **Thuần NumPy & khóa toàn vẹn:** Mọi artifact `.npz` lưu với `allow_pickle=False` (~5–20 KB), kiểm tra SHA-256 trước khi suy luận, chạy hoàn toàn `Internet: Off` trên CPU với `0` bước fallback trên toàn bộ bộ kiểm chứng.

## 3. Lệnh tái tạo notebook & kiểm thử
```powershell
.\.venv\Scripts\python.exe scripts/build_training_notebook.py
.\.venv\Scripts\python.exe scripts/build_submission_policy.py
.\.venv\Scripts\python.exe scripts/build_plant_tuning_notebook.py
.\.venv\Scripts\python.exe scripts/build_adaptive_ridge_notebooks.py
.\.venv\Scripts\python.exe scripts/build_thermal_ridge_notebooks.py
.\.venv\Scripts\python.exe scripts/build_thermal_v6_notebooks.py
.\.venv\Scripts\python.exe scripts/build_thermal_v7_econ_notebooks.py
.\.venv\Scripts\python.exe scripts/build_thermal_v7_mpc_notebooks.py
.\.venv\Scripts\python.exe scripts/build_thermal_v71_unified_notebooks.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -q
```
