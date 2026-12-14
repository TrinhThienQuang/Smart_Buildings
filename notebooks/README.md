# Mục lục Notebook thực nghiệm và nộp bài (`notebooks/`)

Thư mục `notebooks/` chứa toàn bộ notebook thu dữ liệu, huấn luyện, đối chứng và đóng gói bản nộp độc lập (thuần NumPy, chạy CPU ở chế độ `Internet: Off` trên Kaggle), tách gọn theo năm nhánh công việc khớp với ánh xạ mã nguồn trong báo cáo kỹ thuật.

## Tổng quan năm thư mục

| Thư mục | Vai trò / Hướng phát triển | Mốc nộp tiêu biểu | Kaggle Public Score | Chi tiết |
| --- | --- | --- | ---: | --- |
| [`shared/`](shared/README.md) | Thu thập dữ liệu rollout chung (`02_collect.ipynb`) | — | — | [`shared/README.md`](shared/README.md) |
| [`thermal_control/`](thermal_control/README.md) | Nền Adaptive, nhận dạng nhiệt RLS, lịch vắng, cây hồi nhiệt & bản 25 (Quang) | [`25_submit_thermal_control.ipynb`](thermal_control/25_submit_thermal_control.ipynb) (**Bản chính #1**) | **`0.00952`** | [`thermal_control/README.md`](thermal_control/README.md) |
| [`ridge/`](ridge/README.md) | Nhánh Ridge 8 phiên bản từ học lệnh PID đến bù nhiệt On-Policy + MPC (Phong) | [`13_submission_ridge_v71_unified.ipynb`](ridge/08_ridge_v71_unified/13_submission_ridge_v71_unified.ipynb) (**Bản thứ hai #2**) | **`0.00959`** | [`ridge/README.md`](ridge/README.md) |
| [`boosting/`](boosting/README.md) | Nhánh Gradient Boosting: học lệnh, cổng khi lạnh & tổ hợp hai cây bù nhiệt (Nguyên) | [`30_submission_thermal_boosting_v6.ipynb`](boosting/30_submission_thermal_boosting_v6.ipynb) | `0.01019` | [`boosting/README.md`](boosting/README.md) |
| [`mlp/`](mlp/README.md) | Nhánh MLP học lệnh từ PID, Anchored MLP và Adaptive Zone MLP (Quang) | [`17_submit_adaptive_zone_mlp.ipynb`](mlp/17_submit_adaptive_zone_mlp.ipynb) | `0.02122` | [`mlp/README.md`](mlp/README.md) |

## Mốc phát triển theo bốn giai đoạn

1. **Giai đoạn 1 — Học lệnh từ PID nước nóng (`0.07414` $\rightarrow$ `0.05173`):**
   - Thu 20 rollout train dùng chung: [`shared/02_collect.ipynb`](shared/02_collect.ipynb)
   - Ba nhánh học lệnh tầng phòng và tối ưu tầng Plant/AHU: [`ridge/01_ridge_zone/`](ridge/01_ridge_zone/README.md), [`ridge/02_ridge_plant/`](ridge/02_ridge_plant/README.md), [`mlp/05..10`](mlp/README.md), [`boosting/07..08`](boosting/README.md).
2. **Giai đoạn 2 — Tối ưu bộ điều khiển Adaptive (`0.02128` $\rightarrow$ `0.02120`):**
   - Tối ưu 26 tham số theo reward: [`thermal_control/11..13`](thermal_control/README.md)
   - Đối chứng lại ba họ mô hình trên cùng nền Adaptive: [`ridge/03_adaptive_ridge/`](ridge/03_adaptive_ridge/README.md), [`mlp/14..17`](mlp/README.md), [`boosting/18..20`](boosting/README.md).
3. **Giai đoạn 3 — Nhận dạng nhiệt trực tuyến RLS & bù phần dư nền (`0.01269` $\rightarrow$ `0.01261`):**
   - Nền điều khiển nhiệt & bộ phân phối tải: [`thermal_control/18..21`](thermal_control/README.md)
   - Bù phần dư nhiệt độ nền: [`ridge/04_thermal_ridge/`](ridge/04_thermal_ridge/README.md), [`boosting/21..26`](boosting/README.md).
4. **Giai đoạn 4 — Lịch vắng, hồi nhiệt, MPC làm mát & tối ưu thiết bị (`0.01028` $\rightarrow$ `0.00952`):**
   - Lịch vắng, bảo vệ đầu buổi, cây hồi nhiệt và điều chỉnh nước nóng/đóng cửa/gió ngoài (bản 22–25): [`thermal_control/22..25`](thermal_control/README.md)
   - Bù nhiệt 1 bước On-Policy kết hợp chi phí kinh tế và MPC làm mát: [`ridge/05_ridge_thermal_vacancy/`](ridge/05_ridge_thermal_vacancy/README.md) $\rightarrow$ [`ridge/08_ridge_v71_unified/`](ridge/08_ridge_v71_unified/README.md)
   - Tổ hợp hai cây bù nhiệt trên nền vắng (`LGBM Huber + HGB L2`): [`boosting/27..30`](boosting/README.md).

## Hướng dẫn chạy hai bản nộp cuối trên Kaggle

Cả hai bản nộp đều tự chứa mã suy luận thuần NumPy, không gọi thư viện ngoài và không cần kết nối Internet:

1. **Bản chính #1 (`0.00952` Public Score):**
   - Import [`thermal_control/25_submit_thermal_control.ipynb`](thermal_control/25_submit_thermal_control.ipynb) trên Kaggle.
   - Gắn đầu vào duy nhất là dữ liệu cuộc thi **Smart Buildings Competition** (bộ điều khiển RLS và cây hồi nhiệt đã được đóng gói sẵn bên trong notebook).
   - Chọn **Accelerator: None (CPU)**, **Internet: Off**, sau đó chạy **Save & Run All** và nộp `submission.parquet`.
2. **Bản thứ hai #2 (`0.00959` Public Score):**
   - Huấn luyện trọng số On-Policy bằng [`ridge/08_ridge_v71_unified/13_train_onpolicy_ridge_v71.ipynb`](ridge/08_ridge_v71_unified/13_train_onpolicy_ridge_v71.ipynb) (xuất tệp `thermal_residual_ridge.npz` kèm kiểm tra SHA-256).
   - Import [`ridge/08_ridge_v71_unified/13_submission_ridge_v71_unified.ipynb`](ridge/08_ridge_v71_unified/13_submission_ridge_v71_unified.ipynb), gắn **Smart Buildings Competition** cùng output tệp trọng số từ bước trên, chọn **CPU**, **Internet: Off**, chạy **Save & Run All** và nộp.

## Tái sinh notebook từ mã nguồn lõi

Các notebook submission và đánh giá đều được sinh tự động từ mã nguồn đã kiểm thử trong `smart_buildings/learning/` qua các script `scripts/build_*.py`, ví dụ:

```powershell
# Tái sinh bộ notebook Ridge V7.1 Unified
python scripts/build_thermal_v71_unified_notebooks.py

# Tái sinh bộ notebook Thermal Boosting V6
python scripts/build_thermal_boosting_v6_notebooks.py

# Kiểm tra lại bản đóng gói notebook 25
python experiments/evidence/notebook25-20261212/package.py final --release
```
