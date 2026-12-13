# Shared Starter & Rollout Notebooks (`notebooks/shared/`)

Các notebook nền tảng dùng chung ở giai đoạn khởi tạo dự án:

- `02_collect.ipynb`: Thu thập 20 episode rollout ban đầu từ teacher `pid_water` (`buildings 1, 2, 4, 5`; giữ nguyên `buildings 7, 8` làm Holdout).
- `03_train_baseline.ipynb`: Bản huấn luyện baseline gốc (phiên bản cập nhật tiếp cho nhánh Ridge nằm ở [`../ridge/01_ridge_zone/`](../ridge/01_ridge_zone/README.md)).
- `04_submission.ipynb`: Bản đóng gói submission thuần NumPy gốc.
