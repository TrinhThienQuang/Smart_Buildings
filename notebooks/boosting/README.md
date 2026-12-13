# Nhánh Tree / Adaptive / Thermal Boosting (`notebooks/boosting/`)

Toàn bộ các thế hệ Gradient Boosted Trees (LightGBM / HistGradientBoosting biên dịch thuần NumPy khi nộp, `Internet: Off`) của Nguyên — chốt **`0.01019` Public LB / `0.0075302` CV10** ở V6:

| Thế hệ | Notebook | Ghi chú |
| --- | --- | --- |
| **Gen-1: Tree Boosting** | `07_train_boosting.ipynb`, `08_submission_boosting.ipynb` | Học tầng Zone trên rollout `pid_water` |
| **Gen-2: Adaptive Boosting V2** | `13_train_adaptive_boosting.ipynb`, `14_submission_adaptive_boosting.ipynb` | Contextual margin + cold-gated boosting |
| **Gen-2.5: Adaptive Boosting V3** | `18_train_adaptive_boosting_v3.ipynb`, `19_validate_adaptive_boosting_v3.ipynb`, `20_submission_adaptive_boosting_v3.ipynb` | Trên 20 rollout Frozen Plant (`0.02127` LB) |
| **Gen-3: Thermal Boosting V4** | `21_train_thermal_boosting_v4.ipynb`, `22_validate_thermal_boosting_v4.ipynb`, `23_submission_thermal_boosting_v4.ipynb` | Residual-Load GBDT (`0.00957` CV10 / `0.01261` LB) |
| **Gen-3.2: Thermal Boosting V5 / V5.1** | `24_ablate_thermal_boosting_v5.ipynb`, `25_submission_thermal_boosting_v5.ipynb`, `26_ablate_thermal_boosting_v51.ipynb` | Occupancy-aware soft allocator (`0.00811` CV10 / `0.01159` LB) |
| **Gen-3.5: Thermal Boosting V6 (FINAL)** | `27_collect_thermal_vacancy_rollouts.ipynb`, `28_train_thermal_boosting_v6.ipynb`, `29_validate_thermal_boosting_v6.ipynb`, `30_submission_thermal_boosting_v6.ipynb` | 0.5 LGBM Huber + 0.5 HGB L2 trên Gen-3.5 Vacancy (`0.0075302` CV10 / **`0.01019` LB**) |
