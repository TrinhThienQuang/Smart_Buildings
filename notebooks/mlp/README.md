# Nhánh MLP & Adaptive Zone MLP (`notebooks/mlp/`)

Các notebook phát triển và đối chứng mô hình mạng nơ-ron (MLP) thuần NumPy khi triển khai:

| Notebook | Mục đích |
| --- | --- |
| `05_train_mlp.ipynb` | Huấn luyện Zone MLP trên rollout `pid_water` |
| `06_submission_mlp.ipynb` | Đóng gói submission MLP thuần NumPy |
| `07_validate_mlp_ablation.ipynb` | Đánh giá đối chứng MLP ablation trên Holdout |
| `08_submission_mlp_v2_original_plant.ipynb` | Submission MLP v2 trên tầng Plant gốc |
| `09_train_anchored_mlp.ipynb` | Huấn luyện Anchored MLP (hiệu chỉnh quanh Ridge) |
| `10_validate_anchored_mlp.ipynb` | Kiểm chứng Holdout Anchored MLP |
| `14_collect_adaptive_rollouts.ipynb` | Thu 20 rollout từ AdaptivePlantPolicy cho chưng cất |
| `15_train_adaptive_zone_mlp.ipynb` | Huấn luyện Adaptive Zone MLP (26 đặc trưng `zone-v2`) |
| `16_validate_adaptive_zone_mlp.ipynb` | Kiểm chứng Holdout Adaptive Plant + Zone MLP |
| `17_submit_adaptive_zone_mlp.ipynb` | Bản nộp cuối của hướng Adaptive Zone MLP |
