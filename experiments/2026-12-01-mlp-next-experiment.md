# MLP sau kết quả Public V3: Ridge làm nền, MLP hiệu chỉnh có giới hạn

## Bằng chứng và điều chỉnh hướng

Đối chiếu trang Submissions ngày 01/12/2026, tài khoản soraking2k6:

| Cấu hình | Kaggle Public |
| --- | ---: |
| MLP v1 | 0.07456 |
| MLP v2 + sensor band + worst zone + pump fix (submission V2) | 0.06927 |
| Cùng trọng số MLP v2 + Plant gốc (submission V3) | 0.07517 |
| Ridge của Nguyên + sensor band + worst zone, không pump fix (submission V5) | 0.05387 |

Nguồn: [Submissions](https://www.kaggle.com/competitions/neurips-2026-smart-buildings/submissions), [MLP V3](https://www.kaggle.com/code/soraking2k6/exp-quang-submit-mlp?scriptVersionId=376448180), [Ridge V5](https://www.kaggle.com/code/fmongnguyn/ridge-submit?scriptVersionId=375894441).

V3 không train lại: chỉ đổi Plant theo mean validation 10. Mức lợi MLP với Plant gốc trên validation chỉ khoảng 1.16%, chủ yếu từ Singapore 7; bỏ kịch bản đó thì mean delta còn lại bất lợi. Public V3 đã bác bỏ việc chọn Plant gốc cho lần nộp này. Chưa có bằng chứng rằng tăng epoch hoặc mạng lớn hơn sẽ khắc phục.

MLP cũ học hành động PID, không tối ưu trực tiếp reward. Imitation MAE nhỏ không tương đương control score thấp; sai lệch trạng thái khi chạy vòng kín và khác biệt building/weather vẫn là các giả thuyết cần đo, chưa chứng minh là nguyên nhân duy nhất. So sánh cũ với Ridge còn trộn thêm pump fix, nên không thể quy chênh lệch chỉ cho loại model.

Mục tiêu Public dưới 0.05 cần cải thiện hơn khoảng 7.18% từ Ridge 0.05387, hoặc hơn 27.82% từ MLP V2. Chưa có cấu hình mới nào được xác nhận đạt mục tiêu.

## Giả thuyết và thiết kế mới

Giữ nguyên Ridge tốt nhất làm anchor. Train MLP nhỏ dự đoán phần chênh lệch giữa hành động PID trong rollout và Ridge, với công thức:

`action_zone = clip(Ridge(x18) + alpha * 0.15 * MLP(x26), -1, 1)`

- Ridge khóa hash `ed7584e04ac015b4e4ed8192cecd0cffa38dc1010821c51253e3ca5693b0a458`, đúng model dùng ở Ridge submit V5; không thay bằng bản refit 99.9%.
- MLP: 26 feature causal, hidden64, một residual block, 12 epoch, AdamW lr0.001, weight decay0.001, output penalty0.1. Output layer khởi tạo bằng0.
- Target MLP: `clip((PID_action - Ridge_action) / 0.15, -1, 1)`. Đây vẫn là imitation có regularization, chưa phải RL hoặc tối ưu reward trực tiếp. Report ghi tỷ lệ target bị clip.
- Alpha0 giữ đúng Ridge; alpha0.25/0.50/1.00 là ba cấu hình đo trước. 0.15 normalized action tương đương7.5 điểm phần trăm vị trí van; alpha0.25 cho phép hiệu chỉnh tối đa1.875 điểm phần trăm.
- Giữ Plant sensor band + worst zone, không pump fix cho cả Ridge và ba MLP. Thêm Ridge + pump fix làm đối chứng riêng.
- Split80/20 theo thời gian trong từng episode, purge288 bước, stride2; scaler chỉ fit phần train. Mỗi timestep lấy tối đa16 zone không hoàn lại để giảm RAM. Không refit, không fit buildings7/8. Frozen Ridge đã dùng buildings train nên đây chỉ là temporal imitation validation, không gọi là unseen-building test.

Giả thuyết là hiệu chỉnh nhỏ có thể giữ lợi thế của Ridge và hạn chế sai lệch khi MLP chạy vòng kín. Cũng có thể không cải thiện: nếu học lại hành động PID làm mất lợi thế regularization của Ridge, cổng đánh giá sẽ loại ứng viên MLP.

## Chạy trên Kaggle — người dùng thực hiện

### 1. Notebook09: train

Import `notebooks/09_train_anchored_mlp.ipynb` vào notebook Kaggle riêng. Có thể dùng draft `exp-quang-ridge-mlp-controlled` đã tạo để giữ Input Ridge đúng version; draft chưa chạy. Không sửa notebook của Nguyên.

Gắn hai nguồn Input:

1. Output [exp-quang-collect-rollouts](https://www.kaggle.com/code/soraking2k6/exp-quang-collect-rollouts), đủ20 episode buildings1/2/4/5.
2. Output [Ridge v2 - 20 scenerios](https://www.kaggle.com/code/fmongnguyn/ridge-v2-20-scenerios) chứa hash Ridge nêu trên. Draft sao chép từ Ridge V5 đã giữ Input này. Nếu loader báo sai hash, chọn lại version cũ có model đó; không tắt kiểm tra hash. Không dùng output của notebook `Ridge submit`, vì nó chỉ có submission.parquet.

Không cần dataset source ở bước train. Output MLP v4 cũ không dùng, có thể bỏ khỏi Input của draft.

Accelerator GPU T4 nếu có quota, hoặc None nếu chạy CPU. Internet Off; PyTorch dùng từ môi trường Kaggle. Run All rồi Save Version → Save & Run All để lưu trọng số. Chỉ nhận output khi Succeeded và có đủ:

- `ridge-anchored-mlp-v1/zone_ridge.npz`
- `ridge-anchored-mlp-v1/zone_mlp_residual.npz`
- `ridge-anchored-mlp-v1/anchor_config.json`
- `ridge-anchored-mlp-v1/training_report.json`
- `ridge-anchored-mlp-v1/code_provenance.json`

Train notebook không xuất submission; không bấm Submit to Competition. `trained_not_closed_loop_validated` nghĩa là train xong, chưa chứng minh chất lượng điều khiển. Nếu chạy lại trong cùng session, đổi EXPERIMENT_ID để giữ kết quả trước.

### 2. Notebook10: đánh giá

Tạo notebook mới, import `notebooks/10_validate_anchored_mlp.ipynb`. Dùng session mới; không import chồng notebook10 vào session đang train. Gắn **Smart Buildings Competition** và **chính output notebook09 vừa Succeeded**. Không cần rollout. Accelerator None, Internet Off.

Giữ MODE="smoke" chạy thử:2 kịch bản ×5 controller ×288 bước. Sau smoke thành công, đổi MODE="full" và Save Version → Save & Run All. Chỉ khởi động một job full. Full có50 episode ×8640 bước, ước tính6–8 giờ CPU dựa trên lần trước; runtime thực tế có thể khác. Không cần GPU cho simulator.

Controller Ridge tham chiếu được kiểm tra action bằng nhau từng bước với standalone implementation cấu hình như V5. Mỗi episode phải đủ bước, đủ prediction/action calls và không fallback. Hash hai model, config, policy, runner, môi trường, simulator và scenario được lưu vào manifest; thay bất kỳ thông tin liên quan thì cache cũ bị từ chối.

### 3. Điều kiện xem xét nộp

Chỉ kết luận khi `ablation_report.json` có `complete_holdout_10`. So ba MLP với `ridge_reference`, xem `per_scenario.csv` và `paired_comparison.csv`, không so offline MAE với Public LB.

Cổng phát triển khai báo trước khi xem kết quả: mean giảm ít nhất5%, thắng ít nhất7/10, không kịch bản nào xấu hơn quá10%, và bỏ bất kỳ một kịch bản nào vẫn cải thiện mean. Đây là tiêu chí thực dụng để tránh cải thiện nhờ một trường hợp, không phải kiểm định thống kê hay cam kết điểm Public. Validation dưới0.05 cũng chưa chứng minh Public dưới0.05.

Không đạt thì giữ Ridge tham chiếu và đổi giả thuyết/dữ liệu; không tự submit MLP vì MAE nhỏ. Nếu đạt, chọn alpha trên bằng chứng đầy đủ rồi mới đóng gói submission cùng hash model và Plant. Notebook10 không tự submit, không tự chọn final submissions. Chưa cần thu rollout từ teacher nâng cấp khi teacher chưa chứng minh tốt hơn trên đối chứng tương ứng.

## Kiểm tra code

Notebook được sinh bằng `scripts/build_anchored_notebooks.py`. Test bao gồm parity alpha0 với implementation Ridge riêng, giới hạn correction/không đụng Plant, chống trộn artifact, không rò rỉ feature từ phần validation tương lai, cổng loại trường hợp thắng nhờ một kịch bản, và train PyTorch nhỏ rồi export NumPy. Simulator smoke dùng dữ liệu trọng số tổng hợp chỉ kiểm tra pipeline, không dùng làm số liệu chất lượng.

Chỉ cập nhật Google Docs bằng phương pháp, kết quả và diễn giải khi có số liệu; không ghi thao tác giao diện hay trạng thái chờ.
