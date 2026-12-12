# Experiment Results Log

> **Competition Metric:** Mean Absolute Error of per-scenario mean per-step reward against `0` (`score = mean_i(|total_reward_i / 8640|)`).
> **Lower is better.** Only compare runs evaluated at full `8640` steps.
>
> **Selected Primary Reference Baseline:** `pid_water` (`PIDWaterResetPolicy`, MAE `0.054141` on all 30 scenarios / `0.055549` on 10 unseen holdout scenarios).

| Run ID | Date | Member | Policy Key | Git Commit | Holdout MAE (10 scen) | Full 30-Scen MAE | Kaggle Public LB | Notes |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| `ref_01` | `2026-11-25` | BTC | `bang_bang` | `starter-kit` | `0.242469` | `0.225203` | — | Official reference (`baseline_returns.json`) |
| `ref_02` | `2026-11-25` | BTC | `pid` | `starter-kit` | `0.074086` | `0.067356` | — | Official reference (`baseline_returns.json`) |
| `ref_03` | `2026-11-25` | BTC | `fixed_setpoint` | `starter-kit` | `0.082521` | `0.065915` | — | Official reference (`baseline_returns.json`) |
| `ref_04` | `2026-11-25` | BTC | **`pid_water`** | `starter-kit` | **`0.055549`** | **`0.054141`** | TBD | **Selected primary baseline to beat** (`pid_plus.py`) |

| `EXP_RIDGE_V1` | `2026-11-28` | TBD | `ridge_zone` (`Ridge v1`, `alpha=1.0`, 18 features) | `56de23f` (source) / `f7c305b` (nb) | **`0.052133`** (`-11.75%` vs `0.059071` `pid_water`) | — | TBD | Train trên `rollouts-v1-full` (2 cặp `building_train_1`); thắng **4/10** kịch bản, `fallback_steps=0`; lưu tại `results/ridge-zone-v1-val10/` |

## Kết quả nhóm tự chạy — 27/11/2026

Các dòng `ref_*` phía trên là số tham chiếu trong repo, không phải kết quả nhóm tự tái lập. Điểm của một kịch bản không được điền vào cột trung bình 10/30 kịch bản hoặc Kaggle Public LB.

| Run ID | Mục đích | Building / weather | Bước | Total reward | Điểm riêng kịch bản | Trạng thái |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| `SMOKE_001` | Kiểm tra cài đặt | `building_train_1 / fairbanks_1` | 10 | `0.0` | Không dùng để so sánh | Hoàn thành |
| `SMOKE_002` | Kiểm tra chạy 1 ngày | `building_train_1 / fairbanks_1` | 288 | `-0.014595494140` | Không dùng để so sánh | Hoàn thành |
| `BASE_001` | Baseline đầy đủ 30 ngày | `building_train_1 / fairbanks_1` | 8640 | `-2607.412790940667` | **`0.301783887840`** | Hoàn thành |

- Policy của cả ba lần: `pid_water`; commit thuật toán: `5ecde8e90e0b532ee8902efdff89db0e14193174`.
- Người thực hiện: chưa ghi tên; không suy ra giờ công từ thời gian máy chạy.
- Chưa có kết quả train ML, validation đủ 10 kịch bản hay submission mới trong đợt này.
- Kết quả tham chiếu cùng cặp `building_train_1/fairbanks_1` trong `baseline_returns.json` là `-1828.9035575342423`, khác kết quả vừa chạy. Nguyên nhân chưa xác định; cần đối chiếu cấu hình, phiên bản và tính ngẫu nhiên trước khi dùng số tham chiếu để kết luận cải tiến.

Nhật ký, lệnh chạy, bằng chứng và kế hoạch: [2026-11-27-baseline.md](2026-11-27-baseline.md).

## Kaggle Ridge simulator validation — 28/11/2026

| Notebook (`fmongnguyn/ridge-baseline`) | Experiment ID | Số cặp validation | Horizon | Thời gian máy chạy | Trạng thái | Kết quả (`pid_water` vs `ridge_zone`) |
| :--- | :--- | ---: | ---: | :--- | :--- | :--- |
| Version 1 (`train only`) | `ridge-zone-v1` | 0 (imitation only) | — | — | Hoàn thành (`Successful`) | Imitation Val MAE `0.1995` (vs train-mean `0.6852`); reload identical |
| Version 2 | `ridge-zone-v1-val2` | 2 | 8640 bước/cặp | ~35 phút | Hoàn thành | Kiểm chứng pipeline simulator vòng kín ổn định |
| Version 3 (`Ridge v1 - 10 scenarios`) | `ridge-zone-v1-val10` | 10 | 8640 bước/cặp | 2 giờ 43 phút | **Hoàn thành** | **`0.059071` vs `0.052133` (`-11.75%`)**, thắng **4/10**, `fallback_steps = 0` |

### Chi tiết 10 kịch bản holdout (`ridge-zone-v1-val10`, `SIMULATION_SEED = 42`)

Nguồn bằng chứng đã lưu local: `results/ridge-zone-v1-val10/validation_results.csv`, `validation_report.json`, `training_report.json` (`model_sha256: d41f21c25a6dbb9b30895be3b7e1f6f879ce0f921d5efac56bafd2b77a75e913`, `source_commit: 56de23fcbaa20c066c1687a8954694f1ddead1b7`).

| Building | Weather | `pid_water` | `ridge_zone` | Delta (`Ridge - PID`) | % thay đổi | Fallback | Kết quả |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `building_train_7` | `atlanta_8` | `0.04722` | `0.05139` | `+0.00417` | `+8.83%` | `0` | Thua |
| `building_train_7` | `denver_5` | `0.03590` | `0.03985` | `+0.00395` | `+11.01%` | `0` | Thua |
| `building_train_7` | `fairbanks_7` | `0.05337` | `0.05821` | `+0.00485` | `+9.08%` | `0` | Thua |
| `building_train_7` | `phoenix_3` | `0.04316` | `0.04998` | `+0.00682` | `+15.81%` | `0` | Thua |
| `building_train_7` | `singapore_6` | `0.03480` | `0.03323` | `-0.00157` | `-4.51%` | `0` | Thắng |
| `building_train_8` | `atlanta_1` | `0.02991` | `0.03195` | `+0.00205` | `+6.85%` | `0` | Thua |
| `building_train_8` | `denver_6` | `0.02045` | `0.02597` | `+0.00552` | `+27.01%` | `0` | Thua |
| `building_train_8` | `fairbanks_8` | `0.11142` | `0.09613` | `-0.01529` | `-13.72%` | `0` | Thắng |
| `building_train_8` | `phoenix_4` | `0.15254` | `0.10162` | `-0.05092` | `-33.38%` | `0` | Thắng |
| `building_train_8` | `singapore_7` | `0.06196` | `0.03299` | `-0.02897` | `-46.76%` | `0` | Thắng |
| **Trung bình 10 kịch bản** | — | **`0.05907`** | **`0.05213`** | **`-0.00694`** | **`-11.75%`** | **`0`** | **4/10 thắng** |

- **Tổng hợp theo building:** `building_train_7` thua **`+8.50%`** (`0.04289` → `0.04653`, thắng 1/5); `building_train_8` thắng **`-23.28%`** (`0.07525` → `0.05773`, thắng 3/5).
- **Tổng hợp theo thời tiết:** Thua cả **4/4** ở thời tiết ôn hòa/chuyển mùa không có trong tập train (`denver` `+16.81%`, `atlanta` `+8.06%`); thắng **2/2** ở `singapore` (`-31.56%`) và thắng đậm trên `building_train_8` ở `phoenix_4` (`-33.38%`), `fairbanks_8` (`-13.72%`).
- **Imitation metrics (`training_report.json`, 516.672 fit rows / 134.784 val rows):** Fit MAE `0.1865` / MSE `0.0754`; Temporal Val MAE **`0.1995`** / MSE **`0.0800`** (damper MAE `0.2277`, reheat MAE `0.1712`) so với train-mean MAE `0.6852` / MSE `0.5576`.
- **Giới hạn & bước tiếp theo:** Đây là điểm holdout local, chưa phải điểm leaderboard Kaggle; thời gian 2h43p là thời gian máy chạy Kaggle, không tính là giờ công cá nhân. Bước tiếp theo theo Phương án 1: thu `rollouts-v2-full` (đủ 20 cặp train buildings `1/2/4/5` × 5 thời tiết) đồng thời đóng gói `04_submission` để submit mốc Ridge v1.

Chi tiết trạng thái và giới hạn bằng chứng: [2026-11-27-baseline.md](2026-11-27-baseline.md), mục “10–11. Theo dõi và kết quả notebook Kaggle — 28/11/2026”.

Google Docs theo dõi: [Nhật ký thực hiện, thử nghiệm và kế hoạch báo cáo](https://docs.google.com/document/d/1SCMpxPBIKTViorR_-ry1XxWO6ssqhk10e0wdSNTqZ9w/edit).

## Kaggle Ridge-anchored MLP validation — 02/12/2026

- **Training notebook (`exp-quang-ridge-mlp-controlled`)**: `status = trained_not_closed_loop_validated`, `train_rows = 1,059,840`, `valid_rows = 276,480`, `epochs = 12`, `hidden_dim = 64`, `num_blocks = 1`, `best_val_mae = 0.021017`, `residual_target_clipped_fraction = 0.140802`, `torch_numpy_max_abs_error = 4.17e-7`. Anchor Ridge hash khóa theo submission V5: `ed7584e04ac015b4e4ed8192cecd0cffa38dc1010821c51253e3ca5693b0a458`, `mlp_sha256 = 597a264f76e55f022301e02a23d5ccb1866acfdd5ad761fb211bdd472f6e914b`.
- **Validation notebook (`exp-quang-validate-anchored-mlp`)**: `status = complete_holdout_10`, `10` kịch bản × `5` controller × `8,640` bước, chạy CPU `26,665.7s`, `fallback_steps = 0`, `reference_parity_check = true`. Tất cả dùng Plant `USE_SENSOR_BAND = True`, `USE_WORST_ZONE = True`, `pump_fix = False` (trừ đối chứng `ridge_pumpfix`).

| Controller | Mean Score (10 scen) | Delta vs `ridge_reference` | Cải thiện tương đối | Thắng | Worst rel. regression | Worst LOO mean delta | Gate (`mean>=5%`, `wins>=7/10`, `worst<=10%`, `LOO>0`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`ridge_reference`** | **`0.047448`** | — | — | — | — | — | Reference (V5 config) |
| `ridge_pumpfix` | `0.047544` | `+0.000096` | `-0.20%` | 2/10 | `+1.75%` | `+0.000181` | `False` |
| `mlp_alpha025` | `0.047981` | `+0.000534` | `-1.12%` | 3/10 | `+5.88%` | `+0.000807` | `False` |
| `mlp_alpha050` | `0.048641` | `+0.001193` | `-2.51%` | 2/10 | `+10.69%` | `+0.001616` | `False` |
| `mlp_alpha100` | `0.050485` | `+0.003037` | `-6.40%` | 1/10 | `+14.88%` | `+0.003586` | `False` |

### Chi tiết 10 kịch bản (`paired_comparison.csv`)

| Building | Weather | `ridge_reference` | `mlp_alpha025` | `mlp_alpha050` | `mlp_alpha100` | `ridge_pumpfix` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `building_train_7` | `atlanta_8` | `0.025509` | `0.025510` | `0.025749` | `0.027241` | `0.025585` |
| `building_train_7` | `denver_5` | `0.034715` | `0.035227` | `0.034366` | `0.036416` | `0.035322` |
| `building_train_7` | `fairbanks_7` | `0.034924` | `0.034682` | `0.035495` | `0.038012` | `0.034976` |
| `building_train_7` | `phoenix_3` | `0.043445` | `0.044076` | `0.044134` | `0.045081` | `0.043166` |
| `building_train_7` | `singapore_6` | `0.037655` | `0.038784` | `0.039220` | `0.043259` | `0.038277` |
| `building_train_8` | `atlanta_1` | `0.018761` | `0.019187` | `0.019527` | `0.021391` | `0.018836` |
| `building_train_8` | `denver_6` | `0.024645` | `0.022717` | `0.022029` | `0.022743` | `0.024821` |
| `building_train_8` | `fairbanks_8` | `0.105806` | `0.108162` | `0.111297` | `0.119060` | `0.106007` |
| `building_train_8` | `phoenix_4` | `0.098731` | `0.098222` | `0.098927` | `0.100482` | `0.098825` |
| `building_train_8` | `singapore_7` | `0.050285` | `0.053244` | `0.055661` | `0.051165` | `0.049621` |

- **Kết luận & quyết định:** Ba cấu hình MLP residual đều **không đạt gate** và tệ dần đơn điệu theo `alpha` (`0.047448` → `0.047981` → `0.048641` → `0.050485`); `ridge_pumpfix` cũng kém hơn `ridge_reference` (`0.047544` vs `0.047448`, thắng 2/10). **Không submit MLP**; giữ `ridge_reference` (V5) làm baseline hiện tại và chuyển hướng khỏi imitation PID. Tài liệu thiết kế: [2026-12-01-mlp-next-experiment.md](2026-12-01-mlp-next-experiment.md).

## Kaggle Direct-Reward Optimization & `AdaptivePlantPolicy` — 02/12/2026

- **Notebook (`exp-quang-adaptive-plant-opt`, Version 1 / `scriptVersionId=376954461`)**: `status = complete_holdout_10`, `10` kịch bản × `4` controller × `8,640` bước, chạy CPU `36,812.0s` (`10h 13m 32s`).
- **Tối ưu trực tiếp trên 8 kịch bản train (`building_train_1/2/4/5`, `fast_steps=864`, `confirm_steps=2880`, `n_iterations=8`, `pop_size=4`, `workers=4`)**:
  - `adaptive_default` (confirm): `mean_score = 0.033152`, `max_score = 0.118125`, `objective = 0.050870`.
  - `adaptive_optimized` (confirm `candidate_rank=1`): `mean_score = 0.026099`, `max_score = 0.093434`, `objective = 0.040114`.

| Controller | Mean Score (10 scen) | Delta vs `ridge_reference` | Cải thiện tương đối | Thắng | Worst rel. regression | Worst LOO mean delta | Gate (`mean>=5%`, `wins>=7/10`, `worst<=10%`, `LOO>0`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `ridge_reference` | `0.047448` | — | — | — | — | — | Reference (V5 config) |
| `pid_water` | `0.059071` | `+0.011624` | `-24.50%` | 3/10 | `+85.12%` | `+0.013382` | `False` |
| `adaptive_default` | `0.027047` | `-0.020401` | **`+43.00%`** | **10/10** | **`-5.13%`** | `-0.015493` | **`True`** |
| **`adaptive_optimized`** | **`0.019837`** | **`-0.027610`** | **`+58.19%`** | **10/10** | **`-45.39%`** | `-0.023392` | **`True`** |

### Chi tiết 10 kịch bản (`adaptive-val-full/paired_comparison.csv`)

| Building | Weather | `ridge_reference` | `pid_water` | `adaptive_default` | `adaptive_optimized` | Delta (`opt - ridge`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `building_train_7` | `atlanta_8` | `0.025509` | `0.047222` | `0.023813` | `0.013931` | `-0.011578` |
| `building_train_7` | `denver_5` | `0.034715` | `0.035902` | `0.018060` | `0.012256` | `-0.022459` |
| `building_train_7` | `fairbanks_7` | `0.034924` | `0.053367` | `0.033134` | `0.017587` | `-0.017337` |
| `building_train_7` | `phoenix_3` | `0.043445` | `0.043157` | `0.023808` | `0.016574` | `-0.026871` |
| `building_train_7` | `singapore_6` | `0.037655` | `0.034801` | `0.023799` | `0.016392` | `-0.021262` |
| `building_train_8` | `atlanta_1` | `0.018761` | `0.029906` | `0.013999` | `0.009365` | `-0.009396` |
| `building_train_8` | `denver_6` | `0.024645` | `0.020446` | `0.011597` | `0.006906` | `-0.017739` |
| `building_train_8` | `fairbanks_8` | `0.105806` | `0.111418` | `0.067866` | `0.056390` | `-0.049417` |
| `building_train_8` | `phoenix_4` | `0.098731` | `0.152535` | `0.034156` | `0.033157` | `-0.065573` |
| `building_train_8` | `singapore_7` | `0.050285` | `0.061958` | `0.020235` | `0.015814` | `-0.034471` |

- **Kết luận & quyết định:** Cả `adaptive_default` và `adaptive_optimized` đều **đạt gate tuyệt đối (thắng 10/10 kịch bản holdout)**; `adaptive_optimized` giảm mean score tới **58.19%** so với V5 `ridge_reference` (`0.047448` → `0.019837`) và kịch bản yếu nhất vẫn tốt hơn `ridge_reference` **45.39%**. Bước tiếp theo: submit `notebooks/12_submit_adaptive_policy.ipynb` gắn Input `Smart Buildings Competition` + Output của `exp-quang-adaptive-plant-opt` (`adaptive-opt-full/best_config.json`), sau đó có thể tối ưu thêm `fairbanks_8` (nút cổ chai còn lại ở `0.056390`) nếu cần nâng tiếp trên leaderboard.

## Kaggle efficiency screen đủ30 ngày — 05/12/2026

Notebook `soraking2k6/exp-quang-optimize`, version1/run378309374, runtime2h09m28s.
Hoàn tất20 episode trên5 train pairs,8.640 bước/episode, seed42,4 workers.
Các số sau là **mean5 train**, không thuộc các cột validation10 hoặc Public LB.

| Controller | Mean5 train | Thay đổi score vs champion | Thắng | Train gate |
| --- | ---: | ---: | ---: | --- |
| champion | 0.030440097 | — | — | Đối chứng |
| pressure_reset | 0.029934130 | -1,66% | 4/5,1 hòa | Không đạt5% |
| lead1 | 0.044767912 | +47,07% | 0/5 | Không đạt |
| lead2_margin03 | 0.042045537 | +38,13% | 0/5 | Không đạt |

Đã đối chiếu20 receipt/SHA/source và tái tính report từ Output tải xuống.
Không candidate nào đạt train gate; validation10 không chạy và không xuất bundle
submission. Không nộp notebook19 từ Output này; giữ Public0,02122 hiện tại.
Kết quả chưa đạt mục tiêu0,01. Chi tiết và provenance:
[2026-12-05-efficiency-research.md](2026-12-05-efficiency-research.md#kaggle-notebook18-v1-hoàn-tất--run378309374).

## Kaggle full-reward search V1/run378359282 — 05/12/2026

Runtime theo ảnh1h48m55s. Report ghi8 trial sàng lọc trên2 train pairs,
22 episode mới đủ8640 bước và tái dùng baseline notebook18. Bảng cuối trên5
train pairs: champion0,030440097; pressure_reset0,029934130(-1,66%);
trial03=0,030220214(-0,72%,thắng3/5,LOO delta dương);
trial05=0,034087056(+11,98%,thắng2/5,worst regression43,57%).

Không ứng viên đạt gate,selected=null; validation10 không chạy và không xuất
bundle. Chưa nộp19,giữ Public0,02122. Đây là mean train5,không phải Public mới;
mục tiêu0,01 chưa đạt. Đã cập nhật Mốc18 vào Nhật ký Quang trên Google Docs.
Bằng chứng đọc từ JSON preview và tỷ lệ đã tính lại, chưa audit receipt từng
episode: [provenance](evidence/reward-search-378359282/provenance.json).

## Thermal load controller — đối chứng local đủ30 ngày, 05/12/2026

Sau hai vòng dò tham số chưa đạt, thay điều khiển zone bằng nhận dạng tải nhiệt
online và tính ngược action, ghép đúng sensor trễ và chặn lưu lượng tại giới hạn
công suất coil. Source/config cố định trước development; không dùng trạng thái
simulator, building/weather ID hoặc thời tiết tương lai khi inference.

| Panel local,8640 bước/episode,seed42 | Champion | Load v2 | Giảm mean | Thắng |
| --- | ---: | ---: | ---: | ---: |
| Train5,10 episode | 0.030440097 | 0.017762564 | 41.65% | 5/5 |
| Development10,20 episode | 0.019837183 | 0.009628108 | 51.46% | 10/10 |

Cả hai gate đạt. Development: cặp ít cải thiện nhất giảm35.09%, worst LOO mean
delta=-0.008338551; comfort/energy/carbon mean giảm95.10%/25.54%/12.34%.
Các episode dở do khởi động lại máy được lưu riêng và chạy lại cùng seed;
không tính trajectory ngắn vào mean. Development dùng cùng môi trường local,
không nhập score Kaggle làm baseline. Đây là panel đã dùng trước đây.

Đã đóng gói `notebooks/21_submit_thermal_load.ipynb`, chỉ Input Competition,
CPU/None,InternetOff; không cần train offline hoặc Output notebook20. Bản tính
nhanh khớp mọi action trên15 trajectory candidate đầy đủ;66 unittest qua.
**Mean local đã dưới0.01; chưa có Public mới, chưa xác nhận mục tiêu Public.**

[Report](evidence/thermal-controller/development_report.json),
[paired CSV](evidence/thermal-controller/development_paired.csv),
[biểu đồ](evidence/thermal-controller/development30.png),
[nghiên cứu và giới hạn](2026-12-05-efficiency-research.md).


## V26: tiếp tục phân tích lỗi — 10/12/2026

Public đã ghi nhận vẫn0,01028; chưa xác nhận mục tiêu<0,0095.
Hai thử nghiệm đã kiểm tra raw/source/reward và loại theo gate có trước:

| Thử nghiệm | Phạm vi local | V22 cùng độ dài | Candidate | Giảm score | Quyết định |
| --- | --- | ---: | ---: | ---: | --- |
| Dự báo chọn lịch chuẩn bị | Phoenix14ngày |0.013593442|0.013537601|0.4108%|Trượt5% và0/10 lần chọn lịch mới |
| Làm lạnh từng đợt0.5K | Phoenix7ngày |0.012349300|0.012857534|-4.1155%|Loại; lưu lượng tăng6.94%, thời gian chạy không giảm |

Năm ca train30ngày của sửa cảm biến trễ lúc đổi lịch đang được chạy lại
vào thư mục mới sau khởi động lại máy; các ca dở trước đây giữ nguyên và
không gán điểm cuối. Chỉ sau khi đủ5ca và đạt gate cố định mới chạy stress
4ca quán tính nhiệt0.5x/1.5x. Không đổi gate, chưa xuất hoặc nộp notebook.
Chi tiết và đường dẫn bằng chứng: [nghiên cứu V26](2026-12-10-v26-research.md).


## V28: đổi lịch đã kiểm chứng đủ development10 — 10/12/2026

Đủ10ca×8640bước: V22 mean0.007600565→Aligned0.007439643, giảm2.1172%, thắng10/10. Raw/source/exogenous/reward đã kiểm tra độc lập, component gate đạt; final combined10% gate chưa đạt. Khoảng98.1% phần giảm đến từ comfort, năng lượng/carbon gần như giữ nguyên.

Bộ kiểm tra dự báo online theo độ trễ cảm biến trượt vì các đợt hồi nhiệt sau cuối tuần có lỗi6–8K ở vài phòng. Thay oracle forcing vẫn còn lỗi; ràng buộc hệ số HVAC cũng trượt prescreen. Không dùng các mô hình này trong bản nộp. Đang kiểm tra bản sao simulator/RNG để đo tiềm năng tiết kiệm năng lượng bằng thí nghiệm nhánh local. Không thay simulator/reward chính thức.

Public vẫn0.01028, chưa xác nhận<0.0095; chưa xuất notebook mới. Chi tiết: [nghiên cứu V28](2026-12-10-v28-research.md).


## V29: các nhánh năng lượng đã chốt — 10/12/2026

Oracle hồi nhiệt sớm: đủ15nhánh24h/5gốc, baseline/root khớp, mean mức giảm local1.4824%; không là điểm tháng hoặc cận vật lý. CalibratedMargin7ngày giảm0.5848%<gate1%; HeldCooling Phoenix tăng3.0502%; TriggeredHeating7ngày có false positive vì0lần hồi sớm. Lượt16ngày phủ hồi cuối tuần chỉ giảm1.3376%<2%, comfort Fairbanks tăng0.000322508>0.0002: loại, không chạy train tháng. Public vẫn0.01028, chưa xuất notebook mới.

Nhật ký Quang đã bổ sung Mốc33–43, giữ nguyên toàn bộ nội dung cũ qua đối chiếu export. [Biên nhận](evidence/diary-20261210-followup/update_receipt.json); [nghiên cứu V29](2026-12-10-v29-research.md).

## V30: tiếp tục sau khi người thực hiện mở lại goal — 10/12/2026

PressureFrontier replay đủ5train×8640bước: mọi action reference khớp; proxy allocation giảm0.4287%<gate2%, không mở rollout reward. Hai profile sưởi muộn0.5giờ/ramp1giờ đã khóa source và gate trước4screen16ngày trên Fairbanks/Denver. Hiện đang chạy, chưa có score cuối. Không coi energy trong giờ chuẩn bị là toàn bộ tiết kiệm. [Nghiên cứu V30](2026-12-10-v30-research.md); [trạng thái hiện hành](evidence/v30-continuation-20261210/state.json).


## V30 đã chốt và V31 giả thuyết kết hợp — 10/12/2026

Bốn screen16ngày timing hoàn tất: late0.5h giảm mean2.5765%, ramp1h giảm3.0660%,
nhưng cả hai trượt comfort gate; giữ nguyên kết luận này, không gọi là đạt.
Classifier vacancy logistic không có threshold calibration hợp lệ nên trượt
coverage. Exact-state probe đủ20gốc/60nhánh, oracle local giảm2.1799%<5%; đã
kiểm tra độc lập raw/source/reward và phân tách sai số gain. Nhật ký Quang
đã lưu Mốc44–48. [Nghiên cứu V30](2026-12-10-v30-research.md).

V31 là giả thuyết nguồn mới: kết hợp sửa band trễ, margin nhân quả, timing1h,
pressure frontier và grace3bước. Mọi standalone gate cũ giữ kết luận trượt.
Protocol mới dùng official total reward (comfort vẫn có trọng số0.6), công khai
component deltas; min5%train screen và final10%development, cộng pair/LOO và
stress quán tính/sparse arrival trước export. Năm screen16ngày đang chạy,
chưa có score cuối; không cộng tỷ lệ từng component thành dự báo Public.


## V31 kết luận và V32 đối chứng pressure — 10/12/2026

V31 đủ5ca16ngày: v22 mean0.01533553914→0.01507335512, giảm1.70965%, thắng5/5,
trượt5%gate. Đã kiểm tra độc lập raw/source/metadata/exogenous/reward và tất cả
row/comfortdelta. Không fulltrain hoặc export cấu hình này.

V32 chỉ tắt pressure_frontier, giữ nguyên mọi option/mã khác: Fairbanks16ngày
0.04663904510, giảm5.5731%vs v22 và4.6684%vs bản có pressure. Comfort thấp hơn
v22 0.000263113, nhưng cao hơnAligned0.000405761. Cold prescreen5%đạt;
4ca còn lại đang chạy cùng cấu hình để xétwholepanel5%, chưa có kết luận toàn
panel. Lõi standalone đã action-exact trênPython3.13.15/NumPy2.1.3 (13824action
cópressure,4608khôngpressure,reset288mỗi profile); không làRPC/container hoặc
chứng nhậnscore. Nhật ký Quang đã lưuMốc50–52. [Nghiên cứuV32](2026-12-10-v32-research.md),
[trạng thái mới nhất](evidence/v32-continuation-20261210/state.json).

## V32 toàn panel đã chốt; V33 nonlinear vacancy không đạt — 10/12/2026

V32 đủ5×4608bước, raw/source/metadata/exogenous/reward kiểm tra độc lập:
v22 mean0.0153355391413→0.0146148331510, giảm4.6995804%, thắng5/5, LOO tốt;
vẫn trượt cổng5%đã khóa. Comfort tốt hơnv22 nhưng xấu hơnAligned ở cả5ca.
Không fulltrain/stress/development/export. [Nghiên cứuV32](2026-12-10-v32-research.md).

V33 khóa trước mộtMLP20→24→12→1 cùng spatial residual centering và arrival
guard3call; dùng audit building1cũ, labelsoccupancy chỉ offline.4test qua.
Train114777/calibration54405; optimizer chạm300vòng chưa hội tụ, cảguarded và
unguarded không có threshold hợp lệ precision99.5% nên abstain toàn bộ,
trượtcoverage. Không hạthreshold/đổiarchitecture/thêmiteration sau kết quả;
không kết luận mọi modelvacancy đều bất khả thi. Checkpoint/metrics được kiểm
tra lại; chưa có control gain. [Nghiên cứuV33](2026-12-10-v33-research.md).

Nhật ký Quang đã lưu/xuất đọc lại Mốc53–54, bảo toàn chính xác toàn bộ nội
dung trước đó. Receipt: `evidence/diary-v33-20261210/update_receipt.json`.
Trạng thái tiếp nối: [V33](evidence/v33-continuation-20261210/state.json).

## V34 kiểm tra chi phí còn lại — đêm10–11/12/2026

Đối chiếu proxy với reward thật trên hai audit8640bước: hệ số danh định gần
cùng thang, chưa thấy lỗi cost bậc lớn. Tinh COP/lưới đã thất bại nên không
lặp lại. Phân chia theo comfort/count/soon chỉ là chẩn đoán quan sát; không
nhầm count0 ở sensor trễ với zerooccupancy trong reward cùng bước.

Pure outside-air purge khác nhánh làm lạnh sâu: rule nhân quả đã khóa, gate
>=72AHU-step và ngân sách lạc quan>=2%scoremộtpair. Phoenix562AHU-step,
ngân sách0.000215970751=1.4988983%; Fairbanks0, trượtgate.1testqua,562command
giả địnhfloat32 được kiểmtra zero compressor/reheat vàphysicalequations;
khôngcontrolrollout. Gross heatingfloor-ventilation budgetlạnh1.77848%,
chưa trừ replacementairflow/thermalrepayment, khôngphải savings/boundtoàncục;
không tạo candidatepulse. [Nghiên cứuV34](2026-12-11-v34-research.md).

Nhật ký Quang đã lưu và đọc lại Mốc55–57, bảo toàn exactprefix cũ.
Receipt:`evidence/diary-v34-20261211/update_receipt.json`;
trạng thái tiếp nối:[V34](evidence/v34-continuation-20261211/state.json).

## V35 controlled excitation hoàn tất nhưng model không đạt — 11/12/2026

4309rootstep+10nhánh×38step, baseline khớp hoàn toàn raw/action/reward. Fit ba
origin, test hai origin sau cuối tuần, khôngđọc true room/mass/occupancy đểfit.
Ba mode positive cố định có test RMSE3.75757K vsARX1.37197K (xấu173.88%),
P957.48474K, worstroomP9530.8001K, trượtgate.39/39room cófitdesignrank3,
condition15.8–18.7 nhưng input ở vàiroom test vượtfit hàngchụclần. Khôngrefit
hoặcđổigate. Verifier độc lập qua toànraw/sources/branchmutations/reward,
4309referenceactions+theta, sensorforcing, NNLSKKT1.19e−12 vàmetric/gate.

Device-method diagnostic360rows: legacythermalpower RMSerror11.735W/room,
max33.151W, córoundingrho*cp1206vs1207.2; không phải bằng chứng lỗiheatinput
bậclớn. Đây là điều kiệnresponse cófutureforcing, khôngphảiabsolute forecast
hoặcscore. [Nghiên cứuV35](2026-12-11-v35-research.md).

## V36 tái dựng hai nguồn nhiệt xác nhận một giới hạn model — 11/12/2026

Tái dựng geometry ban đầu gộpnetheat vào diffuser, RMSE0.299289K>0.05K,
giữ nguyên thất bại. Đọc source thấy coil trải đều CV, airstream đi qua diffuser;
sửa riêng diagnostic ởsource/directory mới, không simulator/reward. Hai nguồn
đúng cho pooledRMSE0.0000162979K, max0.0000528432K trên5origin V35, qua
ngưỡng0.05K giữ nguyên. Verifier raw/source/hash/metric và coilmap1W ở39VAVs
khớp chính xác. Giữ chỉ contribution cùngphòng cóRMSE0.327–0.654K; đây là
phân rã tuyến tính cóđiềukiện trênheatthật, khôngcanthiệpcommand mới.

Privategeometry impulse coil/airgainratio0.940–0.988, khôngđưa vào controller.
Chỉ ủng hộ thử modelnhânquả tách coil/air và kiểmtra ảnhhưởngphòngkhác;
khôngphải forecast/scoregain. Diskguard8GiB ban đầu chặnlaunch; dọn128MiB
bytecode táitạo được của2taskvenvs, giữdata/source/versions; dùng
PYTHONDONTWRITEBYTECODE=1 vềsau. [Nghiên cứuV36](2026-12-11-v36-research.md).

Nhật ký Quang đã lưu/xuất đọc lại Mốc58–61, exactprefix cũ được bảo toàn.
Receipt:`evidence/diary-v36-20261211/update_receipt.json`.
Trạng thái tiếp nối:[V36](evidence/v36-continuation-20261211/state.json).

## V37 observer nhân quả hai nguồn không đạt — 11/12/2026

Observer chỉ đọc metadata/sensor/history command thực, không lấy hệ sốgeometry
đặc quyền.4testqua; tắtflag khớp modelgốc8639prediction/theta. Coldfullmonth
causalreplay sauweek1: recoveryRMSE0.14244245→0.16589279K, xấu16.4630%,
trượtgate≥10%improvement; recoveryP950.251258→0.259983K.8940samples,
coverage100%. Khôngtest4pairkhác hoặccontrolrollout. Verifierraw/source/env/
arrayhash/metric/gate qua; khôngretune. DeltaCoil/deltaAir có|corr|≥.98 ở38/39
room hồi nhiệt; chỉ là chẩn đoán, khôngchứngminhnguyênnhânduynhất.
[Nghiên cứuV37](2026-12-11-v37-research.md).

Nhật ký Quang đã lưu và đọc lại Mốc62–63, bảo toàn exactprefix cũ;
receipt:`evidence/diary-v37-20261211/update_receipt.json`.
Trạng thái tiếp nối:[V37](evidence/v37-continuation-20261211/state.json).

## V38 giữ nguyên nhiệt độ cuối bước, giảm energy quá nhỏ — 11/12/2026

Truegeometry hai source map và freestate offline, tốiưu39flowgiữnguyên mỗi
baselineendT trên20V30states, sameAHU/run/SAT/recirc/water350.18mẫueligible,
17hộitụ;2testsyntheticqua. Fixed5%headroomgate trượt: predictedsampledtotal
giảm0.04357395%; verifier device-methods độc lập0.04357511%. Baselineenergy
reconstructmax3.06e−8; lệnhfloat32 giữnextT đến1.28e−6K theoverifier.
Khôngfreshsimulator/control/notebook, khôngcậntoàncụchoặcscoremonth/Public.
Giữfailurevàdừngcùngkhônggianlưuluongtứcthời. [Nghiên cứuV38](2026-12-11-v38-research.md).

Nhật ký Quang đã lưu/xuất đọc lại Mốc64–65, bảo toàn exactprefix cũ.
Receipt:`evidence/diary-v38-20261211/update_receipt.json`;
trạng thái tiếp nối:[V38](evidence/v38-continuation-20261211/state.json).

## V39 kiểm chứng môi trường nhánh nội sinh — 11/12/2026

5nhánh×36step+60one-step: nhiệt độRMSE0.000010826K,max0.000030407K;watererror0,qua gate cố định. Dùng thiết bị thật tự tính coil/air từ currentroom/water mới; futurecandidate sensor chỉ để chấm sau sinh trạng thái. Không dùng geometry/futurebaseline trong policy. Rewardrebuild8640auditrow exact;240candidate rewardrow totalRMSE0.0000005215,maxcomponenterror0.0000061095,qua gate riêng. Alignedreference8640actionexact với3inputvariants,129fieldsgiữ,223fieldsmask±1234. Đã kiểm tra độc lập hash/metric/sensor delay. Chưa kiểm chứng >=24hbranch, fullobservationAPI hoặc policy mới, chưa scoregain/Public. [Nghiên cứuV39](2026-12-11-v39-research.md).

Nhật ký Quang đã lưu và xuất đọc lại Mốc66–68, bảo toàn exactprefix cũ. Receipt:`evidence/diary-v39-20261211/update_receipt.json`; trạng thái tiếp nối:[V39](evidence/v39-continuation-20261211/state.json).

## V40 nhánh24h hoàn tất sau tạm dừng — 11/12/2026

Resume giữ nguyên hash564và852baseline; chỉ sinh852modifiedbranch còn thiếu, replay853rootstep do không còn checkpointRAM. Hai24hcases qua fixed/feedbackgates: fixedroommax1.57268e-5K, feedbackmax0.000219589K, maxmeanlossdifference1.7592e-9. Baseline/rootcommands/obs/reward và actualperroomoccupancy exact; terminalair/massdifference errors<7e-8K.2unit tests và independentverifierqua. Hạ tầng chỉ được kiểm chứng trên coldgeometry/regimes này; không scoregain. [V40](2026-12-11-v40-research.md).

## V41 targetoffset nghi ngờ nhưng không xảy ra — 11/12/2026

8640referenceactions exact;9828preparationroomcalls có target294.1K khớp observedcomforttarget.0difference, trượt coverage>=72calls/5rooms. Không tạo policy/rollout, không coi syntheticfixtureoffset là lỗitrain. [V41](2026-12-11-v41-research.md).

## V42 tích nhiệt cuối buổi không đạt — 11/12/2026

Rule1K/2htrướcknownclose, coldOAT ởtrailingwarmquartile;16dayprivateenvironment, final2daysdisablecharging, giữevolvedstate. Modeledloss0.04874234596→0.04890504566, xấu0.3337954%; comfortgiảm6.1591e-7.1872zonecallschỉ2days<3gate; massdebt−.0208518K<−.02.83hsauactivationcuốiđãtính. Giữthấtbại,khôngretune/officialrollout/export.2tests,inputscope8640disabledexact/±unusedfieldexact,4608ownobsactionreplay/metrics verified. [V42](2026-12-11-v42-research.md).

Nhật ký Quang đã lưu và xuất đọc lại Mốc69–73, bảo toàn exactprefix cũ. Receipt:`evidence/diary-v42-20261211/update_receipt.json`; trạng thái tiếp nối:[V42](evidence/v42-continuation-20261211/state.json).

## V43 observedcolddebt earlyrecovery không đạt — 11/12/2026

Giữ15Ksetback/V32no-pressurejoint, thêm3hramp khi observedroom thiếu>4K.3testsqua; disabled4608actions exactV32, enabled±unused223fields exact.16dayprivateENV, final24hmoduleoffwithstatepreserved: loss.04707627224 vsV32.04663904510, xấu.9374702%; vsV22gain4.6878569%<5.12006zonecalls includesweekends7/14. Comfort−.00057462648,energy+.00027893911,carbon+.00073291456; khôngđángchi phí. Independent4608ownobsactionreplay/hash/metrics/packagesgateverified. Giữfailure, khôngretune/officialrollout/export; khôngchọnsubwindowday7cólợi. [V43](2026-12-11-v43-research.md).

Nhật ký Quang đã lưu và xuất đọc lại Mốc74–75, bảo toàn exactprefix cũ. Receipt:`evidence/diary-v43-20261211/update_receipt.json`; trạng thái tiếp nối:[V43](evidence/v43-continuation-20261211/state.json).

## V44 — Kiểm tra hạng dữ liệu đầu vào trên ba đoạn huấn luyện V35

108 bước, hạng hiệu dụng của lệnh 27/78 và của nguồn nhiệt 46/78. Cả 39 van gió đều có cùng lệnh giữa hai nhánh. Dừng khớp mô hình đầy đủ trên dữ liệu này. Đã ghi và đọc lại Mốc 76 trong Nhật ký Quang. Xem `experiments/evidence/v44-spatial-input-rank-20261211/`.

## V45 — Kích thích độc lập hai loại van tại Fairbanks

Hai đoạn huấn luyện và một đoạn chấm mới trên simulator có cùng điều kiện ngoại sinh giữa các nhánh. Lệnh và nguồn nhiệt đạt hạng 78/78. Dự báo liên phòng giảm RMSE từ 0,091971 K xuống 0,091716 K (0,277% so với ngưỡng 10%). Loại mô hình ở bước dự báo. Phép giải độc lập tái lập hai chuỗi dự báo. Chi tiết và biên nhận Nhật ký Quang Mốc 77–78 ở `experiments/evidence/v45-orthogonal-spatial-20261211/`.


## Notebook24 — chọn hướng đầu giờ thích nghi, 11/12/2026

Đã tạo `notebooks/24_submit_adaptive_opening.ipynb` để người dùng nộp.
Bù tải theo giai đoạn riêng lẻ thắng3ca nhưng chỉ giảm0,06876% trên hai ca
trọn tháng, nên không coi đó là bước đủ mạnh tới mục tiêu. Hai hướng sàng
nhanh được dừng: MPC làm lạnh hai bước không chọn lệnh nào; classifier phòng
vắng không đủ precision/coverage. Không chạy phản hồi dài cho hai hướng đó.

Ứng viên cuối học thời điểm có người đầu buổi, giữ khoảng bảo vệ tối đa12call
khi chưa có3buổi có người; sau đó dùng max5mốc đầu tiên gần nhất+2call,
giới hạn3..12, chỉ ngừng bảo vệ khi count hiện tại bằng0. Kiểm tra15trajectory
cũ có64call hết khoảng bảo vệ, khôngcall nào thuộc buổi sau đó có người đến;
đây chỉ là evidence timing. Đã đo phản hồi chính thức đủ30ngày ca lạnh,
14ngày ca chuyển bố cục và7ngày ở hai ca nóng/nhiệt đới.

Bản cuối thắng4/4: Fairbanks1 0.04208479708→0.04201879659 (0,157%);
Phoenix5 7ngày0.01219705686→0.01219078251 (0,051%); Singapore1 7ngày
0.00433972079→0.00433229619 (0,171%); Atlanta8 14ngày
0.00505383381→0.00500189312 (1,028%). Không cộng các tỷ lệ hoặc gộp các
chu kỳ thành dự báo Public. Comfort có tăng nhẹ ở hai ca lạnh/ôn hòa, nhưng
tổng reward có trọng số tốt hơn; giữ đầy đủ component deltas.

Source notebook cuối khớp toàn bộ command của các run lạnh/nóng/nhiệt đới
được tái dùng; ca Atlanta chạy trực tiếp đúng bản ghép. Kiểm tra xuất chỉ gồm
source/hash, syntax, tự chứa controller, gateway/setup giữ nguyên và Output
trống. Không nộp Kaggle hộ. Public<0,0095 chưa được xác nhận, notebook23
còn pending theo cập nhật người dùng. Evidence/receipt/handoff ở
`experiments/evidence/submission24-adaptive-opening-final-20261211/`.


## Final notebook24 audit in isolated runtime — 11/12/2026

Đã tạo `.venv-final24`: Python3.12.14 / NumPy2.0.2 / Numba0.60.0, dùng
thư viện đã cài sẵn trên máy, tách riêng môi trường kiểm tra. Không đổi
notebook24 (SHA256 `6a252f104ec382e410214048a7e41f4e02e032f812ce6f8a0e09bf33a42e0efa`).

Hai ca mới đều đủ8640bước/30ngày, cùngseed42 và môi trường với baselineV22;
initial observation và toàn bộ chuỗi exogenous khớp hoàn toàn:

| Ca | Notebook24 local | V22 local | Giảm loss |
|---|---:|---:|---:|
| building8 / Phoenix4 |0.009400464|0.009548394|1.55%|
| building7 / Fairbanks7 |0.007116684|0.007907384|10.00%|

Ước lượng Kaggle tương đối khoảng **0.0096**, khoảng tham khảo **0.0093–0.0100**.
Hiệu chuẩn từ PublicV21=0.01269 và PublicV22=0.01028; cập nhật2ca fullmonth
vào panelnềnV78,8ca còn lại là proxy cũ. Phép tỷ lệ trực tiếp cho0.00956468;
hiệu chỉnh theo mức chuyển giao lịch sử cho0.00964039. Không phải điểm Kaggle
đã chấm hoặc khoảng tin cậy thống kê; chưa nên cam kết Public<0.0095.

Review độc lập không tìm thấy lỗi code/đóng gói chặn nộp. Đã kiểm tra giao diện
server đã tải về, reset, dtype/shape/range và hàng đợi cảm biến. Chưa chạy RPC
Kaggle thật. Rủi ro còn lại: buổi đến muộn/thưa khác lịch sử; một ca lạnh cũ
đánh đổi tăngcomfortpenalty khoảng6.3%để giảm tổngloss. Giữ nguyên bản đã test.

Evidence: `experiments/evidence/final24-local-audit-20261211/` gồm environment,
hai kết quả fullmonth, `prediction.json`, `review.json`, `summary.json`.

## 12/12/2026 — Cập nhật Nhật ký Quang đến notebook 25

Đã đọc lại thẻ Nhật ký Quang trên Google Docs, xác định nội dung cũ dừng ở Mốc 80 về thiết kế V47. Bổ sung Mốc 81–98, gồm kết quả V47 và các hướng V48–V95, ghép notebook 23, quá trình thử V96–V113 và chọn V108 cho notebook 24 final, hiệu chỉnh dự đoán theo điểm Public 23 = 0,00965 và Public 24 = 0,00958, nghiên cứu V114 và các lượt thử notebook 25. Phân biệt sáu ca có kết quả mô phỏng khớp với lệnh bản cuối và bốn ca tính lại điện trên lịch sử đã đo. Điểm notebook 25 khoảng 0,00949 là dự đoán, chưa có Public xác nhận. Đã lưu vào Drive và xuất đọc lại, bảo toàn chính xác nội dung cũ. [Biên nhận](evidence/diary-20261212-complete/update_receipt.json).
