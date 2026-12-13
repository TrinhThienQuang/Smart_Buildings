# Các notebook của nhóm (tổ chức theo từng nhánh)

Toàn bộ notebook đã được phân tách gọn theo từng nhánh phát triển để tránh trùng số thứ tự và dễ kiểm tra tái lập:

| Thư mục | Hướng phát triển | Bản nộp cuối trong kho mã | Điểm Public LB | Hướng dẫn chi tiết |
| --- | --- | --- | ---: | --- |
| [`shared/`](shared/README.md) | Starter & thu thập rollout chung (02–04) | [`04_submission.ipynb`](shared/04_submission.ipynb) | `0.06535` (mốc đầu) | [`shared/README.md`](shared/README.md) |
| [`thermal_control/`](thermal_control/README.md) | Điều khiển nhiệt / Plant / Adaptive (Quang, 11–25) | [`25_submit_thermal_control.ipynb`](thermal_control/25_submit_thermal_control.ipynb) (bản 24: `0.00958`) | `0.00958` (NB24) | [`thermal_control/README.md`](thermal_control/README.md) |
| [`ridge/`](ridge/README.md) | Nhánh Ridge 8 thế hệ Gen-1 → Gen-4.5 (Phong, 01–08) | [`13_submission_ridge_v71_unified.ipynb`](ridge/08_ridge_v71_unified/13_submission_ridge_v71_unified.ipynb) | **`0.00959`** | [`ridge/README.md`](ridge/README.md) |
| [`boosting/`](boosting/README.md) | Nhánh Tree / Adaptive / Thermal Boosting (Nguyên, 07–30) | [`30_submission_thermal_boosting_v6.ipynb`](boosting/30_submission_thermal_boosting_v6.ipynb) | `0.01019` | [`boosting/README.md`](boosting/README.md) |
| [`mlp/`](mlp/README.md) | Nhánh MLP / Anchored MLP / Adaptive Zone MLP (05–10, 14–17) | [`17_submit_adaptive_zone_mlp.ipynb`](mlp/17_submit_adaptive_zone_mlp.ipynb) | `0.02210` | [`mlp/README.md`](mlp/README.md) |

## Điều khiển nhiệt của Quang (`thermal_control/`)

Bản cuối của Quang là [`thermal_control/25_submit_thermal_control.ipynb`](thermal_control/25_submit_thermal_control.ipynb).
Notebook có sẵn bộ điều khiển và mô hình cây. Trên Kaggle, gắn dữ liệu
Smart Buildings Competition, dùng CPU, tắt Internet rồi Save & Run All.
Người dùng tự thực hiện Submit to Competition.

| Bản | Điểm Public đã xác nhận |
| --- | --- |
| [22](thermal_control/22_candidate_vacancy_thermal.ipynb) | 0,01028 |
| [23](thermal_control/23_candidate_startup_load.ipynb) | 0,00965 |
| [24 final](thermal_control/24_submit_adaptive_opening.ipynb) | 0,00958 |
| [25 final](thermal_control/25_submit_thermal_control.ipynb) | Chưa có điểm xác nhận, dự đoán khoảng 0,00949 |

## Đọc theo quá trình phát triển

- `shared/` (02–04): thu thập dữ liệu, huấn luyện baseline và đóng gói bản nộp đầu.
- `mlp/` (05–10, 14–17): thử MLP, hiệu chỉnh quanh Ridge và chưng cất Adaptive Zone MLP.
- `thermal_control/` (11–13, 18–25): tối ưu bộ điều khiển adaptive, hiệu suất năng lượng, tải nhiệt trực tuyến, mở cửa thích nghi và điều khiển nhiệt bản 25.
- `ridge/` (`01_ridge_zone/` → `08_ridge_v71_unified/`): 8 thế hệ Ridge từ `0.06535` → **`0.00959` Public LB** (đã đóng băng).
- `boosting/` (07–30): Tree Boosting, Adaptive Boosting V2/V3, Thermal Boosting V4/V5/V5.1/V6 (`0.01019` Public LB).

Giữ cả hai file 24 để thấy bản ứng viên và bản cuối. Các mục bên dưới ghi lại
hướng dẫn tại thời điểm tạo từng notebook. Điểm dự đoán và lệnh đóng gói cũ
trong phần lịch sử không thay thế hướng dẫn của bản cuối ở đầu trang.

[Báo cáo bản 25](../experiments/2026-12-12-notebook25-final.md) ghi rõ năm ca
chạy trực tiếp với mã cuối, một ca khớp đủ lệnh với lượt mô phỏng đã chạy và
bốn ca tính lại điện trên lịch sử đã đo. Dự đoán dùng điểm Public 24 làm mốc.

Có thể đóng gói lại bản 25 từ mã và các ô đã lưu bằng
`python experiments/evidence/notebook25-20261212/package.py final --release`.
Mã này kiểm tra nguồn và giữ đúng nội dung của notebook đã thử nghiệm.

## Hướng dẫn và kết quả theo từng giai đoạn

# Kaggle collection and training notebooks

> **Nhánh Ridge (`feat/ridge`):** Toàn bộ các notebook Ridge đã được tổ chức theo từng phiên bản trong [`notebooks/ridge/`](ridge/README.md):
> - [`ridge/01_ridge_zone/`](ridge/01_ridge_zone/README.md): `03_train_baseline.ipynb`, `04_submission.ipynb` (Gen-1A Ridge Zone V1/V2/V3)
> - [`ridge/02_ridge_plant/`](ridge/02_ridge_plant/README.md): `05_plant_optimization.ipynb`, `04_submission_plant_final.ipynb` (Gen-1B Plant Final `0.05173` LB)
> - [`ridge/03_adaptive_ridge/`](ridge/03_adaptive_ridge/README.md): `06_eval_adaptive_ridge.ipynb`, `06_submission_adaptive_ridge.ipynb` (Gen-2 Adaptive Ridge V4.1 `0.02120` LB)
> - [`ridge/04_thermal_ridge/`](ridge/04_thermal_ridge/README.md): `07_collect_thermal_rollouts.ipynb`, `08_train_eval_ridge_v5.ipynb`, `08_submission_ridge_v5.ipynb` (Gen-3 Thermal Ridge V5 `0.01261` LB)
> - [`ridge/05_ridge_thermal_vacancy/`](ridge/05_ridge_thermal_vacancy/README.md): `09_eval_ridge_vacancy_zeroshot.ipynb`, `10_collect_thermal_vacancy_rollouts.ipynb`, `10_train_eval_ridge_thermal_vacancy.ipynb`, `10_submission_ridge_thermal_vacancy.ipynb` (Gen-3.5 CV10 `0.0075403`)

`02_collect.ipynb` collects teacher observation/action/reward data with the new
evaluator. It does not train a model or submit to the competition.

## Files to use

- Notebook: `notebooks/02_collect.ipynb`.
- Source ZIP: `artifacts/kaggle/smart-buildings-source-56de23f.zip` (generated,
  ignored by Git, approximately 1.9 MB).
- Source revision: `56de23fcbaa20c066c1687a8954694f1ddead1b7`.

Rebuild the source package from the repo root with:

```powershell
.\.venv\Scripts\python.exe scripts/build_kaggle_source.py
```

The script uses committed runtime files from that revision, not working-tree
changes, and adds a manifest with every file's SHA-256. It also writes a ZIP
checksum sidecar. If the output already exists, it refuses to overwrite it;
choose another `--output` path to rebuild. For a future source revision, use
`--revision <full-commit>` and update `EXPECTED_SOURCE_COMMIT` in the notebook.

## First run on Kaggle

1. Create a Kaggle Dataset from the source ZIP. A private dataset can be used for
   team development; share it with the other members as needed.
2. Create a Kaggle Notebook and import/upload `02_collect.ipynb`.
3. Choose CPU and attach the source Dataset with **Add Input**. The notebook finds
   either the ZIP or its extracted folder under `/kaggle/input`. If several source
   copies are attached, set `SOURCE_INPUT` to the exact ZIP or source folder path.
4. Leave `RUN_FULL_COLLECTION = False` for the first run. The evaluator uses
   Python 3.12 and exact dependency pins from `pyproject.toml`. A Kaggle Python
   3.13 kernel is supported by calling a separate 3.12 environment. For first
   setup, enable Internet for development, set `INSTALL_DEPENDENCIES = True`,
   and run from the beginning. If Internet is locked, complete Kaggle's
   **Get phone verified** first. The notebook uses uv to create/install the
   runtime (bootstrapping uv into a temporary folder if needed). It keeps this
   runtime and caches outside `/kaggle/working`, without replacing kernel packages.
   A pre-existing Python 3.12 environment with matching packages can be supplied
   as `RUNTIME_PYTHON` with installation disabled. A matching 3.12 kernel can
   also run directly with installation disabled.
5. Run all cells. Check the 288-step smoke output, source commit, array shapes,
   occupancy and action variation. The notebook validates ranges, finiteness,
   metadata, hashes, reward alignment and episode completeness.
6. Save a notebook version with its output. **Save & Run All** executes a fresh
   run and saves the resulting files; this is not a leaderboard submission.

An interactive rerun reuses an existing episode only after validating that its
entire source snapshot, scenario, policy, horizon and data are consistent.
`collection_source.json` and the copied source manifest bind the output folder
to that source snapshot; they are never replaced to relabel existing episodes.
Incomplete output
raises an error; use a new `DATASET_VERSION` instead of mixing or overwriting it.

## Full train collection

After the smoke check succeeds:

```python
DATASET_VERSION = 'rollouts-v1-full'
RUN_FULL_COLLECTION = True
```

The default `TRAIN_PAIRS` are `building_train_1/fairbanks_1` and
`building_train_1/phoenix_5`, each at 8640 steps. They are a small cold/hot starter
set, not all 20 train scenarios. Extend the list using the supplied scenario
pairs in `configs/local_cv_splits.yaml`; only buildings 1, 2, 4, 5 are allowed.
Buildings 7, 8 are reserved for validation and rejected by the collection helper.

The output is under `/kaggle/working/<DATASET_VERSION>/`:

```text
collection_manifest.json
collection_source.json
collection_environment.json
source_manifest.json
smoke/<building>/<weather>/pid_water/rollout.npz
smoke/<building>/<weather>/pid_water/rollout_metadata.json
train/<building>/<weather>/pid_water/rollout.npz
train/<building>/<weather>/pid_water/rollout_metadata.json
```

`train/` only exists when full collection runs. The manifest records the source
commit, evaluator environment and verified episode directories. It records the
kernel's inspection environment separately. Reusing output with a different
evaluator environment is rejected; choose a new `DATASET_VERSION`.
Environment identity covers Python and direct dependency pins; transitive
distribution versions are not locked or compared.
Smoke-only output has
`purpose: smoke-only`; it is useful for checking the next notebook's data loader,
not for assessing controller quality. In the current local 288-step sample,
occupancy is zero for the entire episode.

## Team handoff

One member uploads/versions the shared source; the others reuse that same source
Dataset. Save and share the collection notebook's output, then attach it as an
Input in the training notebooks. Dataset sharing and notebook sharing are
separate settings. Select the same input version explicitly when comparing runs.

Training notebooks should read `collection_manifest.json`, select the `train`
episodes, and create a consistent per-zone feature schema using each episode's
metadata. Keep smoke data separate. Source changes, dataset changes and model
experiments are distinct versions; record all three in the experiment log.

Official references: [Kaggle Notebooks](https://www.kaggle.com/docs/notebooks),
[Kaggle Datasets](https://www.kaggle.com/docs/datasets),
[uv Python environments](https://docs.astral.sh/uv/pip/environments/).

## Updating an already imported notebook after a Python 3.13 error

Re-import the updated `notebooks/02_collect.ipynb` via **File > Import Notebook**.
Keep the existing source Dataset attached; it does not need a new upload.
Enable Internet, set `INSTALL_DEPENDENCIES = True`, leave full collection disabled,
and Run All. Expected logs include `Evaluator import OK` and `Evaluator Python:
3.12.x` even when the notebook kernel is 3.13. A setup failure does not mean
collection succeeded. Save & Run All starts a fresh session, so retain the setup
flag for saved runs that need to rebuild their temporary environment.

## Notebook 03: train baseline dùng chung

Import `03_train_baseline.ipynb` vào một notebook Kaggle mới, chọn CPU. Dùng
**Add Input** gắn đúng **một nguồn rollout train** (hỗ trợ cả hai định dạng):
- Output/version của notebook `02_collect` có `collection_manifest.json` và
  `purpose: train-starter` (ví dụ `rollouts-v1-full`), **hoặc**
- Thư mục rollout trực tiếp từ `evaluate.py --save-rollouts` (ví dụ
  `exp-quang-collect-rollouts/collected_train` gồm đủ 20 kịch bản train thuộc
  buildings `1, 2, 4, 5`; bộ đọc vẫn tự động chặn nếu lọt `building_train_7`/`8`).

Dataset ZIP source đơn lẻ chưa chứa dữ liệu để train, nhưng cần gắn thêm khi bật
`RUN_SIMULATOR_VALIDATION = True` cùng với thư mục `collected_train` không nhúng
sẵn source.

Giữ cấu hình mặc định rồi Run All. Phần train dùng NumPy sẵn trong kernel,
bao gồm Python 3.13; không gọi simulator, không cần Internet hoặc cài Python3.12.
Nếu gắn nhiều phiên bản dataset, đặt `DATASET_INPUT` tới chính thư mục chứa
`collection_manifest.json`. Dùng `EXPERIMENT_ID` mới cho mỗi lần thử trong cùng
phiên; khi output đã có, notebook yêu cầu tên mới để bảo vệ kết quả.

Baseline đầu tiên là Ridge học damper/reheat theo từng zone, có cùng 18 feature
cho các building khác số phòng. Sensor/action được chọn bằng metadata, nhiệt độ
được giải chuẩn hóa sang đơn vị vật lý. AHU/pump và các switch giữ `pid_water`.
Không đưa building/weather/zone ID hoặc reward vào feature.

Mỗi episode chia theo thời gian: 80% đầu cho fit, bỏ 288 bước trước mốc chia,
20% cuối cho kiểm tra bắt chước. Mọi zone cùng timestep ở cùng phần. Scaler và
model chỉ fit trên phần train. Bản đầu không refit trên phần validation; model
export chính là model được đo metric. MAE/MSE action chỉ là diagnostic trong
building train, chưa phải chất lượng điều khiển trên building holdout.

Output dưới `/kaggle/working/<EXPERIMENT_ID>/`:

```text
zone_ridge.npz             # weights, scaler, schema; không dùng pickle
learned_zone_policy.py    # feature + model inference + hybrid policy
feature_schema.json
training_report.json      # input/code hashes, split, config, metric, versions
validate_policy.py
```

Notebook nạp lại NPZ và kiểm tra prediction giống model vừa train. Lưu bằng
Save Version > Save & Run All; mỗi thành viên copy notebook train, chọn cùng
input version/split rồi thử các feature hoặc phương pháp khác.

Muốn đo controller trong simulator, dùng `EXPERIMENT_ID` mới và đặt
`RUN_SIMULATOR_VALIDATION = True`, bật Internet và
`INSTALL_DEPENDENCIES = True` nếu cần thiết lập runtime3.12. Source đầy đủ đã có
trong output notebook02; cũng có thể gắn Dataset source và chỉ định `SOURCE_INPUT`.
Mặc định so sánh với pid_water trên building7/fairbanks7 và building8/phoenix4,
8640 bước mỗi policy/scenario. Các building này không được dùng fit model.
Source phải khớp dataset và artifact phải khớp hash trong training report.

Metric theo `score_leaderboard.py` là mean absolute per-scenario mean reward:
**càng thấp càng tốt**. Báo cáo `full_holdout_subset` chỉ là tập con validation,
không phải điểm leaderboard chính thức. Đổi số bước ngắn sẽ ghi `smoke_only` và
không kết luận model tốt hơn. Kết quả nằm ở `simulator_validation/` cùng CSV,
report và log; fallback PID được đếm rõ.

Rebuild notebook từ các module đã kiểm thử:

```powershell
.\.venv\Scripts\python.exe scripts/build_training_notebook.py
```

Notebook chứa sẵn các module cần thiết; người dùng Kaggle chỉ cần import file
ipynb. Hai episode building1 là dataset khởi đầu. Thu thêm building2/4/5 bằng
notebook02 khi cần tăng độ đa dạng.

Các công tắc cấu hình **Ridge V3** ngay ở cell đầu của `03_train_baseline.ipynb`:

- `FEATURE_VERSION = 'zone-v1' | 'zone-v2'`: chọn 18 đặc trưng gốc (`zone-v1`) hoặc 25 đặc trưng mở rộng (`zone-v2`: $\Delta T$, ngữ cảnh cùng AHU, sai số bậc 2, `supply_minus_zone_k`).
- `REWARD_WEIGHT_MODE = 'none' | 'exp' | 'inv'` (kèm `REWARD_WEIGHT_STRENGTH`, `REWARD_WEIGHT_MIN`): bật nghiệm đóng **Reward-Weighted Ridge** gán trọng số mẫu theo `reward` của từng bước thời gian.
- `zone_ridge.npz` tự lưu `feature_version` nên `04_submission.ipynb` và `05_plant_optimization.ipynb` đọc tự động cả bản `zone-v1` lẫn `zone-v2`.

## Notebook 04: đóng gói submission độc lập (`04_submission.ipynb`)

`notebooks/04_submission.ipynb` là notebook submission **thuần NumPy** (độc lập,
không cần cài `smart_buildings` hay bật Internet) được sinh tự động từ mã nguồn
đã kiểm thử (`pid.py`, `pid_plus.py`, `zone_baseline.py`), khớp trực tiếp giao
diện `smart_buildings_inference_server.Policy`.

Sinh lại sau khi sửa model/controller:

```powershell
.\.venv\Scripts\python.exe scripts/build_submission_policy.py
```

Cách đưa lên Kaggle Submission Notebook:

1. Mở notebook mẫu cuộc thi trên Kaggle → **File → Import Notebook** chọn `notebooks/04_submission.ipynb`.
2. Bấm **Add Input**, gắn output của notebook `03_train_baseline` (ví dụ `Ridge Baseline` chứa `zone_ridge.npz`) cùng dataset cuộc thi `Smart Buildings Competition`.
3. Kiểm tra `EXPECTED_MODEL_SHA256` khớp bản model muốn nộp (hoặc đặt `None` nếu chỉ gắn 1 version).
4. Bắt buộc tắt **Internet: Off**, chạy **Run All** kiểm tra kịch bản công khai, sau đó **Save Version → Save & Run All → Submit**.

## Notebook09–10: MLP hiệu chỉnh Ridge (01/12/2026)

Đây là thí nghiệm mới sau khi MLP submission V3 đạt Public 0.07517, kém V2 0.06927.
Giữ Ridge của submission nhóm V5 (0.05387) làm nền, chỉ học hiệu chỉnh zone có giới hạn;
không mặc định coi imitation MAE thấp là điểm điều khiển tốt.

| Notebook | Input | Mục đích |
| --- | --- | --- |
| [09_train_anchored_mlp.ipynb](09_train_anchored_mlp.ipynb) | Output `exp-quang-collect-rollouts` (20 episode) + `Ridge v2 - 20 scenerios` đúng hash V5 | Train MLP nhỏ, export bundle Ridge + MLP |
| [10_validate_anchored_mlp.ipynb](10_validate_anchored_mlp.ipynb) | Competition + output notebook09 | So Ridge, ba mức hiệu chỉnh MLP và pump fix riêng |

Chạy09 trước, lưu output Succeeded. Tạo notebook/session mới cho10, chạy smoke rồi full.
Cả hai đều không dùng Submit to Competition. Chỉ đóng gói submission khi có kết quả
vòng kín đủ10 kịch bản và không có suy giảm lớn ở từng khí hậu.

[Hướng dẫn Input, hash model, cấu hình và tiêu chí đánh giá](../experiments/2026-12-01-mlp-next-experiment.md).
Sinh lại notebook bằng `python scripts/build_anchored_notebooks.py`.

## Notebook18–19: tối ưu sau MLP V5 (05/12/2026)

**Đã có kết quả notebook18 v1/run378309374:** pressure reset giảm mean5 train
1,66%; hai biến thể lead làm score xấu hơn38–47%. Không candidate nào đạt train
gate5%, nên không có validation10/bundle. **Chưa chạy notebook19 cho Output này**;
không cần chạy lại cùng grid. Chi tiết trong tài liệu nghiên cứu bên dưới.

Tạo **notebook Kaggle mới**, import `18_optimize_efficiency.ipynb`. Gắn duy nhất
**Smart Buildings Competition**, chọn **CPU/Accelerator None**, **Internet Off**.
Không cần Output MLP, rollout dataset hay Output notebook11: cấu hình champion
đúng hash đã được nhúng trong notebook.

1. Chạy mặc định `MODE="smoke"` để kiểm tra runtime và action.
2. Sau khi smoke thành công, mở session mới, đặt `MODE="full"`, giữ `WORKERS=4`,
   rồi **Save Version → Save & Run All**.
3. Full screen so 4 cấu hình trên 5 train pairs, mỗi episode đủ8.640 bước. Chỉ
   chọn theo kết quả train; cấu hình đạt gate mới được so với champion trên
   đủ10 pairs buildings7/8. Nếu tới bước validation thì tổng cộng40 episode,
   có thể mất vài giờ. Console in tiến độ mỗi1.440 bước.
4. Đọc `efficiency-full/screen/report.json` và
   `efficiency-full/validation/report.json` nếu có. Chỉ khi gate cuối đạt mới
   có `efficiency-full/efficiency_submission.json`.
5. Khi đã có bundle, lưu Output Succeeded, import
   `19_submit_efficiency.ipynb` vào notebook submission mới; gắn **Competition +
   toàn bộ Output notebook18 full**, CPU/None, Internet Off. Run All rồi lưu và
   submit để có điểm Public mới.

Nếu không có bundle, không dùng notebook19: candidate chưa vượt đối chứng.
Notebook19 tự kiểm tra đủ20 kết quả paired,8.640 bước, đúng source/config,
champion và gate; không fallback về cấu hình mặc định. Nếu gắn nhiều bundle,
đặt `BUNDLE_PATH` tới đúng file cần dùng.

Đây là tối ưu policy theo simulator reward, không train MLP lại. Chưa có bằng
chứng đạt Public0,01. Hai cơ chế thử nghiệm là giảm áp suất quạt đồng thời bù
damper để giữ lưu lượng và dự báo nhiệt độ ngắn từ lịch sử quan sát.
Buildings7/8 đã được xem trước đây, nên được gọi là development validation.

Chi tiết nghiên cứu, bằng chứng và giới hạn:
[`2026-12-05-efficiency-research.md`](../experiments/2026-12-05-efficiency-research.md).
Rebuild bằng `python scripts/build_efficiency_notebooks.py`.

## Notebook20: tìm kiếm trực tiếp reward sau kết quả notebook18

**Kết quả V1/run378359282 đã hoàn tất:** trial03 mean5 train0,030220214,
chỉ giảm0,72%; trial05 mean0,034087056,xấu hơn11,98%. Pressure reset của vòng18
vẫn tốt nhất ở0,029934130. Không candidate nào đạt gate,`selected=null`,không
có validation10 hoặc bundle; chưa dùng notebook19 cho Output này. Kết quả đã
được ghi vào Mốc18 trong Nhật ký Quang trên Google Docs.

`20_search_full_reward.ipynb` thay grid lead đã thất bại bằng tìm kiếm6 tham số
Plant trên episode đủ30 ngày. Tám cấu hình mới đều giữ pressure reset và
`lead_steps=0`; lấy mẫu Latin hypercube để phủ các khoảng đã đặt trước.

- **Input:** Smart Buildings Competition + **toàn bộ Output**
  `exp_quang_optimize` Version1/run378309374 (notebook18). Không cần model MLP,
  rollout dataset hoặc cài thêm package.
- **Thiết lập:** CPU/None, Internet Off,4 worker. Chạy `MODE="smoke"`; sau khi
  thành công, dùng session mới, đặt `MODE="full"`, `N_TRIALS=8`, Save & Run All.
- **Tìm kiếm:** đo8 trial mới trên Fairbanks1/Phoenix5, mỗi episode8640 bước;
  chọn3 trial/ứng viên tốt nhất theo mean+0.15×max để đo đủ5 train pairs. Hai
  đối chứng champion và pressure reset vẫn có trong bảng cuối. Chỉ chọn theo
  mean5 và gate đã đặt, sau đó cố định candidate trước validation10.
- **Tiết kiệm lượt chạy:** kiểm tra20 receipt và source của Output18; chỉ tái
  dùng10 episode champion/pressure nếu toàn bộ126 file simulator/scenario,
  source policy/evaluator, Python và packages khớp. Cache tách theo config,
  scenario,seed,horizon. Nếu khác thì tính lại baseline. Cache không trộn smoke
  với full. Resume cùng thư mục Output chỉ khi search manifest khớp; Input cũ
  gắn riêng không tự khôi phục cache vào `/kaggle/working`.
- **Ngân sách:** cache khớp thì tối đa25 episode train mới; nếu đạt gate,
  thêm20 episode validation. Nếu cache không tương thích thì có thể cần thêm10
  baseline. Dự trù vài giờ; runtime không được bảo đảm.
- **Đọc kết quả:** `reward-search-full/search_report.json`, `stage1.json`,
  `train_results.json`, `chosen_candidate.json` nếu có, rồi
  `validation/report.json` nếu train gate đạt. Chỉ có
  `efficiency_submission.json` khi validation10 cũng đạt. Khi đó dùng lại
  notebook19, gắn Competition + Output notebook20 đã lưu thành công.

Smoke và các kiểm thử xác nhận pipeline, không phải kết quả score mới. Mục tiêu
Public khoảng0,01 vẫn chưa được chứng minh. Không thay ngưỡng gate theo kết quả
một trial và không chọn lại tham số bằng panel7/8. Các pair7/8 đã dùng trước đây
nên được gọi là development validation.

Rebuild bằng `python scripts/build_full_reward_notebook.py`.

## Notebook21: nộp controller nhận dạng tải nhiệt — 05/12/2026

**Dùng bản này cho lượt nộp tiếp theo.** Đã đo đủ30 ngày trên10 cặp
development local: mean **0,019837183 →0,009628108**, giảm51,46%, thắng10/10.
Đây chưa phải Public mới. Controller nhận dạng tải nhiệt online, bù độ trễ
sensor và giới hạn coil; không train lại MLP.

1. Tạo **New Notebook** trên Kaggle, chọn **File → Import Notebook**, nhập
   `21_submit_thermal_load.ipynb`.
2. Gắn **Smart Buildings Competition**. Chọn **Accelerator None (CPU)**,
   **Internet Off**. Không cần Output18/20, rollout hoặc model MLP.
3. **Save Version → Save & Run All**. Khi thành công, **Submit to Competition**.
   Run All chạy scenario mẫu; điểm Public chỉ có sau khi submit và chấm xong.

Notebook đã tự chứa source/config cố định. Bản vector hóa khớp từng action trên
15 trajectory candidate đủ8640 bước (5 train +10 development). Không chọn lại
tham số theo development. Panel10 đã dùng trước đây, nên chưa phải test độc lập.

[Bảng kết quả và bằng chứng](../experiments/2026-12-05-efficiency-research.md#kết-quả-cuối-controller-nhận-dạng-tải-nhiệt-đủ30-ngày).
Rebuild sau khi có đủ bằng chứng bằng:
`python scripts/build_thermal_submission.py --validation artifacts/thermal-paired-v1 --optimized`.


### 22_candidate_vacancy_thermal.ipynb

Ứng viên tự phát triển để chấm tiếp sau notebook21. Đủ5train+10development,
8640bước/ca; developmentmean0.009628108→0.007600565 (−21.06%), thắng10/10.
Đã đối chiếu25920hành động trênPython3.13/NumPy2.1 và adapter reset.
**Chưa vượt25%gate development; Public<0.01chưa được xác nhận.**
Import file vào Kaggle, gắn Smart Buildings Competition, CPU/InternetOff,
SaveVersion→Save&RunAll để kiểm tra runtime rồi người dùng tự Submit.
Notebook có toàn bộ controller; không cần gắn output/weights từ notebook khác.
Chế độ export nghiêm ngặt vẫn bị chặn; file này là candidate-only có ghi rõ
trạng thái, không phải chứng nhận score ẩn. Evidence ở
experiments/evidence/vacancy-thermal-20261208/handoff_report.json.


## Notebook24 — đầu giờ thích nghi (11/12/2026)

File để nộp tiếp: `24_submit_adaptive_opening.ipynb`. Gắn Smart Buildings
Competition, CPU / Internet Off, Save Version → Save & Run All → Submit.
Không cần Output hoặc model từ notebook khác. Notebook23 được giữ nguyên.

Hướng chính: học thời điểm cảm biến bắt đầu ghi nhận có người từ các buổi
trước; kết thúc bảo vệ đầu giờ sớm khi đã quá khoảng thường lệ mà tòa nhà
vẫn trống. Giữ bảo vệ mặc định khi chưa đủ lịch sử. Bổ sung dự trữ lạnh nhỏ
trước những lần mở cửa đầu tiên và bù tải theo giai đoạn.

| Ca | Chu kỳ thực tế | Giảm tổng loss so với notebook23 |
|---|---:|---:|
| Fairbanks1 / building1 |30 ngày|0,157%|
| Phoenix5 / building1 |7 ngày|0,051%|
| Singapore1 / building2 |7 ngày|0,171%|
| Atlanta8 / building7 |14 ngày|1,028%|

Đây là kết quả simulator/reward chính thức trên các ca local đã biết, không
phải điểm Kaggle. Không gộp các chu kỳ khác nhau thành điểm Public. Bản ghép
được đo trực tiếp ở Atlanta; ba kết quả còn lại chỉ tái dùng sau khi mọi
hành động trên chính lịch sử đó khớp hoàn toàn với bản ghép.
Mốc Public <0,0095 **chưa được xác nhận**; notebook23 vẫn đang chờ chấm theo
cập nhật cuối của người dùng.

Bằng chứng: `experiments/evidence/submission24-adaptive-opening-final-20261211/final-assessment.json`.
Rebuild: `python scripts/build_adaptive_opening_submission.py`.


### Review cuối notebook24 và môi trường riêng — 11/12/2026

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

## Cập nhật từ nhánh Ridge

Khi cần đóng gói kèm cấu hình tầng Plant (`--plant-preset` hoặc `--plant-config`), truyền thêm cờ:

```powershell
python scripts/build_submission_policy.py --plant-preset sensor_band_worst_zone --model-sha256 v2
# hoặc từ file JSON sau bước tune:
python scripts/build_submission_policy.py --plant-config results/plant_tune/plant_config.json --model-sha256 v2
```

## Notebook 05: tối ưu & đối chứng tầng Plant (`05_plant_optimization.ipynb`)

`notebooks/05_plant_optimization.ipynb` chạy mô phỏng nền trên Kaggle CPU (tự động tiếp tục từ `receipts/` nếu bị ngắt), điều khiển qua `RUN_MODE`:

- `RUN_MODE = 'smoke'`: kiểm tra nhanh 288 bước trên 2 kịch bản.
- `RUN_MODE = 'tune'`: chạy coordinate search trên `TUNE_SCENARIOS` thuộc tập train (`buildings 1, 2, 4, 5`; chặn cứng `buildings 7, 8`) → xuất `plant_config.json`, `tuning_summary.csv`, `tuning_report.json`.
- `RUN_MODE = 'evaluate'`: đánh giá đối chứng các preset trong `CANDIDATE_PRESETS` (kèm `TUNED_CONFIG_PATH` nếu có) trên `EVAL_SCENARIOS` (`buildings 7, 8`), tách đủ 4 cột `Score`, `Comfort`, `Energy`, `Carbon` → xuất `evaluation_summary.csv`, `evaluation_results.csv`, `evaluation_report.json`.

Sinh lại notebook sau khi cập nhật `smart_buildings/learning/plant_tuning.py`:

```powershell
python scripts/build_plant_tuning_notebook.py
```
