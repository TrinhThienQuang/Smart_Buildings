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
