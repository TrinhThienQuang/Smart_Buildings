"""Generate standalone Kaggle notebooks for Gradient Boosted Trees (07 & 08).

Single source of truth:
- `notebooks/boosting/07_train_boosting.ipynb`: embeds `zone_boosting.py`, `rollout_dataset.py`,
  `validate_boosting_policy.py`, and the Python 3.12 runtime helpers from `02_collect.ipynb`.
- `notebooks/boosting/08_submission_boosting.ipynb`: pure-NumPy standalone Kaggle submission
  notebook embedding `pid.py`, `pid_plus.py`, and the inference-only portion of
  `zone_boosting.py` (zero scikit-learn / LightGBM / Internet dependencies at submit time).
"""

from __future__ import annotations

import json
from pathlib import Path
import re
from textwrap import dedent

ROOT = Path(__file__).resolve().parents[1]
TRAIN_NOTEBOOK_PATH = ROOT / 'notebooks/boosting/07_train_boosting.ipynb'
SUBMISSION_NOTEBOOK_PATH = ROOT / 'notebooks/boosting/08_submission_boosting.ipynb'
TRAIN_HELPER_MARKER = '# === Training & Compilation Helpers (stripped from standalone submission notebook) ==='


def _md_cell(cell_id: str, text: str) -> dict:
    return {
        'cell_type': 'markdown',
        'id': cell_id,
        'metadata': {},
        'source': dedent(text).strip().splitlines(keepends=True),
    }


def _code_cell(tag: str, text: str) -> dict:
    return {
        'cell_type': 'code',
        'id': tag,
        'metadata': {'tags': [tag]},
        'execution_count': None,
        'outputs': [],
        'source': dedent(text).strip().splitlines(keepends=True),
    }


def _notebook(cells: list[dict]) -> dict:
    return {
        'cells': cells,
        'metadata': {
            'kernelspec': {
                'display_name': 'Python 3',
                'language': 'python',
                'name': 'python3',
            },
            'language_info': {'name': 'python', 'version': '3.12'},
        },
        'nbformat': 4,
        'nbformat_minor': 5,
    }


def _strip_leading_imports(source: str, patterns: tuple[str, ...]) -> str:
    kept = [
        line
        for line in source.splitlines()
        if not any(re.match(pattern, line.strip()) for pattern in patterns)
    ]
    return '\n'.join(kept).strip()


def build_train_notebook() -> dict:
    cells: list[dict] = []

    def md(text: str) -> None:
        cells.append(_md_cell(f'md-{len(cells)}', text))

    def code(tag: str, text: str) -> None:
        cells.append(_code_cell(tag, text))

    md('''
    # 07 — Train Gradient Boosting (HistGBM / LightGBM) từ rollout `pid_water`

    **Mục tiêu (Người 2 — nhánh `feat/tree-boosting`):**
    - **Vòng 2 (mặc định):** Giữ nguyên bộ **20 kịch bản train của Quang** (`exp-quang-collect-rollouts`, 0 leakage), **18 feature (`zone-v1`)**, chia thời gian **80/20 (purge 288)** và bộ đánh giá **10 kịch bản holdout (`buildings 7, 8 × 8.640 bước, seed 42`)** — chỉ thay `RidgeModel` bằng **Gradient Boosted Trees** (`HistGradientBoostingRegressor` mặc định, hoặc đổi `MODEL_BACKEND = 'lightgbm'`).
    - **Vòng 3 (Feature Ablation cùng AHU):** Đổi đúng 1 dòng `FEATURE_VERSION = 'zone-v2-ahu'` (thêm 3 feature ngữ cảnh cùng AHU: `ahu_max_below_heating`, `ahu_max_above_cooling`, `ahu_mean_error`) và đặt `EXPERIMENT_ID` mới (vd `hgb-zone-v2-ahu`).

    **Hướng dẫn chạy 2 pha trên Kaggle:**
    1. **Pha A — Train-only (~3–6 phút, kiểm tra nhanh):**
       - Chọn `Accelerator: None (CPU)`, **`Internet: Off`**.
       - **Add Input → Notebook Output**: dán URL `https://www.kaggle.com/code/soraking2k6/exp-quang-collect-rollouts` (chỉ gắn 1 nguồn dữ liệu train).
       - Giữ `RUN_SIMULATOR_VALIDATION = False`, `INSTALL_DEPENDENCIES = False` → bấm **Run All** (hoặc **Save Version → Save & Run All**).
    2. **Pha B — Validation vòng kín 10 kịch bản holdout (~2,5–3 giờ chạy nền):**
       - Bật **`Internet: On`**, gắn thêm Dataset **`smart-buildings-source-56de23f`**.
       - Đổi 3 dòng ở cell cấu hình: `EXPERIMENT_ID = 'hgb-zone-v1-val10'`, `RUN_SIMULATOR_VALIDATION = True`, `INSTALL_DEPENDENCIES = True`.
       - Bấm **Save Version → Save & Run All** (đóng tab đi làm việc khác được khi đã thấy trạng thái `Running`).
    ''')

    code('parameters', r'''
    import hashlib
    import importlib.metadata as package_metadata
    import json
    import os
    from pathlib import Path, PurePosixPath
    import platform
    import shutil
    import stat
    import subprocess
    import sys
    import tempfile
    import time
    import tomllib
    import zipfile
    import numpy as np

    INPUT_ROOT = Path('/kaggle/input')
    WORK_ROOT = Path('/kaggle/working')
    DATASET_INPUT = None  # None: tự tìm collected_train hoặc collection_manifest.json trong /kaggle/input
    EXPECTED_SOURCE_COMMIT = '56de23fcbaa20c066c1687a8954694f1ddead1b7'
    EXPECTED_EPISODE_STEPS = 8640

    # === Cấu hình thí nghiệm (đổi EXPERIMENT_ID cho mỗi lần chạy mới) ===
    EXPERIMENT_ID = 'hgb-zone-v1'
    FEATURE_VERSION = 'zone-v1'   # 'zone-v1' (18 feat giống Ridge v2) | 'zone-v2-ahu' (21 feat thêm ngữ cảnh AHU)
    MODEL_BACKEND = 'hist_gbm'    # 'hist_gbm' (scikit-learn) | 'lightgbm'
    TRAIN_FRACTION = 0.8
    PURGE_STEPS = 288             # Bỏ 1 ngày trước mốc chia thời gian; không chia ngẫu nhiên các zone
    STEP_STRIDE = 1

    # === Siêu tham số Boosting (tối ưu cho ~8.5M dòng trên CPU Kaggle) ===
    MAX_ITER = 200
    LEARNING_RATE = 0.05
    MAX_LEAF_NODES = 31
    MAX_DEPTH = 8
    MIN_SAMPLES_LEAF = 100
    L2_REGULARIZATION = 1.0
    MAX_BINS = 255
    RANDOM_STATE = 42

    # === Pha B: Validation vòng kín trong simulator ===
    RUN_SIMULATOR_VALIDATION = False
    SOURCE_INPUT = None           # Tự tìm smart-buildings-source-56de23f trong /kaggle/input
    INSTALL_DEPENDENCIES = False  # Chỉ bật True khi RUN_SIMULATOR_VALIDATION = True (kèm Internet: On)
    RUNTIME_PYTHON = None
    RUNTIME_ROOT = Path(tempfile.gettempdir()) / 'smart-buildings-py312-56de23f'
    HOLDOUT_2_PAIRS = [('building_train_7', 'fairbanks_7'), ('building_train_8', 'phoenix_4')]
    HOLDOUT_10_PAIRS = [
        ('building_train_7', 'atlanta_8'), ('building_train_7', 'denver_5'),
        ('building_train_7', 'fairbanks_7'), ('building_train_7', 'phoenix_3'),
        ('building_train_7', 'singapore_6'),
        ('building_train_8', 'atlanta_1'), ('building_train_8', 'denver_6'),
        ('building_train_8', 'fairbanks_8'), ('building_train_8', 'phoenix_4'),
        ('building_train_8', 'singapore_7'),
    ]
    VALIDATION_PAIRS = HOLDOUT_10_PAIRS  # Đổi thành HOLDOUT_2_PAIRS nếu muốn kiểm tra nhanh 2 kịch bản
    VALIDATION_STEPS = 8640
    SIMULATION_SEED = 42

    if not EXPERIMENT_ID or Path(EXPERIMENT_ID).name != EXPERIMENT_ID or EXPERIMENT_ID in {'.', '..'}:
        raise ValueError('EXPERIMENT_ID must be one folder name')
    OUTPUT_DIR = WORK_ROOT / EXPERIMENT_ID
    print('Kernel:', platform.python_version(), 'NumPy:', np.__version__)
    print('Experiment:', EXPERIMENT_ID, '| Backend:', MODEL_BACKEND, '| Features:', FEATURE_VERSION)
    ''')

    md('''
    ## 1. Mã feature/model Boosting thuần NumPy và bộ đọc dataset

    Toàn bộ cây quyết định sau khi train sẽ được biên dịch sang mảng phẳng thuần NumPy (`zone_boosting.npz`, `allow_pickle=False`).
    Nhờ đó, model nạp chạy ở **Python 3.12** (simulator validation) và **Kaggle `Internet: Off`** (`08_submission_boosting.ipynb`) không bao giờ bị lỗi lệch phiên bản `pickle`/`scikit-learn`.
    ''')

    for tag, variable, path, namespace in [
        ('policy-core', 'POLICY_SOURCE', 'smart_buildings/learning/zone_boosting.py', 'policy_api'),
        ('dataset-core', 'DATASET_SOURCE', 'smart_buildings/learning/rollout_dataset.py', 'dataset_api'),
    ]:
        source = (ROOT / path).read_text(encoding='utf-8')
        if "'''" in source:
            raise ValueError(f'Embedded source {path} contains triple single quotes')
        code(
            tag,
            variable
            + " = r'''\n"
            + source
            + "\n'''\n"
            + f"{namespace} = {{'__name__': '{namespace}', '__file__': str(OUTPUT_DIR / '{Path(path).name}')}}\n"
            + f"exec(compile({variable}, '{path}', 'exec'), {namespace})",
        )

    code('load-data', r'''
    DATASET_ROOT = dataset_api['find_collection'](INPUT_ROOT, DATASET_INPUT)
    manifest, episodes = dataset_api['load_collection'](
        DATASET_ROOT, EXPECTED_EPISODE_STEPS, EXPECTED_SOURCE_COMMIT)
    Encoder = policy_api['ZoneBoostingFeatureEncoder']
    BoostingModel = policy_api['BoostingModel']
    fit_boosting_model = policy_api['fit_boosting_model']
    FEATURE_NAMES = policy_api['FEATURE_SETS'][FEATURE_VERSION]
    TARGET_FIELDS = policy_api['TARGET_FIELDS']
    print('Dataset:', DATASET_ROOT)
    print('Dataset format:', manifest.get('format', 'collection_manifest'), '| Episodes:', len(episodes))
    print('Source commit:', manifest['source_commit'])
    if manifest.get('collector_evaluate_sha256'):
        print('Collector evaluate.py SHA-256:', manifest['collector_evaluate_sha256'])
    for episode in episodes:
        print(episode['entry']['building'], episode['entry']['weather'],
              'steps:', len(episode['observations']), 'occupancy_max:', episode['occupancy_max'])
    print(f'Feature schema ({FEATURE_VERSION}, {len(FEATURE_NAMES)} features):', list(FEATURE_NAMES))
    ''')

    md('''
    ## 2. Tạo mẫu theo zone và chia theo thời gian (80/20, purge 288 bước)

    Giữ y hệt cách chia thời gian và chặn rò rỉ building 7/8 như notebook `03` (Ridge v2) để so sánh trực tiếp công bằng.
    Lưu `X_train`/`Y_train` ở dạng `float32` giúp giảm một nửa RAM (~612 MB cho 8,51 triệu dòng) và tăng tốc huấn luyện Boosting trên CPU.
    ''')

    code('make-split', r'''
    fit_x, fit_y, val_x, val_y, split_report = [], [], [], [], []
    for episode in episodes:
        encoder = Encoder(episode['metadata']['building_metadata'], feature_version=FEATURE_VERSION)
        features = encoder.transform(episode['observations'])
        targets = episode['continuous_actions'][:, encoder.action_indices]
        train_steps, valid_steps = dataset_api['temporal_indices'](
            len(features), TRAIN_FRACTION, PURGE_STEPS, STEP_STRIDE)
        fit_x.append(features[train_steps].reshape(-1, len(FEATURE_NAMES)).astype(np.float32))
        fit_y.append(targets[train_steps].reshape(-1, 2).astype(np.float32))
        val_x.append(features[valid_steps].reshape(-1, len(FEATURE_NAMES)).astype(np.float32))
        val_y.append(targets[valid_steps].reshape(-1, 2).astype(np.float32))
        split_report.append({
            **episode['entry'],
            'zones': len(encoder.zones),
            'fit_step_first': int(train_steps[0]),
            'fit_step_last': int(train_steps[-1]),
            'validation_step_first': int(valid_steps[0]),
            'validation_step_last': int(valid_steps[-1]),
            'fit_timesteps': len(train_steps),
            'validation_timesteps': len(valid_steps),
            'occupancy_max': episode['occupancy_max'],
            'file_hashes': episode['file_hashes'],
        })
    X_train = np.concatenate(fit_x, axis=0)
    Y_train = np.concatenate(fit_y, axis=0)
    X_valid = np.concatenate(val_x, axis=0)
    Y_valid = np.concatenate(val_y, axis=0)
    del fit_x, fit_y, val_x, val_y, features, targets, episodes
    print('Fit X/y:', X_train.shape, X_train.dtype, Y_train.shape, Y_train.dtype)
    print('Temporal validation X/y:', X_valid.shape, Y_valid.shape)
    print('Fit action range:', Y_train.min(axis=0), Y_train.max(axis=0))
    ''')

    md('''
    ## 3. Huấn luyện Boosting (2 model riêng cho `damper` và `reheat`) & kiểm tra độ khớp thuần NumPy

    Sau khi fit, code tự động biên dịch toàn bộ cây sang `BoostingModel` thuần NumPy và kiểm tra độ lệch tối đa so với thư viện gốc (`compiled_max_abs_diff < 1e-4`).
    Lưu ý: MAE/MSE bắt chước offline càng nhỏ càng tốt nhưng **chưa phải score điều khiển vòng kín** trên buildings 7/8.
    ''')

    code('fit-model', r'''
    def action_metrics(truth, prediction):
        difference = np.asarray(prediction, dtype=np.float64) - np.asarray(truth, dtype=np.float64)
        return {
            'mae': float(np.abs(difference).mean()),
            'mse': float(np.square(difference).mean()),
            'per_target': {
                field: {
                    'mae': float(np.abs(difference[:, i]).mean()),
                    'mse': float(np.square(difference[:, i]).mean()),
                }
                for i, field in enumerate(TARGET_FIELDS)
            },
        }

    t0 = time.perf_counter()
    model, fit_info = fit_boosting_model(
        X_train,
        Y_train,
        feature_version=FEATURE_VERSION,
        backend=MODEL_BACKEND,
        max_iter=MAX_ITER,
        learning_rate=LEARNING_RATE,
        max_leaf_nodes=MAX_LEAF_NODES,
        max_depth=MAX_DEPTH,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        l2_regularization=L2_REGULARIZATION,
        max_bins=MAX_BINS,
        random_state=RANDOM_STATE,
        check_x=X_valid,
    )
    fit_seconds = time.perf_counter() - t0
    print(f'Fit + NumPy compile done in {fit_seconds:.1f}s | compiled_max_abs_diff={fit_info["compiled_max_abs_diff"]:.3e}')

    t_eval = time.perf_counter()
    train_prediction = model.predict(X_train)
    validation_prediction = model.predict(X_valid)
    eval_seconds = time.perf_counter() - t_eval
    print(f'Pure-NumPy batch predict (train + valid) done in {eval_seconds:.1f}s')

    metrics = {
        'boosting_fit': action_metrics(Y_train, train_prediction),
        'boosting_temporal_validation': action_metrics(Y_valid, validation_prediction),
        'train_mean_temporal_validation': action_metrics(
            Y_valid, np.broadcast_to(Y_train.mean(axis=0), Y_valid.shape)
        ),
    }
    print(json.dumps(metrics, indent=2))
    print('Top feature split counts:')
    for target_name, counts in fit_info['split_counts'].items():
        top = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)[:8]
        print(f'  {target_name}:', top)
    del train_prediction
    ''')

    md('''
    ## 4. Export và xác minh nạp lại artifact (`zone_boosting.npz`)

    Lưu 5 file vào `/kaggle/working/<EXPERIMENT_ID>/`:
    - `zone_boosting.npz`: toàn bộ cây quyết định thuần NumPy (`allow_pickle=False`).
    - `learned_zone_boosting_policy.py`: mã feature encoder + controller.
    - `validate_boosting_policy.py`: runner chạy simulator validation 10 kịch bản.
    - `feature_schema.json` và `training_report.json`: đầy đủ mã SHA-256, cấu hình và metric.
    ''')

    runner = (ROOT / 'scripts/validate_boosting_policy.py').read_text(encoding='utf-8')
    if "'''" in runner:
        raise ValueError('Embedded validation runner contains triple single quotes')
    code('validation-source', "VALIDATION_SOURCE = r'''\n" + runner + "\n'''")

    code('export-model', r'''
    if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
        raise ValueError('Experiment output already exists; choose a new EXPERIMENT_ID')
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model_file = OUTPUT_DIR / 'zone_boosting.npz'
    model.save(model_file)
    restored = BoostingModel.load(model_file)
    np.testing.assert_array_equal(restored.predict(X_valid[:65536]), validation_prediction[:65536])
    (OUTPUT_DIR / 'learned_zone_boosting_policy.py').write_text(POLICY_SOURCE, encoding='utf-8', newline='\n')
    (OUTPUT_DIR / 'validate_boosting_policy.py').write_text(VALIDATION_SOURCE, encoding='utf-8', newline='\n')

    schema = {
        'version': FEATURE_VERSION,
        'features': list(FEATURE_NAMES),
        'targets': list(TARGET_FIELDS),
        'unit_notes': 'Temperatures in Celsius; gaps/AHU errors in kelvin; other signals from pre-action observation.',
        'plant_controller': 'pid_water',
        'learned_scope': 'zone_damper_and_reheat',
        'action_bounds': [-1, 1],
    }
    (OUTPUT_DIR / 'feature_schema.json').write_text(json.dumps(schema, indent=2), encoding='utf-8')

    manifest_file = DATASET_ROOT / 'collection_manifest.json'
    collection_manifest_sha256 = dataset_api['sha256'](manifest_file) if manifest_file.is_file() else None
    artifact_hashes = {
        name: dataset_api['sha256'](OUTPUT_DIR / name)
        for name in (
            'zone_boosting.npz',
            'learned_zone_boosting_policy.py',
            'validate_boosting_policy.py',
            'feature_schema.json',
        )
    }
    training_report = {
        'schema_version': 1,
        'experiment_id': EXPERIMENT_ID,
        'model': f'numpy_boosted_trees_{MODEL_BACKEND}',
        'dataset_format': manifest.get('format', 'collection_manifest'),
        'dataset_root': str(DATASET_ROOT),
        'source_commit': manifest['source_commit'],
        'source_manifest_sha256': manifest['source_manifest_sha256'],
        'collector_evaluate_sha256': manifest.get('collector_evaluate_sha256'),
        'collection_manifest_sha256': collection_manifest_sha256,
        'dataset_version': manifest['dataset_version'],
        'feature_schema': schema,
        'configuration': {
            'backend': MODEL_BACKEND,
            'feature_version': FEATURE_VERSION,
            'max_iter': MAX_ITER,
            'learning_rate': LEARNING_RATE,
            'max_leaf_nodes': MAX_LEAF_NODES,
            'max_depth': MAX_DEPTH,
            'min_samples_leaf': MIN_SAMPLES_LEAF,
            'l2_regularization': L2_REGULARIZATION,
            'max_bins': MAX_BINS,
            'random_state': RANDOM_STATE,
            'train_fraction': TRAIN_FRACTION,
            'purge_steps': PURGE_STEPS,
            'step_stride': STEP_STRIDE,
            'refit_on_validation': False,
        },
        'fit_rows': int(len(X_train)),
        'temporal_validation_rows': int(len(X_valid)),
        'fit_seconds': round(fit_seconds, 2),
        'model_summary': fit_info,
        'split': split_report,
        'metrics': metrics,
        'controller_validation': {'status': 'not_run'},
        'training_environment': {
            'python': platform.python_version(),
            'numpy': np.__version__,
            'model_size_kb': round(model_file.stat().st_size / 1024.0, 2),
        },
        'collector_environment': manifest['environment'],
        'artifact_hashes': artifact_hashes,
        'dataset_reader_sha256': hashlib.sha256(DATASET_SOURCE.encode()).hexdigest(),
        'note': 'Temporal imitation metrics are not closed-loop validation or leaderboard results.',
    }
    (OUTPUT_DIR / 'training_report.json').write_text(
        json.dumps(training_report, indent=2) + '\n', encoding='utf-8'
    )
    print('Model reload: identical predictions')
    print('Model size (KB):', training_report['training_environment']['model_size_kb'])
    print('Model SHA-256:', artifact_hashes['zone_boosting.npz'])
    print('Saved:', OUTPUT_DIR)
    ''')

    md('''
    ## 5. Pha B — Validation vòng kín trong simulator (10 kịch bản holdout)

    Mặc định `RUN_SIMULATOR_VALIDATION = False` để chạy Pha A nhanh. Khi chạy Pha B:
    - Bật **Internet: On**, gắn thêm Dataset `smart-buildings-source-56de23f`.
    - Đặt `RUN_SIMULATOR_VALIDATION = True`, `INSTALL_DEPENDENCIES = True`, đổi `EXPERIMENT_ID` mới.
    - So sánh trực tiếp `boosting_zone` vs `pid_water` trên đúng 10 kịch bản holdout (`buildings 7, 8 × 8.640 bước, seed 42`) để đối chiếu với mốc **Ridge v2 (`0.04505`)**.
    ''')

    collection = json.loads((ROOT / 'notebooks/shared/02_collect.ipynb').read_text(encoding='utf-8'))
    for tag in ('source-helpers', 'runtime-helpers'):
        cell = next(c for c in collection['cells'] if tag in c.get('metadata', {}).get('tags', []))
        code('validation-' + tag, ''.join(cell['source']))

    code('simulator-validation', r'''
    if RUN_SIMULATOR_VALIDATION:
        if SOURCE_INPUT is None:
            candidates = [
                p.parent
                for p in INPUT_ROOT.rglob('source_manifest.json')
                if (p.parent / 'smart_buildings/evaluate.py').is_file()
                and (p.parent / 'pyproject.toml').is_file()
            ]
            if len(candidates) == 1:
                SOURCE_INPUT = candidates[0]
        source = find_source(INPUT_ROOT, SOURCE_INPUT)
        PROJECT_DIR = WORK_ROOT / ('smart-buildings-' + EXPECTED_SOURCE_COMMIT[:7])
        prepare_project(source, PROJECT_DIR, EXPECTED_SOURCE_COMMIT)
        RUN_PYTHON, RUN_ENV, RUNTIME_INFO = prepare_runtime(
            PROJECT_DIR, RUNTIME_ROOT, INSTALL_DEPENDENCIES, RUNTIME_PYTHON
        )
        command = [
            RUN_PYTHON,
            str(OUTPUT_DIR / 'validate_boosting_policy.py'),
            '--source-root', str(PROJECT_DIR),
            '--model-dir', str(OUTPUT_DIR),
            '--output', str(OUTPUT_DIR / 'simulator_validation'),
            '--steps', str(VALIDATION_STEPS),
            '--seed', str(SIMULATION_SEED),
            '--pairs', json.dumps(VALIDATION_PAIRS),
        ]
        print('Simulator validation started; inspect logs after the process completes.', flush=True)
        completed = subprocess.run(command, cwd=PROJECT_DIR, env=RUN_ENV, capture_output=True, text=True)
        (OUTPUT_DIR / 'simulator_stdout.log').write_text(completed.stdout, encoding='utf-8')
        (OUTPUT_DIR / 'simulator_stderr.log').write_text(completed.stderr, encoding='utf-8')
        if completed.returncode:
            raise RuntimeError(completed.stderr[-6000:] + '\n' + completed.stdout[-2000:])
        validation = json.loads(
            (OUTPUT_DIR / 'simulator_validation/validation_report.json').read_text(encoding='utf-8')
        )
        validation['environment'] = RUNTIME_INFO
        training_report['controller_validation'] = validation
        (OUTPUT_DIR / 'training_report.json').write_text(
            json.dumps(training_report, indent=2) + '\n', encoding='utf-8'
        )
        print(json.dumps(validation, indent=2))
    else:
        print('Controller validation: NOT RUN. Saved metrics only measure action imitation.')
    ''')

    return _notebook(cells)


def build_submission_policy_source() -> str:
    pid_src = (ROOT / 'smart_buildings/baselines/pid.py').read_text(encoding='utf-8')
    pid_plus_src = (ROOT / 'smart_buildings/baselines/pid_plus.py').read_text(encoding='utf-8')
    zone_src = (ROOT / 'smart_buildings/learning/zone_boosting.py').read_text(encoding='utf-8')
    if TRAIN_HELPER_MARKER not in zone_src:
        raise ValueError('Missing trainer split marker in zone_boosting.py')
    zone_inference_src = zone_src.split(TRAIN_HELPER_MARKER, 1)[0].strip()

    pid_body = _strip_leading_imports(
        pid_src,
        (r'^import re$', r'^from typing import Any$', r'^import numpy as np$'),
    )
    pid_plus_body = _strip_leading_imports(
        pid_plus_src,
        (
            r'^from typing import Any$',
            r'^import numpy as np$',
            r'^from smart_buildings\.baselines\.pid import PIDPolicy$',
        ),
    )
    zone_body = _strip_leading_imports(
        zone_inference_src,
        (
            r'^from __future__ import annotations$',
            r'^from pathlib import Path$',
            r'^from typing import Any$',
            r'^import numpy as np$',
            r'^from smart_buildings\.baselines\.pid_plus import PIDWaterResetPolicy$',
        ),
    )
    zone_body = re.sub(
        r'^[ \t]+from smart_buildings\.baselines\.pid_plus import PIDWaterResetPolicy\r?\n',
        '',
        zone_body,
        flags=re.MULTILINE,
    )

    header = '''"""Standalone Kaggle submission policy for Smart Buildings 2026 (Pure-NumPy Boosted Trees).

Auto-generated by `scripts/build_boosting_notebooks.py` from:
- `smart_buildings/baselines/pid.py`
- `smart_buildings/baselines/pid_plus.py`
- `smart_buildings/learning/zone_boosting.py` (inference-only portion)

Zero external dependencies beyond NumPy and the Python standard library.
Works with Kaggle Internet = Off on any Python 3.x runtime.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import re
from typing import Any

import numpy as np

# Leave MODEL_PATH = None to auto-discover `zone_boosting.npz` under /kaggle/input.
# Set EXPECTED_MODEL_SHA256 to the `model_sha256` from validation_report.json to pin a version.
MODEL_PATH: str | Path | None = None
EXPECTED_MODEL_SHA256: str | None = None
INPUT_ROOT = Path('/kaggle/input')
'''

    footer = '''

def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def find_model_file(
    explicit_path: str | Path | None = None,
    input_root: str | Path = INPUT_ROOT,
    expected_sha256: str | None = EXPECTED_MODEL_SHA256,
) -> Path:
    """Locate `zone_boosting.npz` from an explicit path or under `/kaggle/input`."""
    if explicit_path is not None:
        candidate = Path(explicit_path)
        if not candidate.is_file():
            raise FileNotFoundError(f'MODEL_PATH not found: {candidate}')
        if expected_sha256 and _sha256_file(candidate) != expected_sha256:
            raise ValueError(f'Model SHA-256 mismatch for {candidate}')
        return candidate

    root = Path(input_root)
    candidates = sorted(root.rglob('zone_boosting.npz')) if root.exists() else []
    if expected_sha256:
        matched = [p for p in candidates if _sha256_file(p) == expected_sha256]
        if matched:
            return matched[0]
        raise FileNotFoundError(
            f'No zone_boosting.npz matching SHA-256 {expected_sha256} under {root}. '
            f'Found candidates: {[str(p) for p in candidates]}'
        )

    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise FileNotFoundError(
            f'Could not find zone_boosting.npz under {root}. '
            'Attach Output of notebook 07 (`07_train_boosting`) via Add Input or set MODEL_PATH.'
        )
    raise ValueError(
        f'Found multiple zone_boosting.npz files: {[str(p) for p in candidates]}. '
        'Set MODEL_PATH or EXPECTED_MODEL_SHA256 explicitly.'
    )


def clip_action_to_spec(action: dict[str, np.ndarray], action_spec: Any) -> dict[str, np.ndarray]:
    """Clip continuous and discrete actions into `action_spec` bounds when provided."""
    continuous = np.asarray(action['continuous_action'], dtype=np.float32)
    discrete = np.asarray(action['discrete_action'], dtype=np.int32)
    if action_spec is not None:
        try:
            cont_spec = action_spec['continuous_action']
            disc_spec = action_spec['discrete_action']
            continuous = np.clip(continuous, cont_spec.low, cont_spec.high).astype(np.float32)
            discrete = np.clip(discrete, disc_spec.low, disc_spec.high).astype(np.int32)
        except (KeyError, TypeError, AttributeError):
            pass
    return {
        'continuous_action': continuous,
        'discrete_action': discrete,
    }


class StandaloneBoostingPolicy(LearnedZoneBoostingPolicy):
    """Drop-in hybrid policy backed by pure-NumPy `zone_boosting.npz` + `pid_water` plant logic."""

    name = 'boosting_zone_submission'

    def __init__(
        self,
        building_meta_data: dict[str, Any],
        action_spec: Any = None,
        model_path: str | Path | None = None,
        expected_sha256: str | None = EXPECTED_MODEL_SHA256,
    ) -> None:
        resolved_model = find_model_file(
            explicit_path=model_path if model_path is not None else MODEL_PATH,
            expected_sha256=expected_sha256,
        )
        self.model_path = resolved_model
        super().__init__(
            building_meta_data=building_meta_data,
            action_spec=action_spec,
            model_path=resolved_model,
        )
        self._action_spec = action_spec

    def get_action(self, obs: Any) -> dict[str, np.ndarray]:
        action = super().get_action(np.asarray(obs, dtype=np.float32))
        return clip_action_to_spec(action, self._action_spec)
'''

    return (
        header
        + '\n# === 1. Baseline plant controller (pid.py) ===\n\n'
        + pid_body
        + '\n\n# === 2. Extended plant controller (pid_plus.py) ===\n\n'
        + pid_plus_body
        + '\n\n# === 3. Zone feature encoder, pure-NumPy Boosting forest & hybrid policy (zone_boosting.py) ===\n\n'
        + zone_body
        + footer
    )


def build_submission_notebook() -> dict:
    policy_source = build_submission_policy_source()
    server_cell = '''"""Kaggle inference server runner using StandaloneBoostingPolicy."""

import sys
sys.path.append('/kaggle/input/competitions/neurips-2026-smart-buildings/kaggle_evaluation')

import numpy as np
from kaggle_evaluation import smart_buildings_inference_server

COMPETITION_DATA_FOLDER = '/kaggle/input/competitions/neurips-2026-smart-buildings/'


class TransferPolicy(smart_buildings_inference_server.Policy):
    """Pure-NumPy Boosted Tree zone controller (damper/reheat) + pid_water plant controller."""

    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        self._controller = StandaloneBoostingPolicy(
            building_meta_data=building_meta_data,
            action_spec=action_spec,
        )
        zone_count = len(building_meta_data.get('zone_temp_indices', self._controller.encoder.zones))
        print(
            f'Loaded {self._controller.model_path} | '
            f'backend={self._controller.model.backend} | '
            f'feature_version={self._controller.model.feature_version} | '
            f'Controlling a building with {zone_count} zones',
            flush=True,
        )

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        return self._controller.get_action(obs)


smart_buildings_inference_server.SmartBuildingsInferenceServer(TransferPolicy).run(
    competition_data_folder=COMPETITION_DATA_FOLDER,
)
'''

    cells = [
        _md_cell(
            'md-0',
            '# 08 — Pure-NumPy Boosting Submission (Smart Buildings 2026)\n\n'
            '- **Input cần gắn trên Kaggle:**\n'
            '  1. Competition dataset `neurips-2026-smart-buildings` (mặc định có sẵn).\n'
            '  2. Output của notebook **`07_train_boosting`** chứa `zone_boosting.npz` (gỡ các output model cũ).\n'
            '- **Cấu hình bắt buộc:** `Accelerator: None (CPU)`, **`Internet: Off`**.\n'
            '- **Khóa phiên bản (khuyến nghị):** Dán `model_sha256` từ `validation_report.json` vào `EXPECTED_MODEL_SHA256`.\n'
            '- **Kiểm tra trước khi nộp:** `Run All` hoàn tất 8.641 bước không lỗi, in `Loaded /kaggle/input/.../zone_boosting.npz`, rồi **Save Version → Save & Run All → Submit**.',
        ),
        _code_cell('submission-policy', policy_source),
        _code_cell('inference-server', server_cell),
    ]
    return _notebook(cells)


def main() -> None:
    TRAIN_NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    train_nb = build_train_notebook()
    sub_nb = build_submission_notebook()
    TRAIN_NOTEBOOK_PATH.write_text(
        json.dumps(train_nb, indent=1, ensure_ascii=False) + '\n',
        encoding='utf-8',
        newline='\n',
    )
    SUBMISSION_NOTEBOOK_PATH.write_text(
        json.dumps(sub_nb, indent=1, ensure_ascii=False) + '\n',
        encoding='utf-8',
        newline='\n',
    )
    print(f'Wrote {TRAIN_NOTEBOOK_PATH.name}: {len(train_nb["cells"])} cells')
    print(f'Wrote {SUBMISSION_NOTEBOOK_PATH.name}: {len(sub_nb["cells"])} cells')


if __name__ == '__main__':
    main()
