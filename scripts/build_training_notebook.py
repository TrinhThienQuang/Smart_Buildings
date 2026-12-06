"""Generate standalone notebook03, embedding the same modules exercised by tests."""
import json
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parents[1]


def build_notebook():
    cells = []

    def md(text):
        cells.append({'cell_type': 'markdown', 'id': f'md-{len(cells)}', 'metadata': {},
                      'source': dedent(text).strip().splitlines(keepends=True)})

    def code(tag, text):
        cells.append({'cell_type': 'code', 'id': tag, 'metadata': {'tags': [tag]},
                      'execution_count': None, 'outputs': [],
                      'source': dedent(text).strip().splitlines(keepends=True)})

    md('''
    # 03 — Train baseline ML từ rollout pid_water

    **Input:** Hỗ trợ cả 2 định dạng rollout train (chỉ nhận buildings `1, 2, 4, 5`; từ chối buildings `7, 8`):
    - Output của notebook `02_collect` có `collection_manifest.json` (vd `rollouts-v1-full`), **hoặc**
    - Thư mục rollout trực tiếp từ `evaluate.py --save-rollouts` (vd `exp-quang-collect-rollouts/collected_train` gồm 20 kịch bản train).

    **Output:** model Ridge, scaler, schema, controller và báo cáo thí nghiệm.

    1. Import notebook này vào Kaggle, chọn **CPU**.
    2. **Add Input → Notebook Output**: gắn đúng một nguồn dữ liệu train (`exp-quang-collect-rollouts` hoặc `02_collect`). Nếu gắn nhiều dataset cùng lúc, đặt rõ `DATASET_INPUT`.
    3. Giữ `RUN_SIMULATOR_VALIDATION = False` để train nhanh bằng NumPy sẵn trong kernel (**Internet: Off**).
    4. Mỗi thí nghiệm dùng `EXPERIMENT_ID` mới (vd `ridge-zone-v2-val10`); lưu bằng **Save Version → Save & Run All**.
    5. Khi bật `RUN_SIMULATOR_VALIDATION = True`: bật **Internet: On**, `INSTALL_DEPENDENCIES = True`, và gắn thêm Dataset source `smart-buildings-source-56de23f.zip` (nếu dữ liệu train là `collected_train` không kèm sẵn source). Đây chưa phải notebook submission.

    Baseline học **damper và reheat theo zone**. AHU, pump và các action rời rạc
    tiếp tục do `pid_water` điều khiển. Model này là controller kết hợp.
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
    import tomllib
    import zipfile
    import numpy as np

    INPUT_ROOT = Path('/kaggle/input')
    WORK_ROOT = Path('/kaggle/working')
    DATASET_INPUT = None  # None: tự tìm; hoặc chỉ định Path('/kaggle/input/.../collected_train')
    EXPECTED_SOURCE_COMMIT = '56de23fcbaa20c066c1687a8954694f1ddead1b7'
    EXPECTED_EPISODE_STEPS = 8640
    EXPECTED_POLICY_KEY = 'pid_water'  # 'pid_water' (rollout cũ) | 'adaptive_teacher' (exp-quang-adaptive-rollouts)
    EXPERIMENT_ID = 'ridge-zone-v3a'
    FEATURE_VERSION = 'zone-v2'  # 'zone-v1' (18 feat) hoặc 'zone-v2' (25 feat)
    TRAIN_FRACTION = 0.8
    PURGE_STEPS = 288  # Bỏ 1 ngày trước đoạn validation; không chia ngẫu nhiên các zone
    STEP_STRIDE = 1
    RIDGE_ALPHA = 1.0
    REWARD_WEIGHT_MODE = 'none'  # 'none' (loss thường) | 'exp' | 'inv' (Reward-Weighted Ridge)
    REWARD_WEIGHT_STRENGTH = 3.0
    REWARD_WEIGHT_MIN = 0.05

    RUN_SIMULATOR_VALIDATION = False
    SOURCE_INPUT = None  # Tự tìm source ZIP / source_manifest.json trong /kaggle/input
    INSTALL_DEPENDENCIES = False  # Chỉ dùng khi bật simulator validation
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
    ''')
    md('''
    ## 1. Mã feature/model và bộ đọc dataset

    Các module được nhúng ngay trong notebook để chỉ cần upload một file ipynb.
    `POLICY_SOURCE` là nguồn duy nhất cho cả feature train và controller export;
    sửa feature tại đây thì phải cập nhật `FEATURE_NAMES`/`FEATURE_VERSION` tương ứng.
    Không dùng building ID, weather ID, zone ID hoặc reward làm feature.
    ''')
    for tag, variable, path, namespace in [
        ('policy-core', 'POLICY_SOURCE', 'smart_buildings/learning/zone_baseline.py', 'policy_api'),
        ('dataset-core', 'DATASET_SOURCE', 'smart_buildings/learning/rollout_dataset.py', 'dataset_api'),
    ]:
        source = (ROOT / path).read_text(encoding='utf-8')
        code(tag, variable + " = r'''\n" + source + "\n'''\n" +
             f"{namespace} = {{'__name__': '{namespace}', '__file__': str(OUTPUT_DIR / '{Path(path).name}')}}\n" +
             f"exec(compile({variable}, '{path}', 'exec'), {namespace})")
    code('load-data', r'''
    DATASET_ROOT = dataset_api['find_collection'](
        INPUT_ROOT, DATASET_INPUT, expected_policy=EXPECTED_POLICY_KEY)
    manifest, episodes = dataset_api['load_collection'](
        DATASET_ROOT, EXPECTED_EPISODE_STEPS, EXPECTED_SOURCE_COMMIT,
        expected_policy=EXPECTED_POLICY_KEY)
    Encoder, RidgeModel = policy_api['ZoneFeatureEncoder'], policy_api['RidgeModel']
    FEATURE_SCHEMAS, TARGET_FIELDS = policy_api['FEATURE_SCHEMAS'], policy_api['TARGET_FIELDS']
    compute_reward_weights = policy_api['compute_reward_weights']
    if FEATURE_VERSION not in FEATURE_SCHEMAS:
        raise ValueError(f'Unsupported FEATURE_VERSION: {FEATURE_VERSION!r}')
    FEATURE_NAMES = FEATURE_SCHEMAS[FEATURE_VERSION]
    print('Dataset:', DATASET_ROOT)
    print('Dataset format:', manifest.get('format', 'collection_manifest'), '| Episodes:', len(episodes))
    print('Source commit:', manifest['source_commit'])
    if manifest.get('collector_evaluate_sha256'):
        print('Collector evaluate.py SHA-256:', manifest['collector_evaluate_sha256'])
    for episode in episodes:
        print(episode['entry']['building'], episode['entry']['weather'],
              'steps:', len(episode['observations']), 'occupancy_max:', episode['occupancy_max'])
    print(f'Feature schema ({FEATURE_VERSION}, {len(FEATURE_NAMES)} cols):', list(FEATURE_NAMES))
    print(f'Reward weighting: mode={REWARD_WEIGHT_MODE!r}, strength={REWARD_WEIGHT_STRENGTH}, min={REWARD_WEIGHT_MIN}')
    ''')
    md('''
    ## 2. Tạo mẫu theo zone và chia theo thời gian

    Mỗi dòng học là **một zone tại một timestep**; nhãn là action trước actuator floors,
    không lấy damper/reheat hiện tại trong observation làm nhãn. Hai giá trị hiện tại
    chỉ là feature của trạng thái trước khi controller ra quyết định.

    80% đầu mỗi episode dành cho fit, bỏ 288 bước trước mốc chia, 20% cuối kiểm tra
    bắt chước. Tất cả zone ở cùng timestep thuộc cùng một phần. Scaler chỉ fit trên
    phần train. Đây là kiểm tra thời gian trong các building train, **chưa phải**
    đánh giá khả năng điều khiển trên building 7/8. Bản đầu không refit bằng đoạn
    validation; model export chính là model đã đo metric bên dưới.
    ''')
    code('make-split', r'''
    fit_x, fit_y, fit_w, val_x, val_y, split_report = [], [], [], [], [], []
    for episode in episodes:
        encoder = Encoder(episode['metadata']['building_metadata'], feature_version=FEATURE_VERSION)
        features = encoder.transform(episode['observations'])
        targets = episode['continuous_actions'][:, encoder.action_indices]
        train_steps, valid_steps = dataset_api['temporal_indices'](
            len(features), TRAIN_FRACTION, PURGE_STEPS, STEP_STRIDE)
        step_weights = compute_reward_weights(
            episode['rewards'][train_steps],
            mode=REWARD_WEIGHT_MODE,
            strength=REWARD_WEIGHT_STRENGTH,
            min_weight=REWARD_WEIGHT_MIN,
        )
        zone_weights = np.broadcast_to(step_weights[:, None], (len(train_steps), len(encoder.zones))).reshape(-1)
        fit_x.append(features[train_steps].reshape(-1, len(FEATURE_NAMES)))
        fit_y.append(targets[train_steps].reshape(-1, 2))
        fit_w.append(zone_weights)
        val_x.append(features[valid_steps].reshape(-1, len(FEATURE_NAMES)))
        val_y.append(targets[valid_steps].reshape(-1, 2))
        split_report.append({**episode['entry'], 'zones': len(encoder.zones),
            'fit_step_first': int(train_steps[0]), 'fit_step_last': int(train_steps[-1]),
            'validation_step_first': int(valid_steps[0]), 'validation_step_last': int(valid_steps[-1]),
            'fit_timesteps': len(train_steps), 'validation_timesteps': len(valid_steps),
            'occupancy_max': episode['occupancy_max'], 'file_hashes': episode['file_hashes']})
    X_train, Y_train, W_train = np.concatenate(fit_x), np.concatenate(fit_y), np.concatenate(fit_w)
    X_valid, Y_valid = np.concatenate(val_x), np.concatenate(val_y)
    del fit_x, fit_y, fit_w, val_x, val_y, features, targets, episodes
    ess_ratio = float((W_train.sum() ** 2) / (len(W_train) * np.square(W_train).sum()))
    weight_summary = {
        'mode': REWARD_WEIGHT_MODE,
        'strength': float(REWARD_WEIGHT_STRENGTH),
        'min_weight': float(REWARD_WEIGHT_MIN),
        'actual_min': float(W_train.min()),
        'actual_mean': float(W_train.mean()),
        'actual_max': float(W_train.max()),
        'effective_sample_fraction': ess_ratio,
    }
    print('Fit X/y:', X_train.shape, Y_train.shape)
    print('Temporal validation X/y:', X_valid.shape, Y_valid.shape)
    print('Fit action range:', Y_train.min(axis=0), Y_train.max(axis=0))
    print('Sample weights summary:', weight_summary)
    ''')
    md('''
    ## 3. Fit Ridge và so sánh với dự đoán trung bình

    Ridge chạy CPU, có regularization, tùy chọn trọng số theo `reward` và scaler fit từ train.
    So sánh MAE/MSE action với predictor luôn trả trung bình nhãn train. MAE/MSE càng nhỏ
    càng tốt nhưng **không phải score leaderboard** và không chứng minh model vượt `pid_water`.
    ''')
    code('fit-model', r'''
    def action_metrics(truth, prediction):
        difference = np.asarray(prediction) - truth
        return {'mae': float(np.abs(difference).mean()), 'mse': float(np.square(difference).mean()),
                'per_target': {field: {'mae': float(np.abs(difference[:, i]).mean()),
                                       'mse': float(np.square(difference[:, i]).mean())}
                               for i, field in enumerate(TARGET_FIELDS)}}

    sample_weight = None if (REWARD_WEIGHT_MODE == 'none' or REWARD_WEIGHT_STRENGTH == 0) else W_train
    model = RidgeModel.fit(
        X_train, Y_train, RIDGE_ALPHA,
        feature_version=FEATURE_VERSION,
        sample_weight=sample_weight,
    )
    validation_prediction = model.predict(X_valid)
    metrics = {'ridge_fit': action_metrics(Y_train, model.predict(X_train)),
               'ridge_temporal_validation': action_metrics(Y_valid, validation_prediction),
               'train_mean_temporal_validation': action_metrics(Y_valid, np.broadcast_to(Y_train.mean(axis=0), Y_valid.shape))}
    print(json.dumps(metrics, indent=2))
    ''')
    md('''
    ## 4. Export và nạp lại artifact

    Lưu weights/scaler NPZ thuần số, schema, source controller và báo cáo nguồn dữ liệu.
    Đổi `EXPERIMENT_ID` khi chạy thí nghiệm mới hoặc muốn chạy lại trong cùng phiên;
    thư mục có sẵn được bảo vệ để không ghép kết quả giữa các lần thử.
    ''')
    runner = (ROOT / 'scripts/validate_learned_policy.py').read_text(encoding='utf-8')
    code('validation-source', "VALIDATION_SOURCE = r'''\n" + runner + "\n'''")
    code('export-model', r'''
    if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
        raise ValueError('Experiment output already exists; choose a new EXPERIMENT_ID')
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model.save(OUTPUT_DIR / 'zone_ridge.npz')
    restored = RidgeModel.load(OUTPUT_DIR / 'zone_ridge.npz')
    np.testing.assert_array_equal(restored.predict(X_valid), validation_prediction)
    (OUTPUT_DIR / 'learned_zone_policy.py').write_text(POLICY_SOURCE, encoding='utf-8', newline='\n')
    (OUTPUT_DIR / 'validate_policy.py').write_text(VALIDATION_SOURCE, encoding='utf-8', newline='\n')
    schema = {'version': FEATURE_VERSION, 'features': list(FEATURE_NAMES),
              'targets': list(TARGET_FIELDS), 'unit_notes': 'Temperatures in Celsius; gaps/deltas in kelvin; other signals from pre-action observation.',
              'plant_controller': EXPECTED_POLICY_KEY, 'learned_scope': 'zone_damper_and_reheat',
              'action_bounds': [-1, 1]}
    (OUTPUT_DIR / 'feature_schema.json').write_text(json.dumps(schema, indent=2), encoding='utf-8')
    teacher_src = DATASET_ROOT / 'teacher'
    teacher_hashes = {}
    if teacher_src.is_dir():
        teacher_dst = OUTPUT_DIR / 'teacher'
        teacher_dst.mkdir(parents=True, exist_ok=True)
        for fname in ('best_config.json', 'adaptive_plant_policy.py'):
            src_file = teacher_src / fname
            if src_file.is_file():
                shutil.copy2(src_file, teacher_dst / fname)
                teacher_hashes[fname] = dataset_api['sha256'](teacher_dst / fname)
    manifest_file = DATASET_ROOT / 'collection_manifest.json'
    collection_manifest_sha256 = dataset_api['sha256'](manifest_file) if manifest_file.is_file() else None
    training_report = {'schema_version': 1, 'experiment_id': EXPERIMENT_ID, 'model': 'numpy_ridge_zone',
        'dataset_format': manifest.get('format', 'collection_manifest'),
        'teacher_policy_key': EXPECTED_POLICY_KEY,
        'teacher_hashes': teacher_hashes,
        'dataset_root': str(DATASET_ROOT),
        'source_commit': manifest['source_commit'], 'source_manifest_sha256': manifest['source_manifest_sha256'],
        'collector_evaluate_sha256': manifest.get('collector_evaluate_sha256'),
        'collection_manifest_sha256': collection_manifest_sha256,
        'dataset_version': manifest['dataset_version'], 'feature_schema': schema,
        'configuration': {
            'teacher_policy_key': EXPECTED_POLICY_KEY,
            'feature_version': FEATURE_VERSION,
            'alpha': RIDGE_ALPHA,
            'reward_weight_mode': REWARD_WEIGHT_MODE,
            'reward_weight_strength': float(REWARD_WEIGHT_STRENGTH),
            'reward_weight_min': float(REWARD_WEIGHT_MIN),
            'weight_summary': weight_summary,
            'train_fraction': TRAIN_FRACTION,
            'purge_steps': PURGE_STEPS,
            'step_stride': STEP_STRIDE,
            'refit_on_validation': False,
        },
        'fit_rows': len(X_train), 'temporal_validation_rows': len(X_valid),
        'split': split_report, 'metrics': metrics, 'controller_validation': {'status': 'not_run'},
        'training_environment': {'python': platform.python_version(), 'numpy': np.__version__},
        'collector_environment': manifest['environment'],
        'artifact_hashes': {name: dataset_api['sha256'](OUTPUT_DIR / name) for name in
                           ('zone_ridge.npz', 'learned_zone_policy.py', 'validate_policy.py', 'feature_schema.json')},
        'dataset_reader_sha256': hashlib.sha256(DATASET_SOURCE.encode()).hexdigest(),
        'note': 'Temporal imitation metrics are not closed-loop validation or leaderboard results.'}
    (OUTPUT_DIR / 'training_report.json').write_text(json.dumps(training_report, indent=2) + '\n', encoding='utf-8')
    print('Model/scaler reload: identical predictions')
    print('Model SHA-256:', training_report['artifact_hashes']['zone_ridge.npz'])
    print('Saved:', OUTPUT_DIR)
    ''')
    md('''
    ## 5. Validation trong simulator — tùy chọn

    Mặc định tắt để nhóm có model đầu tiên nhanh. Muốn đo controller: bật Internet,
    đặt `INSTALL_DEPENDENCIES = True` và `RUN_SIMULATOR_VALIDATION = True` trước khi
    **Save & Run All** với `EXPERIMENT_ID` mới. Gắn output notebook02 có source đầy đủ
    hoặc thêm Dataset source; nếu nhiều source, chỉ định `SOURCE_INPUT` rõ ràng.

    Mặc định so sánh `ridge_zone` và `pid_water` trên building7/fairbanks7 và
    building8/phoenix4, cùng 8640 bước/seed. Theo `score_leaderboard.py` trong repo,
    score = trung bình |total_reward / steps| theo scenario; **càng thấp càng tốt**.
    Đây là tập con holdout local, không phải điểm leaderboard chính thức. Đổi sang
    số bước ngắn chỉ kiểm tra pipeline, báo cáo sẽ ghi `smoke_only`.
    ''')
    collection = json.loads((ROOT / 'notebooks/02_collect.ipynb').read_text(encoding='utf-8'))
    for tag in ('source-helpers', 'runtime-helpers'):
        cell = next(c for c in collection['cells'] if tag in c.get('metadata', {}).get('tags', []))
        code('validation-' + tag, ''.join(cell['source']))
    code('simulator-validation', r'''
    if RUN_SIMULATOR_VALIDATION:
        if SOURCE_INPUT is None:
            candidates = [p.parent for p in INPUT_ROOT.rglob('source_manifest.json')
                          if (p.parent / 'smart_buildings/evaluate.py').is_file() and
                          (p.parent / 'pyproject.toml').is_file()]
            if len(candidates) == 1:
                SOURCE_INPUT = candidates[0]
        source = find_source(INPUT_ROOT, SOURCE_INPUT)
        PROJECT_DIR = WORK_ROOT / ('smart-buildings-' + EXPECTED_SOURCE_COMMIT[:7])
        prepare_project(source, PROJECT_DIR, EXPECTED_SOURCE_COMMIT)
        RUN_PYTHON, RUN_ENV, RUNTIME_INFO = prepare_runtime(
            PROJECT_DIR, RUNTIME_ROOT, INSTALL_DEPENDENCIES, RUNTIME_PYTHON)
        command = [RUN_PYTHON, str(OUTPUT_DIR / 'validate_policy.py'),
                   '--source-root', str(PROJECT_DIR), '--model-dir', str(OUTPUT_DIR),
                   '--output', str(OUTPUT_DIR / 'simulator_validation'),
                   '--steps', str(VALIDATION_STEPS), '--seed', str(SIMULATION_SEED),
                   '--pairs', json.dumps(VALIDATION_PAIRS)]
        print('Simulator validation started; inspect logs after the process completes.', flush=True)
        completed = subprocess.run(command, cwd=PROJECT_DIR, env=RUN_ENV, capture_output=True, text=True)
        (OUTPUT_DIR / 'simulator_stdout.log').write_text(completed.stdout, encoding='utf-8')
        (OUTPUT_DIR / 'simulator_stderr.log').write_text(completed.stderr, encoding='utf-8')
        if completed.returncode:
            raise RuntimeError(completed.stderr[-6000:] + '\n' + completed.stdout[-2000:])
        validation = json.loads((OUTPUT_DIR / 'simulator_validation/validation_report.json').read_text(encoding='utf-8'))
        validation['environment'] = RUNTIME_INFO
        training_report['controller_validation'] = validation
        (OUTPUT_DIR / 'training_report.json').write_text(json.dumps(training_report, indent=2) + '\n', encoding='utf-8')
        print(json.dumps(validation, indent=2))
    else:
        print('Controller validation: NOT RUN. Saved metrics only measure action imitation.')
    ''')
    md('''
    ## 6. Bàn giao và phát triển tiếp

    - Lưu output notebook03 và chia sẻ cho nhóm. Mỗi thành viên copy notebook,
      dùng cùng dataset version/split để thử feature hoặc phương pháp khác.
    - `zone_ridge.npz` chứa weights/scaler; `learned_zone_policy.py` chứa cùng
      feature và cách ánh xạ action. Giữ các artifact cùng một phiên bản.
    - `training_report.json` ghi nguồn, hash từng file, config, metric và trạng
      thái simulator validation. `feature_schema.json` giải thích schema.
    - Dataset hiện chỉ có building1 và hai weather là tập khởi đầu. Bổ sung
      building2/4/5 bằng notebook02 để tăng độ đa dạng; không fit trên building7/8.
    - Model giữ nguyên scaler khi inference. Không huấn luyện trong get_action.
      Fallback PID khi prediction/features không hợp lệ được đếm trong báo cáo.
    - Chỉ kết luận cải thiện khi validation simulator đầy đủ hỗ trợ. Notebook
      submission nạp artifact và đóng gói policy là bước sau, chưa thực hiện ở đây.

    Tham khảo: [Kaggle Notebooks](https://www.kaggle.com/docs/notebooks) và
    [NumPy linear solve](https://numpy.org/doc/stable/reference/generated/numpy.linalg.solve.html).
    ''')
    return {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3',
        'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python'}},
        'nbformat': 4, 'nbformat_minor': 5}


if __name__ == '__main__':
    notebook = build_notebook()
    path = ROOT / 'notebooks/03_train_baseline.ipynb'
    path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'Wrote {path.name}: {len(notebook["cells"])} cells')
