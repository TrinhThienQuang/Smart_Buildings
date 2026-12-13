"""Generate standalone `notebooks/ridge/02_ridge_plant/05_plant_optimization.ipynb` from tested modules."""

from __future__ import annotations

import json
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_NOTEBOOK = ROOT / "notebooks/ridge/02_ridge_plant/05_plant_optimization.ipynb"


def build_notebook() -> dict:
    cells: list[dict] = []

    def md(text: str) -> None:
        cells.append({
            "cell_type": "markdown",
            "id": f"md-{len(cells)}",
            "metadata": {},
            "source": dedent(text).strip().splitlines(keepends=True),
        })

    def code(tag: str, text: str) -> None:
        cells.append({
            "cell_type": "code",
            "id": tag,
            "metadata": {"tags": [tag]},
            "execution_count": None,
            "outputs": [],
            "source": dedent(text).strip().splitlines(keepends=True),
        })

    md("""
    # 05 — Plant Layer Optimization & Controlled Ablation

    Notebook chạy nền trên **Kaggle CPU**, tách biệt hoàn toàn với baseline gốc và hỗ trợ tự tiếp tục từ `receipts/` nếu phiên chạy bị ngắt:

    - **`RUN_MODE = 'smoke'`**: kiểm tra nhanh pipeline ở `SMOKE_STEPS = 288` trên 2 kịch bản.
    - **`RUN_MODE = 'tune'`**: chạy coordinate search tối ưu tham số tầng Plant **chỉ trên `TUNE_SCENARIOS` thuộc tập train** (`buildings 1, 2, 4, 5`; chặn cứng `buildings 7, 8`) và xuất `plant_config.json`, `tuning_summary.csv`, `tuning_report.json`.
    - **`RUN_MODE = 'evaluate'`**: đánh giá đối chứng độc lập các preset trong `CANDIDATE_PRESETS` (kèm `plant_config.json` nếu cung cấp `TUNED_CONFIG_PATH`) trên `EVAL_SCENARIOS` (`buildings 7, 8`), tách đủ 4 chỉ số `Score`, `Comfort`, `Energy`, `Carbon` ra `evaluation_summary.csv`, `evaluation_results.csv`, `evaluation_report.json`.

    **Thiết lập Kaggle:**
    1. Gắn **Dataset source** `smart-buildings-source-56de23f` và **Notebook Output** chứa `zone_ridge.npz` (vd Ridge v2).
    2. Bật **Internet: On**, đặt `INSTALL_DEPENDENCIES = True` (để dựng runtime Python 3.12 cho simulator).
    3. Chọn `RUN_MODE` và `EXPERIMENT_ID`, sau đó **Save Version → Save & Run All**.
    """)

    code("parameters", r"""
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

    # Chế độ chạy chính: 'smoke' | 'tune' | 'evaluate'
    RUN_MODE = 'smoke'
    SMOKE_TARGET = 'evaluate'  # 'evaluate' hoặc 'tune' khi RUN_MODE == 'smoke'
    EXPERIMENT_ID = 'plant-optimization-exp'
    RESUME_FROM_RECEIPTS = True

    # Tự tìm source snapshot và model Ridge trong /kaggle/input nếu để None
    SOURCE_INPUT = None
    EXPECTED_SOURCE_COMMIT = '56de23fcbaa20c066c1687a8954694f1ddead1b7'
    MODEL_PATH = None
    EXPECTED_MODEL_SHA256 = 'ed7584e04ac015b4e4ed8192cecd0cffa38dc1010821c51253e3ca5693b0a458'

    # Đường dẫn tùy chọn tới plant_config.json từ lần chạy 'tune' trước để đưa vào 'evaluate'
    TUNED_CONFIG_PATH = None

    INSTALL_DEPENDENCIES = True
    RUNTIME_PYTHON = None
    RUNTIME_ROOT = Path(tempfile.gettempdir()) / 'smart-buildings-py312-56de23f'

    INITIAL_PRESET = 'sensor_band_worst_zone'
    SEARCH_SPACE = None  # None: dùng DEFAULT_SEARCH_SPACE chuẩn trong plant_tuning.py
    NUM_SEARCH_PASSES = 1

    CANDIDATE_PRESETS = [
        'baseline',
        'sensor_band',
        'sensor_band_worst_zone',
        'soft_fan_econ',
        'occupancy_aware',
    ]
    INCLUDE_PURE_BASELINE = True

    TUNE_SCENARIOS = [
        ('building_train_1', 'fairbanks_1'),
        ('building_train_2', 'phoenix_6'),
        ('building_train_4', 'atlanta_5'),
        ('building_train_5', 'denver_3'),
        ('building_train_5', 'singapore_4'),
    ]
    EVAL_SCENARIOS = [
        ('building_train_7', 'atlanta_8'),
        ('building_train_7', 'denver_5'),
        ('building_train_7', 'fairbanks_7'),
        ('building_train_7', 'phoenix_3'),
        ('building_train_7', 'singapore_6'),
        ('building_train_8', 'atlanta_1'),
        ('building_train_8', 'denver_6'),
        ('building_train_8', 'fairbanks_8'),
        ('building_train_8', 'phoenix_4'),
        ('building_train_8', 'singapore_7'),
    ]
    SMOKE_TUNE_SCENARIOS = [
        ('building_train_1', 'fairbanks_1'),
        ('building_train_2', 'phoenix_6'),
    ]
    SMOKE_EVAL_SCENARIOS = [
        ('building_train_7', 'fairbanks_7'),
        ('building_train_8', 'phoenix_4'),
    ]

    HORIZON_STEPS = 8640
    SMOKE_STEPS = 288
    SIMULATION_SEED = 42

    if RUN_MODE not in {'smoke', 'tune', 'evaluate'}:
        raise ValueError(f"Unsupported RUN_MODE: {RUN_MODE!r}")
    if SMOKE_TARGET not in {'tune', 'evaluate'}:
        raise ValueError(f"Unsupported SMOKE_TARGET: {SMOKE_TARGET!r}")
    if not EXPERIMENT_ID or Path(EXPERIMENT_ID).name != EXPERIMENT_ID or EXPERIMENT_ID in {'.', '..'}:
        raise ValueError('EXPERIMENT_ID must be a single folder name')

    OUTPUT_DIR = WORK_ROOT / EXPERIMENT_ID
    print('Kernel:', platform.python_version(), '| NumPy:', np.__version__, '| RUN_MODE:', RUN_MODE)
    """)

    md("""
    ## 1. Nhúng các module đã kiểm thử & hàm tìm artifact

    Mã nguồn `zone_baseline.py` và `plant_tuning.py` được nhúng trực tiếp để không phụ thuộc nhánh Git ngoài hay chỉnh sửa thư mục `PROJECT_DIR` gốc.
    """)

    zone_src = (ROOT / "smart_buildings/learning/zone_baseline.py").read_text(encoding="utf-8")
    plant_src = (ROOT / "smart_buildings/learning/plant_tuning.py").read_text(encoding="utf-8")

    code(
        "embedded-modules",
        "ZONE_BASELINE_SOURCE = r'''\n"
        + zone_src
        + "\n'''\n\nPLANT_TUNING_SOURCE = r'''\n"
        + plant_src
        + "\n'''\n",
    )

    collection = json.loads((ROOT / "notebooks/shared/02_collect.ipynb").read_text(encoding="utf-8"))
    for tag in ("source-helpers", "runtime-helpers"):
        cell = next(c for c in collection["cells"] if tag in c.get("metadata", {}).get("tags", []))
        code("env-" + tag, "".join(cell["source"]))

    code("artifact-helpers", r"""
    def sha256_file(path: Path) -> str:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()


    def locate_ridge_model(input_root: Path, explicit_path=None, expected_sha256=None) -> Path:
        if explicit_path is not None:
            candidate = Path(explicit_path)
            if not candidate.is_file():
                raise FileNotFoundError(f'MODEL_PATH does not exist: {candidate}')
            if expected_sha256 and sha256_file(candidate) != expected_sha256:
                raise ValueError(f'Model SHA-256 mismatch at {candidate}')
            return candidate.resolve()

        candidates = sorted(Path(input_root).rglob('zone_ridge.npz')) if Path(input_root).exists() else []
        if expected_sha256:
            matched = [p for p in candidates if sha256_file(p) == expected_sha256]
            if matched:
                return matched[0].resolve()
            raise FileNotFoundError(
                f'No zone_ridge.npz matching SHA-256 {expected_sha256} under {input_root}. '
                f'Found: {[str(c) for c in candidates]}'
            )
        if len(candidates) == 1:
            return candidates[0].resolve()
        raise ValueError(
            f'Expected 1 zone_ridge.npz under {input_root}, found {len(candidates)}: '
            f'{[str(c) for c in candidates]}. Set MODEL_PATH or EXPECTED_MODEL_SHA256.'
        )
    """)

    md("""
    ## 2. Khởi tạo môi trường Simulator Python 3.12 & thực thi thí nghiệm

    Kết quả từng kịch bản được ghi ngay thành `receipt` sau khi xong mỗi episode để an toàn trước giới hạn thời gian phiên chạy.
    """)

    runner_script = dedent("""
    import json
    from pathlib import Path
    import sys

    spec = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
    modules_dir = Path(sys.argv[1]).parent.resolve()
    sys.path.insert(0, str(modules_dir))
    sys.path.insert(0, spec['source_root'])

    import plant_tuning

    if spec['action'] == 'tune':
        report = plant_tuning.run_coordinate_search(
            source_root=spec['source_root'],
            output_dir=spec['output_dir'],
            model_path=spec['model_path'],
            scenarios=spec['scenarios'],
            initial_config=spec['initial_preset'],
            search_space=spec['search_space'],
            steps=spec['steps'],
            seed=spec['seed'],
            resume=spec['resume'],
            num_passes=spec['num_passes'],
        )
    else:
        candidates = {name: name for name in spec['candidate_presets']}
        if spec.get('tuned_config_path'):
            candidates['tuned'] = Path(spec['tuned_config_path'])
        report = plant_tuning.run_policy_evaluation(
            source_root=spec['source_root'],
            output_dir=spec['output_dir'],
            candidates=candidates,
            model_path=spec['model_path'],
            include_pure_baseline=spec['include_pure_baseline'],
            scenarios=spec['scenarios'],
            steps=spec['steps'],
            seed=spec['seed'],
            resume=spec['resume'],
        )

    print('=== EXPERIMENT SUMMARY ===')
    for entry in report.get('summaries', []):
        print(
            f"{entry['policy']:24s} | score={entry['mean_score']:.5f} | "
            f"comfort={entry['mean_comfort_regret']:.5f} | "
            f"energy={entry['mean_energy_cost']:.5f} | "
            f"carbon={entry['mean_carbon_emission']:.5f}"
        )
    """).lstrip()
    code("runner-source", "RUNNER_SCRIPT = r'''\n" + runner_script + "'''\n")

    code("run-experiment", r"""
    if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()) and not RESUME_FROM_RECEIPTS:
        raise ValueError('Experiment output already exists; choose a new EXPERIMENT_ID or enable RESUME_FROM_RECEIPTS')
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if RESUME_FROM_RECEIPTS:
        for prev_receipts in INPUT_ROOT.rglob(f'{EXPERIMENT_ID}/receipts'):
            if prev_receipts.is_dir():
                shutil.copytree(prev_receipts, OUTPUT_DIR / 'receipts', dirs_exist_ok=True)
                n_copied = len(list((OUTPUT_DIR / 'receipts').rglob('*.json')))
                print(f'Copied {n_copied} cached episode receipts from {prev_receipts}', flush=True)
                break

    if SOURCE_INPUT is None:
        manifest_matches = [
            p.parent for p in INPUT_ROOT.rglob('source_manifest.json')
            if (p.parent / 'smart_buildings/evaluate.py').is_file()
            and (p.parent / 'pyproject.toml').is_file()
        ]
        preferred = [m for m in manifest_matches if 'smart-buildings-source' in str(m)]
        if len(manifest_matches) == 1:
            SOURCE_INPUT = manifest_matches[0]
        elif len(preferred) == 1:
            SOURCE_INPUT = preferred[0]

    SOURCE_PATH = find_source(INPUT_ROOT, SOURCE_INPUT)
    PROJECT_DIR = WORK_ROOT / ('smart-buildings-' + EXPECTED_SOURCE_COMMIT[:7])
    prepare_project(SOURCE_PATH, PROJECT_DIR, EXPECTED_SOURCE_COMMIT)
    RUN_PYTHON, RUN_ENV, RUNTIME_INFO = prepare_runtime(
        PROJECT_DIR, RUNTIME_ROOT, INSTALL_DEPENDENCIES, RUNTIME_PYTHON
    )

    RESOLVED_MODEL_PATH = locate_ridge_model(INPUT_ROOT, MODEL_PATH, EXPECTED_MODEL_SHA256)
    print('Verified source:', PROJECT_DIR)
    print('Verified zone model:', RESOLVED_MODEL_PATH, '| SHA-256:', sha256_file(RESOLVED_MODEL_PATH))

    MODULES_DIR = OUTPUT_DIR / '_embedded_modules'
    MODULES_DIR.mkdir(parents=True, exist_ok=True)
    (MODULES_DIR / 'zone_baseline.py').write_text(ZONE_BASELINE_SOURCE, encoding='utf-8', newline='\n')
    (MODULES_DIR / 'plant_tuning.py').write_text(PLANT_TUNING_SOURCE, encoding='utf-8', newline='\n')

    effective_action = SMOKE_TARGET if RUN_MODE == 'smoke' else RUN_MODE
    effective_steps = SMOKE_STEPS if RUN_MODE == 'smoke' else HORIZON_STEPS
    if effective_action == 'tune':
        effective_scenarios = SMOKE_TUNE_SCENARIOS if RUN_MODE == 'smoke' else TUNE_SCENARIOS
    else:
        effective_scenarios = SMOKE_EVAL_SCENARIOS if RUN_MODE == 'smoke' else EVAL_SCENARIOS

    job_spec = {
        'run_mode': RUN_MODE,
        'action': effective_action,
        'source_root': str(PROJECT_DIR),
        'output_dir': str(OUTPUT_DIR),
        'model_path': str(RESOLVED_MODEL_PATH),
        'steps': int(effective_steps),
        'seed': int(SIMULATION_SEED),
        'resume': bool(RESUME_FROM_RECEIPTS),
        'scenarios': [list(pair) for pair in effective_scenarios],
        'initial_preset': INITIAL_PRESET,
        'search_space': SEARCH_SPACE,
        'num_passes': int(NUM_SEARCH_PASSES),
        'candidate_presets': list(CANDIDATE_PRESETS),
        'tuned_config_path': str(TUNED_CONFIG_PATH) if TUNED_CONFIG_PATH else None,
        'include_pure_baseline': bool(INCLUDE_PURE_BASELINE),
    }
    job_spec_path = MODULES_DIR / 'job_spec.json'
    job_spec_path.write_text(json.dumps(job_spec, indent=2) + '\n', encoding='utf-8')

    runner_path = MODULES_DIR / 'run_job.py'
    runner_path.write_text(RUNNER_SCRIPT, encoding='utf-8', newline='\n')

    print(f"Starting {effective_action} ({len(effective_scenarios)} scenarios x {effective_steps} steps)...", flush=True)
    log_lines = []
    with subprocess.Popen(
        [RUN_PYTHON, str(runner_path), str(job_spec_path)],
        cwd=PROJECT_DIR,
        env=RUN_ENV,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    ) as proc:
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end='', flush=True)
            log_lines.append(line)
        return_code = proc.wait()

    (OUTPUT_DIR / 'simulator_run.log').write_text(''.join(log_lines), encoding='utf-8')
    if return_code != 0:
        raise RuntimeError(f'Simulator job exited with code {return_code}. Tail:\n' + ''.join(log_lines[-80:]))

    report_name = 'tuning_report.json' if effective_action == 'tune' else 'evaluation_report.json'
    final_report = json.loads((OUTPUT_DIR / report_name).read_text(encoding='utf-8'))
    final_report['runtime_environment'] = RUNTIME_INFO
    (OUTPUT_DIR / report_name).write_text(json.dumps(final_report, indent=2) + '\n', encoding='utf-8')
    print('Saved report:', OUTPUT_DIR / report_name)
    """)

    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.12",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    OUTPUT_NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
    notebook = build_notebook()
    OUTPUT_NOTEBOOK.write_text(
        json.dumps(notebook, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"Wrote {OUTPUT_NOTEBOOK.name}: {len(notebook['cells'])} cells")


if __name__ == "__main__":
    main()
