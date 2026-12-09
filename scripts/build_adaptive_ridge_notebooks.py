"""Generate standalone Kaggle notebooks for Adaptive Plant + Ridge Zone distillation.

Produces:
1. `notebooks/ridge/03_adaptive_ridge/06_eval_adaptive_ridge.ipynb`:
   Evaluates Adaptive Plant + Ridge (`zone-v1` and/or `zone-v2`) on 10 holdout
   scenarios (`buildings 7, 8`) with `Internet: Off` directly against
   `Smart Buildings Competition`.
2. `notebooks/ridge/03_adaptive_ridge/06_submission_adaptive_ridge.ipynb`:
   Pure-NumPy `Internet: Off` Kaggle submission notebook loading
   `zone_ridge.npz`, `teacher/best_config.json`, and `teacher/adaptive_plant_policy.py`
   from attached notebook 03 output (or `exp-quang-adaptive-rollouts` + model dataset).
"""

from __future__ import annotations

import json
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parents[1]
EVAL_NOTEBOOK_PATH = ROOT / "notebooks/ridge/03_adaptive_ridge/06_eval_adaptive_ridge.ipynb"
SUBMISSION_NOTEBOOK_PATH = ROOT / "notebooks/ridge/03_adaptive_ridge/06_submission_adaptive_ridge.ipynb"


def _make_notebook(cells: list[dict]) -> dict:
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


def _md(cid: str, text: str) -> dict:
    return {
        "cell_type": "markdown",
        "id": cid,
        "metadata": {},
        "source": dedent(text).strip().splitlines(keepends=True),
    }


def _code(cid: str, text: str) -> dict:
    return {
        "cell_type": "code",
        "id": cid,
        "metadata": {"tags": [cid]},
        "execution_count": None,
        "outputs": [],
        "source": dedent(text).strip().splitlines(keepends=True),
    }


def build_eval_notebook() -> dict:
    zone_src = (ROOT / "smart_buildings/learning/zone_baseline.py").read_text(encoding="utf-8")
    adapt_src = (ROOT / "smart_buildings/learning/adaptive_ridge.py").read_text(encoding="utf-8")

    cells = [
        _md(
            "intro",
            """
            # 06 — Đánh giá 10 Holdout: Adaptive Plant + Ridge Zone (`zone-v1` / `zone-v1-tanh` / `zone-v2-linear` / Regime 2-4 chuyên gia)

            Chạy trực tiếp trên **Kaggle CPU, `Internet: Off`** (không cần cài `uv` hay gói ngoài), hỗ trợ chạy song song 4 CPU (`NUM_WORKERS = 4`, ~35 phút / model).

            **Input cần gắn:**
            1. Competition: **`Smart Buildings Competition`** (mặc định có sẵn).
            2. Output của notebook **`03_train_baseline`** đã train trên `exp-quang-adaptive-rollouts` (chứa sẵn 1 hoặc nhiều thư mục `zone_ridge.npz` + thư mục `teacher/`).
               *(Nếu gắn Dataset chứa nhiều `zone_ridge.npz` mà chưa có `teacher/`, gắn thêm `exp-quang-adaptive-rollouts`.)*

            **Cấu hình nhanh:**
            - `RUN_MODE = 'smoke'`: kiểm tra nhanh 2 kịch bản × 288 bước (~15 giây).
            - `RUN_MODE = 'full'`: đánh giá đầy đủ 10 holdout (`buildings 7, 8`) × 8.640 bước (~35p/model với `NUM_WORKERS = 4`).
            """,
        ),
        _code(
            "parameters",
            r"""
            import json
            import os
            from pathlib import Path
            import sys

            for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
                os.environ[key] = '1'
            os.environ['MPLBACKEND'] = 'Agg'

            INPUT_ROOT = Path('/kaggle/input')
            WORK_ROOT = Path('/kaggle/working')
            COMP_DIR = INPUT_ROOT / 'competitions/neurips-2026-smart-buildings'

            RUN_MODE = 'smoke'  # 'smoke' (2x288) | 'full' (10x8640)
            EXPERIMENT_ID = 'adaptive-ridge-eval'
            INCLUDE_TEACHER = False  # True nếu muốn chạy kèm mốc adaptive_teacher (0.01984)
            RESUME_FROM_RECEIPTS = True
            NUM_WORKERS = 4  # Chạy song song tối đa 4 CPU workers trên Kaggle Linux (tự lùi về 1 nếu OS không hỗ trợ fork)

            # None: tự tìm toàn bộ zone_ridge.npz trong /kaggle/input (đặt tên theo thư mục cha).
            # Hoặc chỉ định dict {ten_policy: sha256_hoac_duong_dan}, vd:
            # MODEL_SPECS = {'ridge_v1': '<sha256_v1>', 'ridge_v2': '<sha256_v2>'}
            MODEL_SPECS = None
            TEACHER_DIR = None  # None: tự tìm teacher/adaptive_plant_policy.py + best_config.json

            HORIZON_STEPS = 8640
            SMOKE_STEPS = 288
            SIMULATION_SEED = 42

            if RUN_MODE not in {'smoke', 'full'}:
                raise ValueError(f'Unsupported RUN_MODE: {RUN_MODE!r}')
            OUTPUT_DIR = WORK_ROOT / EXPERIMENT_ID
            print('RUN_MODE:', RUN_MODE, '| OUTPUT_DIR:', OUTPUT_DIR)
            """,
        ),
        _code(
            "embedded-modules",
            "ZONE_BASELINE_SOURCE = r'''\n"
            + zone_src
            + "\n'''\n\nADAPTIVE_RIDGE_SOURCE = r'''\n"
            + adapt_src
            + "\n'''\n",
        ),
        _code(
            "run-evaluation",
            r"""
            assert (COMP_DIR / 'smart_buildings/evaluate.py').is_file(), (
                f'Missing competition directory: {COMP_DIR}. Attach Smart Buildings Competition.'
            )
            RUNTIME_DIR = WORK_ROOT / '_adaptive_ridge_runtime'
            RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
            (RUNTIME_DIR / 'zone_baseline.py').write_text(ZONE_BASELINE_SOURCE, encoding='utf-8', newline='\n')
            (RUNTIME_DIR / 'adaptive_ridge.py').write_text(ADAPTIVE_RIDGE_SOURCE, encoding='utf-8', newline='\n')

            for p in (str(RUNTIME_DIR), str(COMP_DIR)):
                if p not in sys.path:
                    sys.path.insert(0, p)

            import adaptive_ridge

            teacher_folder = adaptive_ridge.find_teacher_dir(INPUT_ROOT, explicit=TEACHER_DIR)
            teacher = adaptive_ridge.load_adaptive_teacher(teacher_folder)
            print('Loaded frozen Adaptive teacher from:', teacher_folder)
            print('Teacher config SHA-256:', teacher['config_sha256'])

            all_npz = sorted(INPUT_ROOT.rglob('zone_ridge.npz'))
            candidates = {}
            if INCLUDE_TEACHER:
                candidates['adaptive_teacher'] = None

            if MODEL_SPECS is None:
                if not all_npz:
                    raise FileNotFoundError(f'No zone_ridge.npz found under {INPUT_ROOT}')
                for idx, npz_path in enumerate(all_npz):
                    label = npz_path.parent.name or f'ridge_{idx}'
                    if label in candidates:
                        label = f'{label}_{idx}'
                    candidates[label] = npz_path
            else:
                by_sha = {adaptive_ridge.sha256_file(p): p for p in all_npz}
                for label, spec in MODEL_SPECS.items():
                    if spec is None:
                        candidates[label] = None
                    elif Path(spec).is_file():
                        candidates[label] = Path(spec)
                    elif str(spec) in by_sha:
                        candidates[label] = by_sha[str(spec)]
                    else:
                        raise FileNotFoundError(
                            f'Could not resolve model {label!r}={spec!r}. '
                            f'Available SHAs: {list(by_sha.keys())}'
                        )

            print('Evaluating candidates:', {k: str(v) for k, v in candidates.items()})
            scenarios = (
                adaptive_ridge.SMOKE_2_SCENARIOS
                if RUN_MODE == 'smoke'
                else adaptive_ridge.HOLDOUT_10_SCENARIOS
            )
            steps = SMOKE_STEPS if RUN_MODE == 'smoke' else HORIZON_STEPS

            report = adaptive_ridge.run_adaptive_ridge_evaluation(
                comp_dir=COMP_DIR,
                teacher=teacher,
                candidates=candidates,
                output_dir=OUTPUT_DIR,
                scenarios=scenarios,
                steps=steps,
                seed=SIMULATION_SEED,
                resume=RESUME_FROM_RECEIPTS,
                num_workers=NUM_WORKERS,
            )

            print('\n=== EVALUATION SUMMARY ===')
            for s in report['summaries']:
                a_txt = 'n/a' if s.get('alpha') is None else f"{s['alpha']:g}"
                print(
                    f"{s['policy']:22s} ({s['feature_version']:14s} | regime={s.get('regime_mode', 'none'):15s} | a={a_txt:6s}) | "
                    f"score={s['mean_score']:.5f} | comfort={s['mean_comfort_regret']:.5f} | "
                    f"energy={s['mean_energy_cost']:.5f} | carbon={s['mean_carbon_emission']:.5f} | "
                    f"fb={s['total_fallback_steps']}"
                )
            """,
        ),
    ]
    return _make_notebook(cells)


def build_submission_notebook(expected_model_sha256: str | None = None) -> dict:
    zone_src = (ROOT / "smart_buildings/learning/zone_baseline.py").read_text(encoding="utf-8")
    adapt_src = (ROOT / "smart_buildings/learning/adaptive_ridge.py").read_text(encoding="utf-8")
    sha_literal = f'"{expected_model_sha256}"' if expected_model_sha256 else "None"

    policy_header = dedent(
        f"""
        from pathlib import Path
        import sys

        INPUT_ROOT = Path('/kaggle/input')
        WORK_ROOT = Path('/kaggle/working')
        MODEL_PATH = None
        EXPECTED_MODEL_SHA256 = {sha_literal}
        TEACHER_DIR = None
        """
    ).strip()

    policy_footer = dedent(
        r"""
        RUNTIME_DIR = WORK_ROOT / '_adaptive_ridge_sub_runtime'
        RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
        (RUNTIME_DIR / 'zone_baseline.py').write_text(ZONE_BASELINE_SOURCE, encoding='utf-8', newline='\n')
        (RUNTIME_DIR / 'adaptive_ridge.py').write_text(ADAPTIVE_RIDGE_SOURCE, encoding='utf-8', newline='\n')
        if str(RUNTIME_DIR) not in sys.path:
            sys.path.insert(0, str(RUNTIME_DIR))

        import adaptive_ridge

        def resolve_submission_artifacts():
            teacher_folder = adaptive_ridge.find_teacher_dir(INPUT_ROOT, explicit=TEACHER_DIR)
            teacher = adaptive_ridge.load_adaptive_teacher(teacher_folder)
            if MODEL_PATH is not None:
                model_file = Path(MODEL_PATH).resolve()
            else:
                all_npz = sorted(INPUT_ROOT.rglob('zone_ridge.npz'))
                if EXPECTED_MODEL_SHA256:
                    matched = [p for p in all_npz if adaptive_ridge.sha256_file(p) == EXPECTED_MODEL_SHA256]
                    if not matched:
                        raise FileNotFoundError(f'No zone_ridge.npz matching {EXPECTED_MODEL_SHA256}')
                    model_file = matched[0]
                elif len(all_npz) == 1:
                    model_file = all_npz[0]
                else:
                    raise ValueError(f'Found {len(all_npz)} zone_ridge.npz files; set EXPECTED_MODEL_SHA256')
            policy_cls = adaptive_ridge.build_adaptive_ridge_policy_class(
                teacher,
                model_path=model_file,
                expected_model_sha256=EXPECTED_MODEL_SHA256,
                policy_name='adaptive_ridge_submission',
            )
            return teacher, model_file, policy_cls
        """
    ).strip()

    policy_cell_text = (
        policy_header
        + "\n\nZONE_BASELINE_SOURCE = r'''\n"
        + zone_src
        + "\n'''\n\nADAPTIVE_RIDGE_SOURCE = r'''\n"
        + adapt_src
        + "\n'''\n\n"
        + policy_footer
    )

    cells = [
        _md(
            "intro",
            """
            # 06 — Submission: Adaptive Plant + Ridge Zone (Smart Buildings 2026)

            - **Input cần gắn:**
              1. Competition: **`Smart Buildings Competition`** (mặc định có sẵn).
              2. Output của notebook `03_train_baseline` bản Adaptive Ridge thắng cuộc (có sẵn `zone_ridge.npz` + thư mục `teacher/`).
            - **Cấu hình bắt buộc:** `Accelerator: None (CPU)`, **`Internet: Off`**.
            - Đặt `EXPECTED_MODEL_SHA256` khớp bản model muốn nộp (hoặc `None` nếu chỉ gắn đúng 1 file `zone_ridge.npz`).
            """,
        ),
        {
            "cell_type": "code",
            "id": "policy-core",
            "metadata": {"tags": ["policy-core"]},
            "execution_count": None,
            "outputs": [],
            "source": policy_cell_text.splitlines(keepends=True),
        },
        _code(
            "inference-server",
            r"""
            import sys
            sys.path.append('/kaggle/input/competitions/neurips-2026-smart-buildings/kaggle_evaluation')

            import numpy as np
            from kaggle_evaluation import smart_buildings_inference_server

            COMPETITION_DATA_FOLDER = '/kaggle/input/competitions/neurips-2026-smart-buildings/'
            _TEACHER, _MODEL_FILE, _POLICY_CLS = resolve_submission_artifacts()


            class TransferPolicy(smart_buildings_inference_server.Policy):
                def __init__(self, building_meta_data, action_spec):
                    super().__init__(building_meta_data, action_spec)
                    self._controller = _POLICY_CLS(building_meta_data, action_spec)
                    zone_count = len(building_meta_data.get('zone_temp_indices', self._controller.encoder.zones))
                    print(
                        f'Loaded {_MODEL_FILE} ({self._controller.model.feature_version}, '
                        f'regime={getattr(self._controller.model, "regime_mode", "none")}, '
                        f'alpha={self._controller.model.alpha:g}) + '
                        f'AdaptivePlant ({_TEACHER["config_sha256"][:8]}) | '
                        f'Controlling {zone_count} zones',
                        flush=True,
                    )

                def reset(self) -> None:
                    self._controller.reset()

                def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
                    return self._controller.get_action(obs)


            smart_buildings_inference_server.SmartBuildingsInferenceServer(TransferPolicy).run(
                competition_data_folder=COMPETITION_DATA_FOLDER,
            )
            """,
        ),
    ]
    return _make_notebook(cells)


def main() -> None:
    for path, nb in [
        (EVAL_NOTEBOOK_PATH, build_eval_notebook()),
        (SUBMISSION_NOTEBOOK_PATH, build_submission_notebook()),
    ]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        print(f"Wrote {path.name}: {len(nb['cells'])} cells")


if __name__ == "__main__":
    main()
