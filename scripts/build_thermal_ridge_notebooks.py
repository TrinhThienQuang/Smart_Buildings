"""Generate standalone Kaggle (`Internet: Off`) notebooks for Gen-3 Ridge V5.

Produces three notebooks:
1. `notebooks/ridge/04_thermal_ridge/07_collect_thermal_rollouts.ipynb`:
   Collects 20 training scenarios (`buildings 1, 2, 4, 5` — zero holdout leakage)
   with frozen `FastThermalLoadPolicy` + exact 2-step thermal residuals (`r_free`).
2. `notebooks/ridge/04_thermal_ridge/08_train_eval_ridge_v5.ipynb`:
   Trains V5-A (Direct Zone Distillation) + V5-B (Physics-Informed Residual-Load
   Ridge) candidates with strict 80/20 temporal purge (`288` steps) and evaluates
   them against `FastThermalLoadPolicy` on the 10 unseen holdout scenarios
   (`buildings 7, 8`) using 4-CPU parallel `fork` execution.
3. `notebooks/ridge/04_thermal_ridge/08_submission_ridge_v5.ipynb`:
   Pure-NumPy `Internet: Off` Kaggle submission notebook auto-detecting V5-B
   (`thermal_residual_ridge.npz`) or V5-A (`zone_ridge.npz`) by SHA-256.
"""

from __future__ import annotations

import json
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parents[1]
COLLECT_NOTEBOOK_PATH = ROOT / "notebooks/ridge/04_thermal_ridge/07_collect_thermal_rollouts.ipynb"
TRAIN_EVAL_NOTEBOOK_PATH = ROOT / "notebooks/ridge/04_thermal_ridge/08_train_eval_ridge_v5.ipynb"
SUBMISSION_NOTEBOOK_PATH = ROOT / "notebooks/ridge/04_thermal_ridge/08_submission_ridge_v5.ipynb"

EMBEDDED_MODULES: tuple[tuple[str, str, str], ...] = (
    ("ZONE_BASELINE_SOURCE", "zone_baseline.py", "smart_buildings/learning/zone_baseline.py"),
    ("ROLLOUT_DATASET_SOURCE", "rollout_dataset.py", "smart_buildings/learning/rollout_dataset.py"),
    ("THERMAL_TEACHER_SOURCE", "thermal_teacher.py", "smart_buildings/learning/thermal_teacher.py"),
    ("THERMAL_RIDGE_SOURCE", "thermal_ridge.py", "smart_buildings/learning/thermal_ridge.py"),
)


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


def _raw_code(cid: str, text: str) -> dict:
    return {
        "cell_type": "code",
        "id": cid,
        "metadata": {"tags": [cid]},
        "execution_count": None,
        "outputs": [],
        "source": text.splitlines(keepends=True),
    }


def _load_embedded_sources() -> str:
    blocks: list[str] = []
    for var_name, _filename, rel_path in EMBEDDED_MODULES:
        src = (ROOT / rel_path).read_text(encoding="utf-8")
        if "'''" in src:
            raise ValueError(f"Triple single quotes found in {rel_path}; cannot embed safely")
        blocks.append(f"{var_name} = r'''\n{src}\n'''")
    return "\n\n".join(blocks) + "\n"


def _bootstrap_runtime_snippet(runtime_dir_name: str) -> str:
    lines = [
        f"RUNTIME_DIR = WORK_ROOT / {runtime_dir_name!r}",
        "RUNTIME_DIR.mkdir(parents=True, exist_ok=True)",
    ]
    for var_name, filename, _rel_path in EMBEDDED_MODULES:
        lines.append(
            f"(RUNTIME_DIR / {filename!r}).write_text({var_name}, encoding='utf-8', newline='\\n')"
        )
    lines.append("if str(RUNTIME_DIR) not in sys.path:")
    lines.append("    sys.path.insert(0, str(RUNTIME_DIR))")
    return "\n".join(lines)


def build_collect_notebook() -> dict:
    embedded_src = _load_embedded_sources()
    bootstrap = _bootstrap_runtime_snippet("_thermal_collect_runtime")

    run_cell = (
        dedent(
            """
            assert (COMP_DIR / 'smart_buildings/evaluate.py').is_file(), (
                f'Missing competition directory: {COMP_DIR}. Attach Smart Buildings Competition.'
            )
            if str(COMP_DIR) not in sys.path:
                sys.path.insert(0, str(COMP_DIR))
            """
        ).strip()
        + "\n"
        + bootstrap
        + "\n\n"
        + dedent(
            """
            import rollout_dataset
            import thermal_ridge

            scenarios = (
                thermal_ridge.TRAIN_SMOKE_2_SCENARIOS
                if RUN_MODE == 'smoke'
                else thermal_ridge.TRAIN_20_SCENARIOS
            )
            steps = SMOKE_STEPS if RUN_MODE == 'smoke' else HORIZON_STEPS

            report = thermal_ridge.collect_thermal_rollouts(
                comp_dir=COMP_DIR,
                output_dir=OUTPUT_DIR,
                scenarios=scenarios,
                steps=steps,
                seed=SIMULATION_SEED,
                resume=RESUME,
                num_workers=NUM_WORKERS,
                teacher_source_text=THERMAL_TEACHER_SOURCE,
                min_model_updates=MIN_MODEL_UPDATES,
                clip_target_k=CLIP_TARGET_K,
            )

            print('\\n=== GEN-3 THERMAL ROLLOUT COLLECTION SUMMARY ===')
            print(
                f"Scenarios: {report['num_scenarios']} | Steps: {report['steps']} | "
                f"Mean Score: {report['mean_score']:.5f} "
                f"(C={report['mean_comfort_regret']:.5f} E={report['mean_energy_cost']:.5f} "
                f"Cb={report['mean_carbon_emission']:.5f}) | "
                f"r_free MAE={report['mean_residual_mae_k']:.4f}K RMSE={report['mean_residual_rmse_k']:.4f}K"
            )
            print('Teacher config SHA-256:', report['teacher_config_sha256'])

            # Self-verify strict compatibility with rollout_dataset.load_collection
            manifest, loaded_eps = rollout_dataset.load_collection(
                OUTPUT_DIR,
                expected_steps=steps,
                expected_policy=thermal_ridge.THERMAL_TEACHER_POLICY_KEY,
            )
            print(
                f"Verified rollout_dataset loader: {len(loaded_eps)}/{len(scenarios)} episodes "
                f"valid (policy={manifest['policy_key']}, format={manifest['format']})."
            )
            """
        ).strip()
        + "\n"
    )

    cells = [
        _md(
            "intro",
            """
            # 07 — Thu thập Rollout Gen-3: `FastThermalLoadPolicy` + 2-Step Thermal Residuals

            Thu thập **20 kịch bản train (`buildings 1, 2, 4, 5`)** — tuyệt đối **không đụng `buildings 7, 8`** (0% leakage) — chạy trực tiếp trên **Kaggle CPU, `Internet: Off`**, song song 4 CPU (`NUM_WORKERS = 4`, ~35–50 phút bản `full`).

            **Dữ liệu xuất ra mỗi kịch bản (`<building>/<weather>/thermal_teacher/`):**
            1. `rollout.npz` + `rollout_metadata.json` + `summary.json` + `timeseries.csv`: tương thích 100% với `rollout_dataset.py` (dùng được cho cả Ridge V5-A, MLP, LightGBM).
            2. `thermal_residuals.npz`: sai số nhiệt tự do chính xác 2 bước `r_free(t) = (1 + b·g)·(T_actual(t+2) - pred_t2(t))` của `FastThermalLoadPolicy`, khớp thứ tự zone của `ZoneFeatureEncoder`, dùng để huấn luyện **Ridge V5-B (Physics-Informed Residual-Load Ridge)**.
            3. `teacher/{thermal_load_policy.py, best_config.json}`: đóng băng hoàn toàn bản teacher Gen-3 (`0.01269` Public LB / `0.009628` CV10 của Trịnh Thiện Quang).

            **Input cần gắn:** chỉ cần **`Smart Buildings Competition`** (mặc định có sẵn).
            - `RUN_MODE = 'smoke'`: chạy thử 2 kịch bản × 288 bước (~15 giây) vào `/kaggle/working/smoke`.
            - `RUN_MODE = 'full'`: chạy đủ 20 kịch bản × 8.640 bước vào `/kaggle/working/collected_thermal_train`.
            """,
        ),
        _code(
            "parameters",
            r"""
            import os
            from pathlib import Path
            import sys

            for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
                os.environ[key] = '1'
            os.environ['MPLBACKEND'] = 'Agg'

            INPUT_ROOT = Path('/kaggle/input')
            WORK_ROOT = Path('/kaggle/working')
            COMP_DIR = INPUT_ROOT / 'competitions/neurips-2026-smart-buildings'

            RUN_MODE = 'full'  # 'smoke' (2x288) | 'full' (20x8640)
            NUM_WORKERS = 4    # Song song 4 CPU workers trên Kaggle Linux (tự lùi về 1 nếu OS không hỗ trợ fork)
            RESUME = True

            HORIZON_STEPS = 8640
            SMOKE_STEPS = 288
            SIMULATION_SEED = 42
            MIN_MODEL_UPDATES = 12
            CLIP_TARGET_K = 2.0

            if RUN_MODE not in {'smoke', 'full'}:
                raise ValueError(f'Unsupported RUN_MODE: {RUN_MODE!r}')
            OUTPUT_DIR = WORK_ROOT / ('collected_thermal_train' if RUN_MODE == 'full' else 'smoke')
            print('RUN_MODE:', RUN_MODE, '| OUTPUT_DIR:', OUTPUT_DIR, '| NUM_WORKERS:', NUM_WORKERS)
            """,
        ),
        _raw_code("embedded-modules", embedded_src),
        _raw_code("run-collect", run_cell),
    ]
    return _make_notebook(cells)


def build_train_eval_notebook() -> dict:
    embedded_src = _load_embedded_sources()
    bootstrap = _bootstrap_runtime_snippet("_thermal_v5_runtime")

    run_cell = (
        dedent(
            """
            if DO_EVAL:
                assert (COMP_DIR / 'smart_buildings/evaluate.py').is_file(), (
                    f'Missing competition directory: {COMP_DIR}. Attach Smart Buildings Competition.'
                )
            if str(COMP_DIR) not in sys.path:
                sys.path.insert(0, str(COMP_DIR))
            """
        ).strip()
        + "\n"
        + bootstrap
        + "\n\n"
        + dedent(
            """
            import json
            import rollout_dataset
            import thermal_ridge

            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            MODELS_DIR = OUTPUT_DIR / 'models'
            EVAL_DIR = OUTPUT_DIR / 'eval'

            # Export frozen teacher metadata alongside trained models for easy archival.
            teacher_out = OUTPUT_DIR / 'teacher'
            teacher_out.mkdir(parents=True, exist_ok=True)
            (teacher_out / 'best_config.json').write_text(
                thermal_ridge.canonical_config_json(), encoding='utf-8'
            )
            (teacher_out / 'thermal_load_policy.py').write_text(
                THERMAL_TEACHER_SOURCE, encoding='utf-8', newline='\\n'
            )

            model_paths = {}
            if DO_TRAIN:
                dataset_root = rollout_dataset.find_collection(
                    INPUT_ROOT,
                    explicit=DATASET_INPUT,
                    expected_policy=thermal_ridge.THERMAL_TEACHER_POLICY_KEY,
                )
                print('Resolved Gen-3 rollout dataset:', dataset_root)
                specs = list(thermal_ridge.DEFAULT_V5_TRAIN_SPECS) if TRAIN_SPECS is None else list(TRAIN_SPECS)
                train_out = thermal_ridge.train_thermal_ridge_suite(
                    dataset_root=dataset_root,
                    output_dir=MODELS_DIR,
                    specs=specs,
                    expected_steps=DATASET_STEPS,
                    train_fraction=TRAIN_FRACTION,
                    purge_steps=PURGE_STEPS,
                    stride=TRAIN_STRIDE,
                )
                model_paths = dict(train_out['model_paths'])
                print('\\n=== TRAINING VALIDATION SUMMARY ===')
                for m in train_out['models']:
                    if m['kind'] == thermal_ridge.RESIDUAL_MODEL_KIND:
                        print(
                            f"{m['name']:24s} | V5-B | {m['feature_version']:14s} | {m['regime_mode']:10s} | "
                            f"a={m['alpha']:g} s={m['residual_scale']:.2f} d={m['max_delta_k']:.2f} | "
                            f"Val MAE={m['val_mae']:.4f}K (zero={m['val_zero_baseline_mae']:.4f}K, "
                            f"{m['val_mae_reduction_pct']:+.2f}%) | R2={m['val_r2']:.4f} | sha={m['model_sha256']}"
                        )
                    else:
                        print(
                            f"{m['name']:24s} | V5-A | {m['feature_version']:14s} | {m['regime_mode']:10s} | "
                            f"a={m['alpha']:g} | Val MAE={m['val_mae']:.5f} | sha={m['model_sha256']}"
                        )
            else:
                for fname in ('thermal_residual_ridge.npz', 'zone_ridge.npz'):
                    for p in sorted(INPUT_ROOT.rglob(fname)):
                        model_paths[p.parent.name] = p

            if DO_EVAL:
                candidates = {}
                if INCLUDE_TEACHER:
                    candidates['thermal_teacher'] = None
                selected_names = list(model_paths.keys()) if EVAL_NAMES is None else list(EVAL_NAMES)
                for name in selected_names:
                    if name not in model_paths:
                        raise KeyError(f'Unknown candidate {name!r}; available: {sorted(model_paths)}')
                    candidates[name] = model_paths[name]

                scenarios = (
                    thermal_ridge.HOLDOUT_SMOKE_2_SCENARIOS
                    if RUN_MODE == 'smoke'
                    else thermal_ridge.HOLDOUT_10_SCENARIOS
                )
                eval_steps = SMOKE_STEPS if RUN_MODE == 'smoke' else HORIZON_STEPS
                print('\\nEvaluating candidates:', {k: str(v) for k, v in candidates.items()})
                report = thermal_ridge.run_thermal_ridge_evaluation(
                    comp_dir=COMP_DIR,
                    candidates=candidates,
                    output_dir=EVAL_DIR,
                    scenarios=scenarios,
                    steps=eval_steps,
                    seed=SIMULATION_SEED,
                    resume=RESUME_FROM_RECEIPTS,
                    num_workers=NUM_WORKERS,
                )

                print('\\n=== GEN-3 HOLDOUT LEADERBOARD ===')
                for rank, s in enumerate(report['summaries'], start=1):
                    delta_txt = 'n/a' if s['delta_vs_teacher_pct'] is None else f"{s['delta_vs_teacher_pct']:+.2f}%"
                    wins_txt = 'n/a' if s['wins_vs_teacher'] is None else f"{s['wins_vs_teacher']}/{s['num_scenarios']}"
                    print(
                        f"#{rank} {s['policy']:24s} ({s['model_kind']:22s} | {s['feature_version']:14s} | "
                        f"{s['regime_mode']:10s}) | score={s['mean_score']:.5f} ({delta_txt:7s}, wins={wins_txt:5s}) | "
                        f"C={s['mean_comfort_regret']:.5f} E={s['mean_energy_cost']:.5f} "
                        f"Cb={s['mean_carbon_emission']:.5f} | fb={s['total_fallback_steps']}"
                    )
                    print(f"    SHA-256: {s['model_sha256']}")
            """
        ).strip()
        + "\n"
    )

    cells = [
        _md(
            "intro",
            """
            # 08 — Train & Đánh giá 10 Holdout: Ridge V5 (Gen-3 Residual-Load V5-B & Zone V5-A)

            Chạy hoàn toàn trên **Kaggle CPU, `Internet: Off`**, gồm 2 bước tự động:
            1. **Train batch 6 ứng viên Ridge V5** trên 20 kịch bản rollout của Notebook `07` (~3 phút, chia thời gian 80/20 + `purge_steps = 288`):
               - **V5-A (`v5a_zone_4way`)**: 4-Way Regime Ridge chưng cất trực tiếp tầng Zone `(damper, reheat)` kèm đồng bộ `self.history[-1]` cho RLS.
               - **V5-B (`v5b_res_4way_*`, `v5b_res_global_s075`)**: **Physics-Informed Residual-Load Ridge** học sai số nhiệt tự do 2 bước `r_free` (tận dụng `num_occupants`, `hod_sin/cos`, `dow_sin/cos`, `T_out` mà RLS 3 tham số bị mù) và cộng hiệu chỉnh bị chặn Lipschitz `±max_delta_k` vào `free` trước `_allocate()`.
            2. **Đánh giá 10 kịch bản Holdout (`buildings 7, 8`)** song song 4 CPU (`NUM_WORKERS = 4`) so trực tiếp với mốc `thermal_teacher` (`0.00963` CV10 / `0.01269` Public LB).

            **Input cần gắn:**
            1. **`Smart Buildings Competition`** (mặc định có sẵn).
            2. Output của Notebook **`07_collect_thermal_rollouts`** (chứa thư mục `collected_thermal_train/`).
            """,
        ),
        _code(
            "parameters",
            r"""
            import os
            from pathlib import Path
            import sys

            for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
                os.environ[key] = '1'
            os.environ['MPLBACKEND'] = 'Agg'

            INPUT_ROOT = Path('/kaggle/input')
            WORK_ROOT = Path('/kaggle/working')
            COMP_DIR = INPUT_ROOT / 'competitions/neurips-2026-smart-buildings'

            EXPERIMENT_ID = 'ridge-v5-thermal'
            RUN_MODE = 'full'          # 'smoke' (eval 2x288) | 'full' (eval 10x8640)
            DO_TRAIN = True            # True: train mới từ output Notebook 07
            DO_EVAL = True             # True: đánh giá holdout ngay sau khi train
            INCLUDE_TEACHER = True     # True: chạy kèm mốc thermal_teacher (0.00963) để so đối chứng
            RESUME_FROM_RECEIPTS = True
            NUM_WORKERS = 4            # Song song 4 CPU workers trên Kaggle Linux

            # None: tự tìm collected_thermal_train trong /kaggle/input.
            DATASET_INPUT = None
            DATASET_STEPS = 8640       # Đổi thành 288 nếu chỉ test trên output smoke của Notebook 07
            TRAIN_FRACTION = 0.8
            PURGE_STEPS = 288
            TRAIN_STRIDE = 1

            # None: dùng đủ 6 ứng viên mặc định (1 V5-A + 5 V5-B). Hoặc truyền list dict riêng.
            TRAIN_SPECS = None
            # None: đánh giá tất cả ứng viên vừa train. Hoặc lọc tên, vd ['v5b_res_4way_s050_d050', 'v5b_res_4way_s075_d075'].
            EVAL_NAMES = None

            HORIZON_STEPS = 8640
            SMOKE_STEPS = 288
            SIMULATION_SEED = 42

            if RUN_MODE not in {'smoke', 'full'}:
                raise ValueError(f'Unsupported RUN_MODE: {RUN_MODE!r}')
            OUTPUT_DIR = WORK_ROOT / EXPERIMENT_ID
            print('EXPERIMENT_ID:', EXPERIMENT_ID, '| RUN_MODE:', RUN_MODE, '| OUTPUT_DIR:', OUTPUT_DIR)
            """,
        ),
        _raw_code("embedded-modules", embedded_src),
        _raw_code("run-train-eval", run_cell),
    ]
    return _make_notebook(cells)


def build_submission_notebook(expected_model_sha256: str | None = None) -> dict:
    embedded_src = _load_embedded_sources()
    bootstrap = _bootstrap_runtime_snippet("_thermal_v5_sub_runtime")
    sha_literal = f'"{expected_model_sha256}"' if expected_model_sha256 else "None"

    policy_header = dedent(
        f"""
        from pathlib import Path
        import sys

        INPUT_ROOT = Path('/kaggle/input')
        WORK_ROOT = Path('/kaggle/working')
        MODEL_PATH = None
        EXPECTED_MODEL_SHA256 = {sha_literal}
        """
    ).strip()

    policy_footer = (
        bootstrap
        + "\n\n"
        + dedent(
            """
            import thermal_ridge

            def resolve_submission_artifacts():
                if MODEL_PATH is not None:
                    model_file = Path(MODEL_PATH).resolve()
                else:
                    all_npz = sorted(
                        list(INPUT_ROOT.rglob('thermal_residual_ridge.npz'))
                        + list(INPUT_ROOT.rglob('zone_ridge.npz'))
                    )
                    if EXPECTED_MODEL_SHA256:
                        matched = [
                            p for p in all_npz
                            if thermal_ridge.sha256_file(p) == EXPECTED_MODEL_SHA256
                        ]
                        if not matched:
                            available = {p.parent.name: thermal_ridge.sha256_file(p) for p in all_npz}
                            raise FileNotFoundError(
                                f'No Gen-3 Ridge NPZ matching {EXPECTED_MODEL_SHA256}. Available: {available}'
                            )
                        model_file = matched[0]
                    elif len(all_npz) == 1:
                        model_file = all_npz[0]
                    else:
                        available = {p.parent.name: thermal_ridge.sha256_file(p) for p in all_npz}
                        raise ValueError(
                            f'Found {len(all_npz)} NPZ files; set EXPECTED_MODEL_SHA256 explicitly: {available}'
                        )
                policy_cls = thermal_ridge.build_thermal_submission_policy_class(
                    model_path=model_file,
                    expected_model_sha256=EXPECTED_MODEL_SHA256,
                    policy_name='thermal_ridge_v5_submission',
                )
                return model_file, policy_cls
            """
        ).strip()
    )

    policy_cell_text = policy_header + "\n\n" + embedded_src + "\n" + policy_footer + "\n"

    cells = [
        _md(
            "intro",
            """
            # 08 — Submission: Ridge V5 Gen-3 (`FastThermalLoadPolicy` + Residual-Load / Zone Ridge)

            - **Input cần gắn:**
              1. Competition: **`Smart Buildings Competition`** (mặc định có sẵn).
              2. Output của Notebook **`08_train_eval_ridge_v5`** chứa model thắng cuộc (`thermal_residual_ridge.npz` cho V5-B hoặc `zone_ridge.npz` cho V5-A).
            - **Cấu hình bắt buộc:** `Accelerator: None (CPU)`, **`Internet: Off`**.
            - Dán **`EXPECTED_MODEL_SHA256`** của model thắng CV10 từ bảng Leaderboard Notebook `08` (tự động nhận diện V5-B Residual-Load hay V5-A Zone Ridge).
            """,
        ),
        _raw_code("policy-core", policy_cell_text),
        _code(
            "inference-server",
            r"""
            import sys
            sys.path.append('/kaggle/input/competitions/neurips-2026-smart-buildings/kaggle_evaluation')

            import numpy as np
            from kaggle_evaluation import smart_buildings_inference_server

            COMPETITION_DATA_FOLDER = '/kaggle/input/competitions/neurips-2026-smart-buildings/'
            _MODEL_FILE, _POLICY_CLS = resolve_submission_artifacts()


            class TransferPolicy(smart_buildings_inference_server.Policy):
                def __init__(self, building_meta_data, action_spec):
                    super().__init__(building_meta_data, action_spec)
                    self._controller = _POLICY_CLS(building_meta_data, action_spec)
                    model = self._controller.model
                    zone_count = len(building_meta_data.get('zone_temp_indices', self._controller.encoder.zones))
                    extra = ''
                    if hasattr(model, 'residual_scale'):
                        extra = f', scale={model.residual_scale:g}, max_d={model.max_delta_k:g}K'
                    print(
                        f'Loaded {_MODEL_FILE.name} ({getattr(model, "model_kind", "zone_ridge")} | '
                        f'{model.feature_version} | regime={getattr(model, "regime_mode", "none")} | '
                        f'alpha={model.alpha:g}{extra}) | Controlling {zone_count} zones',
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
    targets = [
        (COLLECT_NOTEBOOK_PATH, build_collect_notebook()),
        (TRAIN_EVAL_NOTEBOOK_PATH, build_train_eval_notebook()),
        (SUBMISSION_NOTEBOOK_PATH, build_submission_notebook()),
    ]
    for path, nb in targets:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(nb, indent=1, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        print(f"Wrote {path.name}: {len(nb['cells'])} cells")


if __name__ == "__main__":
    main()
