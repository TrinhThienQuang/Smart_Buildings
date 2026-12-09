"""Generate standalone Kaggle (`Internet: Off`) notebooks for Gen-3.5 / Ridge V6 Vacancy.

Produces four notebooks covering BOTH tracks (Zero-Shot & On-Policy) on `VacancyAwareThermalPolicy`:
1. `notebooks/ridge/05_ridge_thermal_vacancy/09_eval_ridge_vacancy_zeroshot.ipynb` (Track A — Zero-Shot & Tuned Transfer):
   Transfers Phong's V5-B champion (`802f07b1...`) directly onto `VacancyAwareThermalPolicy`
   with 0 minutes of retraining, evaluating 8 candidates (pure teacher, 3 pure Zero-Shot
   scales, grace/margin combinations, and mandatory no-Ridge ablation) on 10 unseen holdout
   scenarios (`buildings 7, 8`) across 4 CPUs.
2. `notebooks/ridge/05_ridge_thermal_vacancy/10_submission_ridge_thermal_vacancy.ipynb` (Universal V6 Submission):
   Pure-NumPy `Internet: Off` submission notebook supporting BOTH Track A Zero-Shot `.npz`
   and Track B On-Policy `.npz` artifacts via `EXPECTED_MODEL_SHA256` and 4 tunable inference
   knobs (`RESIDUAL_SCALE`, `MAX_DELTA_K`, `VACANCY_GRACE_STEPS`, `COMFORT_MARGIN`).
3. `notebooks/ridge/05_ridge_thermal_vacancy/10_collect_thermal_vacancy_rollouts.ipynb` (Track B Step 1 — Vacancy Collector):
   Collects 20 training scenarios (`buildings 1, 2, 4, 5` — 0% holdout leakage) using
   bit-for-bit `InstrumentedVacancyTeacher` + exact 2-step `r_free` residuals under `v22`'s
   true 15K setback / 3-hour recovery / 350K water / vacancy dynamics (~40 min on 4 CPUs).
4. `notebooks/ridge/05_ridge_thermal_vacancy/10_train_eval_ridge_thermal_vacancy.ipynb` (Track B Step 2 — Vacancy Train + Eval):
   Trains 5 Ridge Thermal Vacancy 4-Way Residual-Load Ridge models (`zone-v1`, `zone-v2-linear`,
   `zone-v1-tanh`) with strict 80/20 temporal purge (`288` steps) and evaluates them head-to-head
   against `v22_vacancy_teacher` on all 10 holdouts across 4 CPUs.
"""

from __future__ import annotations

import json
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parents[1]
EVAL_ZEROSHOT_PATH = ROOT / "notebooks/ridge/05_ridge_thermal_vacancy/09_eval_ridge_vacancy_zeroshot.ipynb"
SUBMISSION_V6_PATH = ROOT / "notebooks/ridge/05_ridge_thermal_vacancy/10_submission_ridge_thermal_vacancy.ipynb"
COLLECT_ONPOLICY_PATH = ROOT / "notebooks/ridge/05_ridge_thermal_vacancy/10_collect_thermal_vacancy_rollouts.ipynb"
TRAIN_EVAL_ONPOLICY_PATH = ROOT / "notebooks/ridge/05_ridge_thermal_vacancy/10_train_eval_ridge_thermal_vacancy.ipynb"

DEFAULT_V5B_SHA256 = "802f07b1dc473f098cc6f480e64ab05412263ab0d6b3e7b175f4e649a2f5397e"
DEFAULT_V6_CHAMPION_SHA256 = "ac904116f4d7de271ffb94815570a79f8c1ef432a816fc44a053731f4b7161d0"

EMBEDDED_V6_MODULES: tuple[tuple[str, str, str], ...] = (
    ("ZONE_BASELINE_SOURCE", "zone_baseline.py", "smart_buildings/learning/zone_baseline.py"),
    ("ROLLOUT_DATASET_SOURCE", "rollout_dataset.py", "smart_buildings/learning/rollout_dataset.py"),
    ("THERMAL_TEACHER_SOURCE", "thermal_teacher.py", "smart_buildings/learning/thermal_teacher.py"),
    ("THERMAL_RIDGE_SOURCE", "thermal_ridge.py", "smart_buildings/learning/thermal_ridge.py"),
    ("VACANCY_TEACHER_SOURCE", "vacancy_teacher.py", "smart_buildings/learning/vacancy_teacher.py"),
    ("THERMAL_V6_SOURCE", "thermal_v6.py", "smart_buildings/learning/thermal_v6.py"),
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
    for var_name, _filename, rel_path in EMBEDDED_V6_MODULES:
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
    for var_name, filename, _rel_path in EMBEDDED_V6_MODULES:
        lines.append(
            f"(RUNTIME_DIR / {filename!r}).write_text({var_name}, encoding='utf-8', newline='\\n')"
        )
    lines.append("if str(RUNTIME_DIR) not in sys.path:")
    lines.append("    sys.path.insert(0, str(RUNTIME_DIR))")
    return "\n".join(lines)


def build_eval_zeroshot_notebook() -> dict:
    embedded_src = _load_embedded_sources()
    bootstrap = _bootstrap_runtime_snippet("_thermal_v6_eval_runtime")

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
            import thermal_ridge
            import thermal_v6

            if MODEL_PATH is not None:
                model_file = Path(MODEL_PATH).resolve()
            else:
                all_npz = sorted(INPUT_ROOT.rglob('thermal_residual_ridge.npz'))
                if EXPECTED_MODEL_SHA256:
                    matched = [p for p in all_npz if thermal_ridge.sha256_file(p) == EXPECTED_MODEL_SHA256]
                    if not matched:
                        available = {p.parent.name: thermal_ridge.sha256_file(p) for p in all_npz}
                        raise FileNotFoundError(
                            f'No thermal_residual_ridge.npz matching {EXPECTED_MODEL_SHA256}. Available: {available}'
                        )
                    model_file = matched[0]
                elif len(all_npz) == 1:
                    model_file = all_npz[0]
                else:
                    available = {p.parent.name: thermal_ridge.sha256_file(p) for p in all_npz}
                    raise ValueError(
                        f'Found {len(all_npz)} thermal_residual_ridge.npz files; set EXPECTED_MODEL_SHA256: {available}'
                    )

            print('Using Residual-Load Ridge artifact:', model_file)
            print('Model SHA-256:', thermal_ridge.sha256_file(model_file))

            specs = list(thermal_v6.DEFAULT_V6_EVAL_SPECS) if EVAL_SPECS is None else list(EVAL_SPECS)
            scenarios = (
                thermal_ridge.HOLDOUT_SMOKE_2_SCENARIOS
                if RUN_MODE == 'smoke'
                else thermal_ridge.HOLDOUT_10_SCENARIOS
            )
            steps = SMOKE_STEPS if RUN_MODE == 'smoke' else HORIZON_STEPS

            report = thermal_v6.run_v6_vacancy_evaluation(
                comp_dir=COMP_DIR,
                model_path=model_file,
                output_dir=OUTPUT_DIR,
                specs=specs,
                scenarios=scenarios,
                steps=steps,
                seed=SIMULATION_SEED,
                resume=RESUME_FROM_RECEIPTS,
                num_workers=NUM_WORKERS,
                expected_model_sha256=EXPECTED_MODEL_SHA256,
            )

            print('\\n=== GEN-3.5 / RIDGE V6 VACANCY HOLDOUT LEADERBOARD ===')
            for rank, s in enumerate(report['summaries'], start=1):
                delta_txt = 'n/a' if s['delta_vs_teacher_pct'] is None else f"{s['delta_vs_teacher_pct']:+.2f}%"
                wins_txt = 'n/a' if s['wins_vs_teacher'] is None else f"{s['wins_vs_teacher']}/{s['num_scenarios']}"
                print(
                    f"#{rank} {s['policy']:26s} | scale={s['residual_scale']:.2f} "
                    f"grace={s['vacancy_grace_steps']:2d} margin={s['comfort_margin']:.2f} | "
                    f"score={s['mean_score']:.6f} ({delta_txt:7s}, wins={wins_txt:5s}) | "
                    f"C={s['mean_comfort_regret']:.5f} E={s['mean_energy_cost']:.5f} "
                    f"Cb={s['mean_carbon_emission']:.5f} | fb={s['total_fallback_steps']}"
                )
            """
        ).strip()
        + "\n"
    )

    cells = [
        _md(
            "intro",
            """
            # 09 — Đánh giá 10 Holdout: Zero-Shot Transfer (Ghép Ridge V5 cũ `v21` lên `v22` Vacancy của Quang)

            **0 phút thu thập lại, 0 phút train lại!** Chuyển giao thẳng (Zero-Shot Transfer) mô hình **4-Way Residual-Load Ridge `v5b_res_4way_s100_d075`** (76 tham số thuần NumPy, ~10 KB, `Val R² = 0.503`, đã đạt `0.01261` Public LB) lên nền controller **Gen-3.5 `VacancyAwareThermalPolicy`** (`0.01028` Public LB / `0.007601` CV10 của Quang) để hướng thẳng tới vùng **`0.009xx` Public LB**!

            **8 cấu hình đối chứng chạy song song 4 CPU (`Internet: Off`, ~2–2.5 giờ):**
            1. `v22_vacancy_teacher`: mốc gốc `VacancyAwareThermalPolicy` (`0.007601` CV10 / `0.01028` LB).
            2. `v6_v22_res_s075`: thuần ML ghép Ridge V5-B (`scale=0.75`, giữ nguyên 100% `ECONOMIC_OPTIONS`).
            3. `v6_v22_res_s100`: thuần ML ghép Ridge V5-B (`scale=1.00`, giữ nguyên 100% `ECONOMIC_OPTIONS`).
            4. `v6_v22_res_s125`: thuần ML ghép Ridge V5-B (`scale=1.25`, giữ nguyên 100% `ECONOMIC_OPTIONS`).
            5. `v6_v22_res_s100_g6`: Ridge V5-B (`scale=1.00`) + rút ngắn `vacancy_grace_steps: 12 -> 6` (30 phút).
            6. `v6_v22_res_s100_m005_g6`: Ridge V5-B (`scale=1.00`) + thu hẹp `comfort_margin: 0.10 -> 0.05` (nhờ Ridge giảm >50% phương sai sai số) + `grace=6`.
            7. `v22_teacher_m005_g6`: đối chứng tách biến **không dùng Ridge** (`scale=0.0`, `margin=0.05`, `grace=6`) để đo rạch ròi đóng góp thuần ML của Ridge!
            8. `v6_v22_res_s100_m005_g3`: Ridge V5-B (`scale=1.00`) + `margin=0.05` + `grace=3` (15 phút).

            **Input cần gắn:**
            1. **`Smart Buildings Competition`** (mặc định có sẵn).
            2. Output của Notebook **`08` (`Ridge Thermal Train/Evaluate`)** chứa file `thermal_residual_ridge.npz` (`SHA 802f07b1...`).
            """,
        ),
        _code(
            "parameters",
            f"""
            import os
            from pathlib import Path
            import sys

            for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
                os.environ[key] = '1'
            os.environ['MPLBACKEND'] = 'Agg'

            INPUT_ROOT = Path('/kaggle/input')
            WORK_ROOT = Path('/kaggle/working')
            COMP_DIR = INPUT_ROOT / 'competitions/neurips-2026-smart-buildings'

            EXPERIMENT_ID = 'ridge-v5-on-v22-zeroshot-eval'
            RUN_MODE = 'full'          # 'smoke' (2x288) | 'full' (10x8640)
            RESUME_FROM_RECEIPTS = True
            NUM_WORKERS = 4            # Song song 4 CPU workers trên Kaggle Linux

            MODEL_PATH = None
            # Mặc định khóa đúng bản vô địch V5-B (v5b_res_4way_s100_d075, 0.01261 Public LB)
            EXPECTED_MODEL_SHA256 = {DEFAULT_V5B_SHA256!r}
            EVAL_SPECS = None          # None: chạy đủ 8 cấu hình đối chứng mặc định

            HORIZON_STEPS = 8640
            SMOKE_STEPS = 288
            SIMULATION_SEED = 42

            if RUN_MODE not in {{'smoke', 'full'}}:
                raise ValueError(f'Unsupported RUN_MODE: {{RUN_MODE!r}}')
            OUTPUT_DIR = WORK_ROOT / EXPERIMENT_ID
            print('EXPERIMENT_ID:', EXPERIMENT_ID, '| RUN_MODE:', RUN_MODE, '| OUTPUT_DIR:', OUTPUT_DIR)
            """,
        ),
        _raw_code("embedded-modules", embedded_src),
        _raw_code("run-v6-eval", run_cell),
    ]
    return _make_notebook(cells)


def build_submission_v6_notebook(
    *,
    expected_model_sha256: str = DEFAULT_V6_CHAMPION_SHA256,
    residual_scale: float = 1.0,
    max_delta_k: float = 0.75,
    vacancy_grace_steps: int = 6,
    comfort_margin: float = 0.05,
) -> dict:
    embedded_src = _load_embedded_sources()
    bootstrap = _bootstrap_runtime_snippet("_thermal_v6_sub_runtime")

    policy_header = dedent(
        f"""
        from pathlib import Path
        import sys

        INPUT_ROOT = Path('/kaggle/input')
        WORK_ROOT = Path('/kaggle/working')
        MODEL_PATH = None
        EXPECTED_MODEL_SHA256 = {expected_model_sha256!r}

        # Cập nhật 4 thông số dưới đây theo ứng viên #1 từ bảng Leaderboard Notebook 09 hoặc 10:
        RESIDUAL_SCALE = {residual_scale!r}
        MAX_DELTA_K = {max_delta_k!r}
        VACANCY_GRACE_STEPS = {vacancy_grace_steps!r}
        COMFORT_MARGIN = {comfort_margin!r}
        """
    ).strip()

    policy_footer = (
        bootstrap
        + "\n\n"
        + dedent(
            """
            import thermal_ridge
            import thermal_v6

            def resolve_submission_artifacts():
                if MODEL_PATH is not None:
                    model_file = Path(MODEL_PATH).resolve()
                else:
                    all_npz = sorted(INPUT_ROOT.rglob('thermal_residual_ridge.npz'))
                    if EXPECTED_MODEL_SHA256:
                        matched = [
                            p for p in all_npz
                            if thermal_ridge.sha256_file(p) == EXPECTED_MODEL_SHA256
                        ]
                        if not matched:
                            available = {p.parent.name: thermal_ridge.sha256_file(p) for p in all_npz}
                            raise FileNotFoundError(
                                f'No thermal_residual_ridge.npz matching {EXPECTED_MODEL_SHA256}. Available: {available}'
                            )
                        model_file = matched[0]
                    elif len(all_npz) == 1:
                        model_file = all_npz[0]
                    else:
                        available = {p.parent.name: thermal_ridge.sha256_file(p) for p in all_npz}
                        raise ValueError(
                            f'Found {len(all_npz)} thermal_residual_ridge.npz files; set EXPECTED_MODEL_SHA256: {available}'
                        )
                econ_overrides = {
                    'vacancy_grace_steps': int(VACANCY_GRACE_STEPS),
                    'comfort_margin': float(COMFORT_MARGIN),
                }
                policy_cls = thermal_v6.build_residual_vacancy_policy_class(
                    model_path=model_file,
                    expected_model_sha256=EXPECTED_MODEL_SHA256,
                    economic_overrides=econ_overrides,
                    residual_scale_override=float(RESIDUAL_SCALE),
                    max_delta_k_override=float(MAX_DELTA_K),
                    policy_name='ridge_v6_vacancy_submission',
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
            # 10 — Submission: Ridge Thermal Vacancy (`VacancyAwareThermalPolicy` + 4-Way Residual-Load Ridge)

            - **Dùng chung cho cả bản ghép Zero-Shot (`08` / `09_zeroshot`) lẫn bản huấn luyện trên rollout mới (`10_train_eval`)!**
            - **Input cần gắn:**
              1. Competition: **`Smart Buildings Competition`** (mặc định có sẵn).
              2. Output của Notebook **`10` (`Ridge Thermal Vacancy Train/Eval`)** *hoặc* Notebook **`08` (`Ridge Thermal Train/Evaluate`)** chứa `thermal_residual_ridge.npz`.
            - **Cấu hình bắt buộc:** `Accelerator: None (CPU)`, **`Internet: Off`**.
            - Cập nhật `EXPECTED_MODEL_SHA256` và 4 biến `RESIDUAL_SCALE`, `MAX_DELTA_K`, `VACANCY_GRACE_STEPS`, `COMFORT_MARGIN` theo dòng `#1` của bảng Holdout rồi Submit!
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
                    print(
                        f'Loaded {_MODEL_FILE.name} (V6 Vacancy + {model.feature_version} | '
                        f'regime={model.regime_mode} | alpha={model.alpha:g} | '
                        f'scale={self._controller.residual_scale:g} | max_d={self._controller.max_delta_k:g}K | '
                        f'grace={self._controller.vacancy_grace_steps} | margin={self._controller.comfort_margin:g}) | '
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


def build_collect_onpolicy_notebook() -> dict:
    embedded_src = _load_embedded_sources()
    bootstrap = _bootstrap_runtime_snippet("_thermal_v6_collect_runtime")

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
            import thermal_v6

            scenarios = (
                thermal_ridge.TRAIN_SMOKE_2_SCENARIOS
                if RUN_MODE == 'smoke'
                else thermal_ridge.TRAIN_20_SCENARIOS
            )
            steps = SMOKE_STEPS if RUN_MODE == 'smoke' else HORIZON_STEPS

            report = thermal_v6.collect_vacancy_rollouts(
                comp_dir=COMP_DIR,
                output_dir=OUTPUT_DIR,
                scenarios=scenarios,
                steps=steps,
                seed=SIMULATION_SEED,
                resume=RESUME,
                num_workers=NUM_WORKERS,
                economic_overrides=ECONOMIC_OVERRIDES,
                teacher_source_text=VACANCY_TEACHER_SOURCE,
                min_model_updates=MIN_MODEL_UPDATES,
                clip_target_k=CLIP_TARGET_K,
            )

            print('\\n=== GEN-3.5 VACANCY ROLLOUT COLLECTION SUMMARY ===')
            print(
                f"Scenarios: {report['num_scenarios']} | Steps: {report['steps']} | "
                f"Mean Score: {report['mean_score']:.5f} "
                f"(C={report['mean_comfort_regret']:.5f} E={report['mean_energy_cost']:.5f} "
                f"Cb={report['mean_carbon_emission']:.5f}) | "
                f"r_free MAE={report['mean_residual_mae_k']:.4f}K RMSE={report['mean_residual_rmse_k']:.4f}K"
            )
            print('Teacher options SHA-256:', report['teacher_options_sha256'])

            manifest, loaded_eps = rollout_dataset.load_collection(
                OUTPUT_DIR,
                expected_steps=steps,
                expected_policy=thermal_v6.VACANCY_TEACHER_POLICY_KEY,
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
            # 10 — Thu thập Rollout: Ridge Thermal Vacancy (`VacancyAwareThermalPolicy` + 2-Step `r_free`)

            Thu thập **20 kịch bản train (`buildings 1, 2, 4, 5` — 0% leakage `buildings 7, 8`)** trực tiếp trên phân phối vận hành thực của `VacancyAwareThermalPolicy` (`setback_k=15`, `recovery_hours=3`, `storage_k=2.5`, `water_temperature=350`, `pump_reset=True`, `vacancy_grace_steps=12`) để huấn luyện **Ridge Thermal Vacancy (Residual-Load Ridge)** khớp hoàn toàn với phân phối `v22`.

            - **Input cần gắn:** chỉ cần **`Smart Buildings Competition`** (mặc định có sẵn).
            - **Cấu hình:** `Accelerator: None (CPU)`, **`Internet: Off`**, `NUM_WORKERS = 4` (~35–50 phút bản `full`).
            - Có thể chạy **SONG SONG** ngay cùng lúc với Notebook `09_eval_ridge_vacancy_zeroshot.ipynb` trên 2 tab Kaggle CPU riêng!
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

            RUN_MODE = 'full'      # 'smoke' (2x288) | 'full' (20x8640)
            NUM_WORKERS = 4        # Song song 4 CPU workers trên Kaggle Linux
            RESUME = True
            ECONOMIC_OVERRIDES = None  # None: dùng đúng FROZEN ECONOMIC_OPTIONS của v22 (0.01028 LB)

            HORIZON_STEPS = 8640
            SMOKE_STEPS = 288
            SIMULATION_SEED = 42
            MIN_MODEL_UPDATES = 12
            CLIP_TARGET_K = 2.0

            if RUN_MODE not in {'smoke', 'full'}:
                raise ValueError(f'Unsupported RUN_MODE: {RUN_MODE!r}')
            OUTPUT_DIR = WORK_ROOT / ('collected_v6_vacancy_train' if RUN_MODE == 'full' else 'smoke')
            print('RUN_MODE:', RUN_MODE, '| OUTPUT_DIR:', OUTPUT_DIR, '| NUM_WORKERS:', NUM_WORKERS)
            """,
        ),
        _raw_code("embedded-modules", embedded_src),
        _raw_code("run-v6-collect", run_cell),
    ]
    return _make_notebook(cells)


def build_train_eval_onpolicy_notebook() -> dict:
    embedded_src = _load_embedded_sources()
    bootstrap = _bootstrap_runtime_snippet("_thermal_v6_onpolicy_runtime")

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
            import rollout_dataset
            import thermal_ridge
            import thermal_v6

            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            MODELS_DIR = OUTPUT_DIR / 'models'
            EVAL_DIR = OUTPUT_DIR / 'eval'

            dataset_root = rollout_dataset.find_collection(
                INPUT_ROOT,
                explicit=DATASET_INPUT,
                expected_policy=thermal_v6.VACANCY_TEACHER_POLICY_KEY,
            )
            print('Resolved Gen-3.5 vacancy rollout dataset:', dataset_root)

            train_specs = (
                list(thermal_v6.DEFAULT_V6_ONPOLICY_TRAIN_SPECS)
                if TRAIN_SPECS is None
                else list(TRAIN_SPECS)
            )
            train_out = thermal_v6.train_v6_onpolicy_ridge_suite(
                dataset_root=dataset_root,
                output_dir=MODELS_DIR,
                specs=train_specs,
                expected_steps=DATASET_STEPS,
                train_fraction=TRAIN_FRACTION,
                purge_steps=PURGE_STEPS,
                stride=TRAIN_STRIDE,
            )

            print('\\n=== V6 ON-POLICY TRAINING VALIDATION SUMMARY ===')
            for m in train_out['models']:
                print(
                    f"{m['name']:26s} | {m['feature_version']:14s} | {m['regime_mode']:10s} | "
                    f"a={m['alpha']:g} s={m['residual_scale']:.2f} d={m['max_delta_k']:.2f} | "
                    f"Val MAE={m['val_mae']:.4f}K (zero={m['val_zero_baseline_mae']:.4f}K, "
                    f"{m['val_mae_reduction_pct']:+.2f}%) | R2={m['val_r2']:.4f} | sha={m['model_sha256']}"
                )

            if DO_EVAL:
                eval_specs = []
                if INCLUDE_TEACHER:
                    eval_specs.append({
                        'name': 'v22_vacancy_teacher',
                        'use_model': False,
                        'residual_scale': 0.0,
                        'max_delta_k': None,
                        'economic_overrides': {},
                    })
                for m in train_out['models']:
                    eval_specs.append({
                        'name': m['name'],
                        'use_model': True,
                        'model_path': m['model_path'],
                        'residual_scale': m['residual_scale'],
                        'max_delta_k': m['max_delta_k'],
                        'economic_overrides': dict(EVAL_ECONOMIC_OVERRIDES),
                    })
                if BEST_COMBO_OVERRIDES:
                    best_val_model = max(train_out['models'], key=lambda item: item['val_r2'])
                    eval_specs.append({
                        'name': f"{best_val_model['name']}_tuned",
                        'use_model': True,
                        'model_path': best_val_model['model_path'],
                        'residual_scale': best_val_model['residual_scale'],
                        'max_delta_k': best_val_model['max_delta_k'],
                        'economic_overrides': dict(BEST_COMBO_OVERRIDES),
                    })

                scenarios = (
                    thermal_ridge.HOLDOUT_SMOKE_2_SCENARIOS
                    if RUN_MODE == 'smoke'
                    else thermal_ridge.HOLDOUT_10_SCENARIOS
                )
                eval_steps = SMOKE_STEPS if RUN_MODE == 'smoke' else HORIZON_STEPS
                report = thermal_v6.run_v6_vacancy_evaluation(
                    comp_dir=COMP_DIR,
                    model_path=None,
                    output_dir=EVAL_DIR,
                    specs=eval_specs,
                    scenarios=scenarios,
                    steps=eval_steps,
                    seed=SIMULATION_SEED,
                    resume=RESUME_FROM_RECEIPTS,
                    num_workers=NUM_WORKERS,
                )

                print('\\n=== GEN-3.5 / RIDGE V6 ON-POLICY HOLDOUT LEADERBOARD ===')
                for rank, s in enumerate(report['summaries'], start=1):
                    delta_txt = 'n/a' if s['delta_vs_teacher_pct'] is None else f"{s['delta_vs_teacher_pct']:+.2f}%"
                    wins_txt = 'n/a' if s['wins_vs_teacher'] is None else f"{s['wins_vs_teacher']}/{s['num_scenarios']}"
                    print(
                        f"#{rank} {s['policy']:28s} ({s['feature_version']:14s}) | "
                        f"s={s['residual_scale']:.2f} g={s['vacancy_grace_steps']:2d} m={s['comfort_margin']:.2f} | "
                        f"score={s['mean_score']:.6f} ({delta_txt:7s}, wins={wins_txt:5s}) | "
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
            # 10 — Train & Đánh giá 10 Holdout: Ridge Thermal Vacancy (`VacancyAwareThermalPolicy` + 4-Way Residual-Load Ridge)

            Huấn luyện **5 ứng viên Ridge Thermal Vacancy** (`zone-v1`, `zone-v2-linear`, `zone-v1-tanh`) trực tiếp trên dữ liệu rollout `vacancy_teacher` từ Notebook `10_collect` (chia thời gian 80/20 + `purge_steps = 288`, ~3 phút) rồi đánh giá song song 4 CPU trên **10 kịch bản Holdout (`buildings 7, 8`)** so đối chứng trực tiếp với `v22_vacancy_teacher` (`0.007601` CV10).

            **Input cần gắn:**
            1. **`Smart Buildings Competition`** (mặc định có sẵn).
            2. Output của Notebook **`Collect Vacancy Rollouts`** (`10_collect_thermal_vacancy_rollouts`, chứa `collected_v6_vacancy_train/`).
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

            EXPERIMENT_ID = 'ridge-thermal-vacancy'
            RUN_MODE = 'full'          # 'smoke' (eval 2x288) | 'full' (eval 10x8640)
            DO_EVAL = True
            INCLUDE_TEACHER = True
            RESUME_FROM_RECEIPTS = True
            NUM_WORKERS = 4

            DATASET_INPUT = None       # None: tự tìm collected_v6_vacancy_train trong /kaggle/input
            DATASET_STEPS = 8640
            TRAIN_FRACTION = 0.8
            PURGE_STEPS = 288
            TRAIN_STRIDE = 1
            TRAIN_SPECS = None         # None: dùng đủ 5 ứng viên mặc định (v1, v2-linear, v1-tanh)

            # Giữ rỗng {} để đo thuần ML công bằng 1-1 trên v22 gốc; BEST_COMBO_OVERRIDES thêm 1 cấu hình ghép grace/margin đẹp nhất từ Notebook 09.
            EVAL_ECONOMIC_OVERRIDES = {}
            BEST_COMBO_OVERRIDES = {'comfort_margin': 0.05, 'vacancy_grace_steps': 6}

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
        _raw_code("run-v6-onpolicy", run_cell),
    ]
    return _make_notebook(cells)


def main() -> None:
    targets = [
        (EVAL_ZEROSHOT_PATH, build_eval_zeroshot_notebook()),
        (SUBMISSION_V6_PATH, build_submission_v6_notebook()),
        (COLLECT_ONPOLICY_PATH, build_collect_onpolicy_notebook()),
        (TRAIN_EVAL_ONPOLICY_PATH, build_train_eval_onpolicy_notebook()),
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
