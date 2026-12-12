"""Generate standalone Kaggle (`Internet: Off`) notebooks for Gen-4A / Ridge V7-Econ.

Produces three pure-NumPy notebooks in `notebooks/ridge/06_ridge_v7_econ/`:
1. `11_eval_ridge_v7_econ_ablation.ipynb`:
   Zero-Shot M1–M6 single-factor + combined ablation suite on `train5` (fast selection,
   0% holdout leakage) or `holdout10` (independent evaluation), using Phong's existing
   Gen-3.5 `v6op` Residual-Load Ridge artifact (`SHA ac904116...`, 0 min retrain).
2. `11_train_eval_ridge_v7_econ_onpolicy.ipynb`:
   Optional On-Policy pipeline: collects 20 training rollouts (`buildings 1, 2, 4, 5`)
   under `EconVacancyThermalPolicy` (M1–M6), trains on-policy 4-Way Residual-Load Ridge
   (`zone-v2-linear`), and evaluates head-to-head on `holdout10`.
3. `11_submission_ridge_v7_econ.ipynb`:
   Standalone Kaggle submission notebook (`Internet: Off`, CPU) with explicit M1–M6
   toggles and SHA-256 verification for immediate leaderboard submission.
"""

from __future__ import annotations

import json
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "notebooks/ridge/06_ridge_v7_econ"
EVAL_ABLATION_PATH = OUT_DIR / "11_eval_ridge_v7_econ_ablation.ipynb"
TRAIN_EVAL_ONPOLICY_PATH = OUT_DIR / "11_train_eval_ridge_v7_econ_onpolicy.ipynb"
SUBMISSION_V7_ECON_PATH = OUT_DIR / "11_submission_ridge_v7_econ.ipynb"

DEFAULT_V6_CHAMPION_SHA256 = "ac904116f4d7de271ffb94815570a79f8c1ef432a816fc44a053731f4b7161d0"

EMBEDDED_V7_ECON_MODULES: tuple[tuple[str, str, str], ...] = (
    ("ZONE_BASELINE_SOURCE", "zone_baseline.py", "smart_buildings/learning/zone_baseline.py"),
    ("ROLLOUT_DATASET_SOURCE", "rollout_dataset.py", "smart_buildings/learning/rollout_dataset.py"),
    ("THERMAL_TEACHER_SOURCE", "thermal_teacher.py", "smart_buildings/learning/thermal_teacher.py"),
    ("THERMAL_RIDGE_SOURCE", "thermal_ridge.py", "smart_buildings/learning/thermal_ridge.py"),
    ("VACANCY_TEACHER_SOURCE", "vacancy_teacher.py", "smart_buildings/learning/vacancy_teacher.py"),
    ("THERMAL_V6_SOURCE", "thermal_v6.py", "smart_buildings/learning/thermal_v6.py"),
    ("THERMAL_V7_ECON_SOURCE", "thermal_v7_econ.py", "smart_buildings/learning/thermal_v7_econ.py"),
)


def _make_notebook(cells: list[dict]) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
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
    for var_name, _filename, rel_path in EMBEDDED_V7_ECON_MODULES:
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
    for var_name, filename, _rel_path in EMBEDDED_V7_ECON_MODULES:
        lines.append(
            f"(RUNTIME_DIR / {filename!r}).write_text({var_name}, encoding='utf-8', newline='\\n')"
        )
    lines.append("if str(RUNTIME_DIR) not in sys.path:")
    lines.append("    sys.path.insert(0, str(RUNTIME_DIR))")
    return "\n".join(lines)


def build_eval_ablation_notebook() -> dict:
    embedded_src = _load_embedded_sources()
    bootstrap = _bootstrap_runtime_snippet("_thermal_v7_econ_eval_runtime")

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
            import thermal_v7_econ

            model_file = None
            if MODEL_PATH is not None:
                model_file = Path(MODEL_PATH).resolve()
            else:
                all_npz = sorted(INPUT_ROOT.rglob('thermal_residual_ridge.npz'))
                if EXPECTED_MODEL_SHA256:
                    matched = [p for p in all_npz if thermal_ridge.sha256_file(p) == EXPECTED_MODEL_SHA256]
                    if matched:
                        model_file = matched[0]
                    elif all_npz:
                        available = {p.parent.name: thermal_ridge.sha256_file(p) for p in all_npz}
                        raise FileNotFoundError(
                            f'No thermal_residual_ridge.npz matching {EXPECTED_MODEL_SHA256}. Available: {available}'
                        )
                elif len(all_npz) == 1:
                    model_file = all_npz[0]
                elif len(all_npz) > 1:
                    available = {p.parent.name: thermal_ridge.sha256_file(p) for p in all_npz}
                    raise ValueError(f'Multiple thermal_residual_ridge.npz found; set EXPECTED_MODEL_SHA256: {available}')

            print('Model file:', model_file)
            if model_file is not None:
                print('Model SHA-256:', thermal_ridge.sha256_file(model_file))

            if EVAL_PANEL == 'smoke':
                scenarios = thermal_ridge.HOLDOUT_SMOKE_2_SCENARIOS
                steps = SMOKE_STEPS
            elif EVAL_PANEL == 'train5':
                scenarios = thermal_v7_econ.V7_ECON_TRAIN_5_SCENARIOS
                steps = HORIZON_STEPS
            elif EVAL_PANEL == 'holdout10':
                scenarios = thermal_ridge.HOLDOUT_10_SCENARIOS
                steps = HORIZON_STEPS
            else:
                raise ValueError(f'Unsupported EVAL_PANEL: {EVAL_PANEL!r}')

            specs = (
                list(thermal_v7_econ.DEFAULT_V7_ECON_ABLATION_SPECS)
                if EVAL_SPECS is None
                else list(EVAL_SPECS)
            )
            report = thermal_v7_econ.run_v7_econ_evaluation(
                comp_dir=COMP_DIR,
                model_path=model_file,
                output_dir=OUTPUT_DIR,
                specs=specs,
                scenarios=scenarios,
                steps=steps,
                seed=SIMULATION_SEED,
                resume=RESUME_FROM_RECEIPTS,
                num_workers=NUM_WORKERS,
                expected_model_sha256=EXPECTED_MODEL_SHA256 if model_file is not None else None,
            )

            print('\\n=== GEN-4A / RIDGE V7-ECON ABLATION LEADERBOARD ===')
            for rank, s in enumerate(report['summaries'], start=1):
                delta_txt = 'ref' if s['delta_vs_ref_pct'] is None else f"{s['delta_vs_ref_pct']:+.2f}%"
                wins_txt = '-' if s['wins_vs_ref'] is None else f"{s['wins_vs_ref']}/{s['num_scenarios']}"
                print(
                    f"#{rank} {s['policy']:24s} | score={s['mean_score']:.6f} "
                    f"({delta_txt:7s}, wins={wins_txt:5s}) | "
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
            # 11 — Gen-4A (Ridge V7-Econ): Ablation M1–M6 trên Train5 / Holdout10 (0 phút train lại)

            Đánh giá độc lập và kết hợp 6 nâng cấp cắt **96.9% Energy + Carbon** trên nền `VacancyAwareThermalPolicy` + 4-Way Residual-Load Ridge (`0.01018` Public LB):
            - **M1:** Exact Reward-Aligned `_cost()` (`80 kW/AHU` điện, `205 kW/AHU` gas, `COP=3.5`, giá điện TOU `16/18/20¢`, carbon lưới theo giờ `88–104.7 kg/MWh`, đối chứng `recirc=0.7` vs economizer).
            - **M2:** 2D `(setpoint, pressure_cap)` chống 1 phòng biên kéo áp suất quạt $P^{3/2}$ cả AHU.
            - **M3:** Dynamic Boiler Setpoint (hạ bồn nước `350 K -> 310 K` lúc đêm/trống, nạp trước 1h sáng).
            - **M4:** Winter Pulse-and-Coast (`pulse_charge_k=0.6K` khi trời siêu lạnh để tăng bước tắt AHU).
            - **M5:** Asymmetric Vacancy (`grace=1` ngay sau khi người rời tòa nhà buổi chiều, `grace=3` ngày lễ, `grace=6` sáng sớm).
            - **M6:** End-of-Day Thermal Coasting (60p cuối ngày giá điện đỉnh `20¢`).

            **Quy trình chuẩn 0% leakage:** Chạy `EVAL_PANEL = 'train5'` trước để chọn tổ hợp M1–M6 thắng rõ trên tập TRAIN, sau đó chốt cấu hình và chạy `EVAL_PANEL = 'holdout10'` trên 10 kịch bản holdout (`buildings 7, 8`).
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

            EXPERIMENT_ID = 'ridge-v7-econ-ablation'
            EVAL_PANEL = 'train5'      # 'smoke' (2x288) | 'train5' (5x8640) | 'holdout10' (10x8640)
            RESUME_FROM_RECEIPTS = True
            NUM_WORKERS = 4

            MODEL_PATH = None
            EXPECTED_MODEL_SHA256 = {DEFAULT_V6_CHAMPION_SHA256!r}
            EVAL_SPECS = None          # None: chạy đủ 9 cấu hình ablation M1–M6 mặc định

            HORIZON_STEPS = 8640
            SMOKE_STEPS = 288
            SIMULATION_SEED = 42

            OUTPUT_DIR = WORK_ROOT / EXPERIMENT_ID
            print('EXPERIMENT_ID:', EXPERIMENT_ID, '| EVAL_PANEL:', EVAL_PANEL, '| OUTPUT_DIR:', OUTPUT_DIR)
            """,
        ),
        _raw_code("embedded-modules", embedded_src),
        _raw_code("run-v7-econ-eval", run_cell),
    ]
    return _make_notebook(cells)


def build_train_eval_onpolicy_notebook() -> dict:
    embedded_src = _load_embedded_sources()
    bootstrap = _bootstrap_runtime_snippet("_thermal_v7_econ_onpolicy_runtime")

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
            import thermal_v7_econ

            v7_opts = thermal_v7_econ.V7EconOptions(**V7_ECON_OVERRIDES)
            train_scenarios = (
                thermal_ridge.TRAIN_SMOKE_2_SCENARIOS if RUN_MODE == 'smoke' else thermal_ridge.TRAIN_20_SCENARIOS
            )
            eval_scenarios = (
                thermal_ridge.HOLDOUT_SMOKE_2_SCENARIOS if RUN_MODE == 'smoke' else thermal_ridge.HOLDOUT_10_SCENARIOS
            )
            steps = SMOKE_STEPS if RUN_MODE == 'smoke' else HORIZON_STEPS
            purge = 4 if RUN_MODE == 'smoke' else 288

            col_report = thermal_v7_econ.collect_v7_econ_rollouts(
                comp_dir=COMP_DIR,
                output_dir=OUTPUT_DIR / 'collect',
                v7_options=v7_opts,
                economic_overrides=ECONOMIC_OVERRIDES,
                scenarios=train_scenarios,
                steps=steps,
                seed=SIMULATION_SEED,
                resume=RESUME,
                num_workers=NUM_WORKERS,
            )
            print(
                f"Collected {col_report['num_scenarios']} V7-Econ train rollouts | "
                f"mean_train_score={col_report['mean_train_score']:.6f} | "
                f"mean_r_free_mae={col_report['mean_r_free_mae_k']:.4f}K"
            )

            trn_report = thermal_v7_econ.train_v7_econ_residual_ridge(
                rollouts_dir=col_report['rollouts_root'],
                output_dir=OUTPUT_DIR / 'train',
                expected_steps=steps,
                feature_version=FEATURE_VERSION,
                regime_mode=REGIME_MODE,
                alpha=RIDGE_ALPHA,
                residual_scale=RESIDUAL_SCALE,
                max_delta_k=MAX_DELTA_K,
                purge_steps=purge,
            )
            print(
                f"Trained On-Policy V7-Econ Ridge | SHA={trn_report['model_sha256']} | "
                f"Val R2={trn_report['val_metrics']['r2']:.4f} | "
                f"Val MAE={trn_report['val_metrics']['mae']:.4f}K"
            )

            eval_specs = [
                {
                    'name': 'v7_econ_no_ridge',
                    'use_model': False,
                    'residual_scale': 0.0,
                    'max_delta_k': None,
                    'economic_overrides': ECONOMIC_OVERRIDES,
                    'v7_options': v7_opts.to_dict(),
                },
                {
                    'name': 'v7_econ_onpolicy_s100',
                    'use_model': True,
                    'residual_scale': 1.00,
                    'max_delta_k': 0.75,
                    'economic_overrides': ECONOMIC_OVERRIDES,
                    'v7_options': v7_opts.to_dict(),
                },
                {
                    'name': 'v7_econ_onpolicy_s125',
                    'use_model': True,
                    'residual_scale': 1.25,
                    'max_delta_k': 1.00,
                    'economic_overrides': ECONOMIC_OVERRIDES,
                    'v7_options': v7_opts.to_dict(),
                },
            ]
            ev_report = thermal_v7_econ.run_v7_econ_evaluation(
                comp_dir=COMP_DIR,
                model_path=trn_report['model_path'],
                output_dir=OUTPUT_DIR / 'eval',
                specs=eval_specs,
                scenarios=eval_scenarios,
                steps=steps,
                seed=SIMULATION_SEED,
                resume=RESUME,
                num_workers=NUM_WORKERS,
                expected_model_sha256=trn_report['model_sha256'],
            )
            for rank, s in enumerate(ev_report['summaries'], start=1):
                print(
                    f"#{rank} {s['policy']:24s} | score={s['mean_score']:.6f} | "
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
            # 11 — Gen-4A (Ridge V7-Econ): Thu Rollout + Train On-Policy + Eval 10 Holdout

            Chạy sau khi đã chốt tổ hợp M1–M6 thắng nhất ở notebook `11_eval_ridge_v7_econ_ablation.ipynb`:
            1. Thu 20 tập train (`buildings 1, 2, 4, 5`, 0% leakage) đúng phân phối của `EconVacancyThermalPolicy`.
            2. Train On-Policy 4-Way Residual-Load Ridge (`zone-v2-linear`, `alpha=5e4`, temporal purge `288`).
            3. Đối chứng vòng kín trên 10 Holdout (`buildings 7, 8`, 4 CPU song song) và xuất `thermal_residual_ridge.npz` + SHA-256 cho submission.
            """,
        ),
        _code(
            "parameters",
            """
            import os
            from pathlib import Path
            import sys

            for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
                os.environ[key] = '1'
            os.environ['MPLBACKEND'] = 'Agg'

            INPUT_ROOT = Path('/kaggle/input')
            WORK_ROOT = Path('/kaggle/working')
            COMP_DIR = INPUT_ROOT / 'competitions/neurips-2026-smart-buildings'

            EXPERIMENT_ID = 'ridge-v7-econ-onpolicy'
            RUN_MODE = 'full'          # 'smoke' (2x288) | 'full' (20 train + 10 holdout x 8640)
            RESUME = True
            NUM_WORKERS = 4

            V7_ECON_OVERRIDES = {}     # Mặc định bật đủ M1–M6; cập nhật theo kết quả Ablation Train5
            ECONOMIC_OVERRIDES = {'comfort_margin': 0.05, 'vacancy_grace_steps': 6}
            FEATURE_VERSION = 'zone-v2-linear'
            REGIME_MODE = 'comfort_hc'
            RIDGE_ALPHA = 50000.0
            RESIDUAL_SCALE = 1.00
            MAX_DELTA_K = 0.75

            HORIZON_STEPS = 8640
            SMOKE_STEPS = 288
            SIMULATION_SEED = 42

            OUTPUT_DIR = WORK_ROOT / EXPERIMENT_ID
            print('EXPERIMENT_ID:', EXPERIMENT_ID, '| RUN_MODE:', RUN_MODE, '| OUTPUT_DIR:', OUTPUT_DIR)
            """,
        ),
        _raw_code("embedded-modules", embedded_src),
        _raw_code("run-v7-econ-onpolicy", run_cell),
    ]
    return _make_notebook(cells)


def build_submission_v7_econ_notebook(
    *,
    expected_model_sha256: str = DEFAULT_V6_CHAMPION_SHA256,
    residual_scale: float = 1.0,
    max_delta_k: float = 0.75,
    vacancy_grace_steps: int = 6,
    comfort_margin: float = 0.05,
) -> dict:
    embedded_src = _load_embedded_sources()
    bootstrap = _bootstrap_runtime_snippet("_thermal_v7_econ_sub_runtime")

    policy_header = dedent(
        f"""
        from pathlib import Path
        import sys

        INPUT_ROOT = Path('/kaggle/input')
        WORK_ROOT = Path('/kaggle/working')
        MODEL_PATH = None
        EXPECTED_MODEL_SHA256 = {expected_model_sha256!r}

        # Nút cấu hình Gen-4A (cập nhật đúng tổ hợp thắng nhất từ Notebook 11 Ablation):
        RESIDUAL_SCALE = {residual_scale!r}
        MAX_DELTA_K = {max_delta_k!r}
        VACANCY_GRACE_STEPS = {vacancy_grace_steps!r}
        COMFORT_MARGIN = {comfort_margin!r}
        V7_ECON_OPTIONS = {{
            'use_reward_aligned_cost': True,   # M1
            'energy_cost_scale': 1.0,
            'use_2d_pressure_opt': True,       # M2
            'use_dynamic_boiler': True,        # M3
            'use_winter_pulse_coast': True,    # M4
            'pulse_charge_k': 0.60,
            'use_asymmetric_vacancy': True,    # M5
            'afternoon_departure_grace_steps': 1,
            'holiday_grace_steps': 3,
            'morning_arrival_grace_steps': 6,
            'use_end_of_day_coasting': True,   # M6
        }}
        """
    ).strip()

    policy_footer = (
        bootstrap
        + "\n\n"
        + dedent(
            """
            import thermal_ridge
            import thermal_v7_econ

            def resolve_submission_artifacts():
                model_file = None
                if float(RESIDUAL_SCALE) > 0.0:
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
                policy_cls = thermal_v7_econ.build_v7_econ_policy_class(
                    model_path=model_file,
                    expected_model_sha256=EXPECTED_MODEL_SHA256 if model_file is not None else None,
                    v7_options=V7_ECON_OPTIONS,
                    economic_overrides=econ_overrides,
                    residual_scale_override=float(RESIDUAL_SCALE),
                    max_delta_k_override=float(MAX_DELTA_K),
                    policy_name='ridge_v7_econ_submission',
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
            # 11 — Submission: Gen-4A Ridge V7-Econ (`EconVacancyThermalPolicy` M1–M6 + 4-Way Residual-Load Ridge)

            - **Hỗ trợ cả Zero-Shot** (gắn output Notebook `10` chứa `thermal_residual_ridge.npz` SHA `ac904116...`) **lẫn On-Policy** (gắn output Notebook `11_train_eval`).
            - **Cấu hình Kaggle bắt buộc:** `Accelerator: None (CPU)`, **`Internet: Off`**.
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
                    zone_count = len(building_meta_data.get('zone_temp_indices', self._controller.policy_zone_ids))
                    model_label = _MODEL_FILE.name if _MODEL_FILE is not None else 'no-ridge'
                    print(
                        f'Loaded {model_label} (Gen-4A V7-Econ | sha={self._controller.v7.sha256()[:10]} | '
                        f'scale={self._controller.residual_scale:g} | max_d={self._controller.max_delta_k:g}K) | '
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


def write_all_v7_econ_notebooks() -> tuple[Path, Path, Path]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pairs = (
        (EVAL_ABLATION_PATH, build_eval_ablation_notebook()),
        (TRAIN_EVAL_ONPOLICY_PATH, build_train_eval_onpolicy_notebook()),
        (SUBMISSION_V7_ECON_PATH, build_submission_v7_econ_notebook()),
    )
    for path, nb in pairs:
        path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print("Wrote", path)
    return EVAL_ABLATION_PATH, TRAIN_EVAL_ONPOLICY_PATH, SUBMISSION_V7_ECON_PATH


if __name__ == "__main__":
    write_all_v7_econ_notebooks()
