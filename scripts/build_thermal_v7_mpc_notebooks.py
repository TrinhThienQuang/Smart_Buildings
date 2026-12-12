"""Generate standalone Kaggle (`Internet: Off`) notebooks for Gen-4B / Ridge V7-MPC.

Produces three pure-NumPy notebooks in `notebooks/ridge/07_ridge_v7_mpc/`:
1. `12_eval_ridge_v7_mpc.ipynb`:
   Evaluates Gen-4B Receding-Horizon 1D-DP Economic MPC (6h TOU/Carbon lookahead)
   head-to-head against Gen-4A (`v7a_econ_ref`) on `train5` or `holdout10` across 4 CPUs.
2. `12_train_multi_horizon_ridge.ipynb`:
   Trains M7 `MultiHorizonResidualRidgeModel` (4-Way Regime Ridge predicting 10m/30m/1h/2h
   drift, pure NumPy `.npz`) on 20 training rollouts (~2 min CPU, `Internet: Off`).
3. `12_submission_ridge_v7_mpc.ipynb`:
   Standalone Kaggle submission notebook (`Internet: Off`, CPU) for Gen-4B Ridge V7-MPC.
"""

from __future__ import annotations

import json
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "notebooks/ridge/07_ridge_v7_mpc"
EVAL_MPC_PATH = OUT_DIR / "12_eval_ridge_v7_mpc.ipynb"
TRAIN_MH_PATH = OUT_DIR / "12_train_multi_horizon_ridge.ipynb"
SUBMISSION_MPC_PATH = OUT_DIR / "12_submission_ridge_v7_mpc.ipynb"

DEFAULT_V6_CHAMPION_SHA256 = "ac904116f4d7de271ffb94815570a79f8c1ef432a816fc44a053731f4b7161d0"

EMBEDDED_V7_MPC_MODULES: tuple[tuple[str, str, str], ...] = (
    ("ZONE_BASELINE_SOURCE", "zone_baseline.py", "smart_buildings/learning/zone_baseline.py"),
    ("ROLLOUT_DATASET_SOURCE", "rollout_dataset.py", "smart_buildings/learning/rollout_dataset.py"),
    ("THERMAL_TEACHER_SOURCE", "thermal_teacher.py", "smart_buildings/learning/thermal_teacher.py"),
    ("THERMAL_RIDGE_SOURCE", "thermal_ridge.py", "smart_buildings/learning/thermal_ridge.py"),
    ("VACANCY_TEACHER_SOURCE", "vacancy_teacher.py", "smart_buildings/learning/vacancy_teacher.py"),
    ("THERMAL_V6_SOURCE", "thermal_v6.py", "smart_buildings/learning/thermal_v6.py"),
    ("THERMAL_V7_ECON_SOURCE", "thermal_v7_econ.py", "smart_buildings/learning/thermal_v7_econ.py"),
    ("THERMAL_V7_MPC_SOURCE", "thermal_v7_mpc.py", "smart_buildings/learning/thermal_v7_mpc.py"),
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
    for var_name, _filename, rel_path in EMBEDDED_V7_MPC_MODULES:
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
    for var_name, filename, _rel_path in EMBEDDED_V7_MPC_MODULES:
        lines.append(
            f"(RUNTIME_DIR / {filename!r}).write_text({var_name}, encoding='utf-8', newline='\\n')"
        )
    lines.append("if str(RUNTIME_DIR) not in sys.path:")
    lines.append("    sys.path.insert(0, str(RUNTIME_DIR))")
    return "\n".join(lines)


def build_eval_mpc_notebook() -> dict:
    embedded_src = _load_embedded_sources()
    bootstrap = _bootstrap_runtime_snippet("_thermal_v7_mpc_eval_runtime")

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
            import thermal_v7_mpc

            model_file = None
            if MODEL_PATH is not None:
                model_file = Path(MODEL_PATH).resolve()
            else:
                all_npz = sorted(INPUT_ROOT.rglob('thermal_residual_ridge.npz'))
                if EXPECTED_MODEL_SHA256:
                    matched = [p for p in all_npz if thermal_ridge.sha256_file(p) == EXPECTED_MODEL_SHA256]
                    if matched:
                        model_file = matched[0]
                elif len(all_npz) == 1:
                    model_file = all_npz[0]

            mh_file = None
            if MULTI_HORIZON_PATH is not None:
                mh_file = Path(MULTI_HORIZON_PATH).resolve()
            else:
                mh_list = sorted(INPUT_ROOT.rglob('multi_horizon_ridge.npz'))
                if len(mh_list) == 1:
                    mh_file = mh_list[0]

            print('1-step Residual Ridge:', model_file)
            print('Multi-Horizon Ridge:  ', mh_file)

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
                list(thermal_v7_mpc.DEFAULT_V7_MPC_EVAL_SPECS)
                if EVAL_SPECS is None
                else list(EVAL_SPECS)
            )
            report = thermal_v7_mpc.run_v7_mpc_evaluation(
                comp_dir=COMP_DIR,
                model_path=model_file,
                multi_horizon_model_path=mh_file,
                output_dir=OUTPUT_DIR,
                specs=specs,
                scenarios=scenarios,
                steps=steps,
                seed=SIMULATION_SEED,
                resume=RESUME_FROM_RECEIPTS,
                num_workers=NUM_WORKERS,
                expected_model_sha256=EXPECTED_MODEL_SHA256 if model_file is not None else None,
            )

            print('\\n=== GEN-4B / RIDGE V7-MPC LEADERBOARD ===')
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
            # 12 — Gen-4B (Ridge V7-MPC): Đối chứng TOU/Carbon Economic 1D-DP MPC (6h Lookahead)

            Kiểm chứng tầng 3 **Receding-Horizon Economic MPC** (`solve_ahu_economic_mpc_dp`, giải 1D Dynamic Programming trên cửa sổ 6 giờ = 12 khối × 30 phút) so với mốc Gen-4A (`v7a_econ_ref`):
            - Tự động tích lạnh sâu ở giờ điện rẻ/carbon thấp (`16–18¢`, OAT mát) và thả trôi qua giờ cao điểm (`12h–18h`, `20¢`, `104.7 kg/MWh`) trên **mọi khí hậu**.
            - Tích hợp mô hình **2-State RC Thermal Mass** + dự báo OAT nhân quả 24h (`DiurnalOATForecaster`) + tùy chọn **Multi-Horizon Residual Ridge** (`multi_horizon_ridge.npz`).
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

            EXPERIMENT_ID = 'ridge-v7-mpc-eval'
            EVAL_PANEL = 'train5'      # 'smoke' (2x288) | 'train5' (5x8640) | 'holdout10' (10x8640)
            RESUME_FROM_RECEIPTS = True
            NUM_WORKERS = 4

            MODEL_PATH = None
            EXPECTED_MODEL_SHA256 = {DEFAULT_V6_CHAMPION_SHA256!r}
            MULTI_HORIZON_PATH = None  # Tùy chọn: gắn Output Notebook 12_train_multi_horizon_ridge
            EVAL_SPECS = None

            HORIZON_STEPS = 8640
            SMOKE_STEPS = 288
            SIMULATION_SEED = 42

            OUTPUT_DIR = WORK_ROOT / EXPERIMENT_ID
            print('EXPERIMENT_ID:', EXPERIMENT_ID, '| EVAL_PANEL:', EVAL_PANEL, '| OUTPUT_DIR:', OUTPUT_DIR)
            """,
        ),
        _raw_code("embedded-modules", embedded_src),
        _raw_code("run-v7-mpc-eval", run_cell),
    ]
    return _make_notebook(cells)


def build_train_mh_notebook() -> dict:
    embedded_src = _load_embedded_sources()
    bootstrap = _bootstrap_runtime_snippet("_thermal_v7_mh_train_runtime")

    run_cell = (
        bootstrap
        + "\n\n"
        + dedent(
            """
            import thermal_v7_mpc

            if ROLLOUTS_DIR is not None:
                rollouts_root = Path(ROLLOUTS_DIR).resolve()
            else:
                manifests = sorted(INPUT_ROOT.rglob('collection_manifest.json'))
                if not manifests:
                    raise FileNotFoundError(f'No collection_manifest.json under {INPUT_ROOT}')
                rollouts_root = manifests[0].parent

            print('Training Multi-Horizon Residual Ridge from:', rollouts_root)
            report = thermal_v7_mpc.train_multi_horizon_residual_ridge(
                rollouts_dir=rollouts_root,
                output_dir=OUTPUT_DIR,
                expected_policy=EXPECTED_POLICY_KEY,
                expected_steps=EXPECTED_STEPS,
                horizons_steps=HORIZONS_STEPS,
                feature_version=FEATURE_VERSION,
                regime_mode=REGIME_MODE,
                alpha=RIDGE_ALPHA,
                max_delta_k=MAX_DELTA_K,
                purge_steps=PURGE_STEPS,
                stride=STRIDE,
            )
            print('Saved:', report['model_path'])
            print('SHA-256:', report['model_sha256'])
            for h_key, m in report['per_horizon_metrics'].items():
                print(f"  {h_key:4s} | Val MAE={m['mae']:.4f}K | Val RMSE={m['rmse']:.4f}K | Val R2={m['r2']:.4f}")
            """
        ).strip()
        + "\n"
    )

    cells = [
        _md(
            "intro",
            """
            # 12 — Gen-4B (M7): Huấn luyện Multi-Horizon Residual Ridge (`10m / 30m / 1h / 2h`)

            - Train thuần NumPy (~2 phút CPU, **`Internet: Off`**) trên 20 tập rollout train sẵn có (`vacancy_teacher` từ Notebook `10_collect` hoặc `v7_econ_teacher` từ Notebook `11_train_eval`).
            - Xuất artifact `multi_horizon_ridge.npz` (`allow_pickle=False`) dùng cho Notebook `12_eval_ridge_v7_mpc.ipynb` và `12_submission_ridge_v7_mpc.ipynb`.
            """,
        ),
        _code(
            "parameters",
            """
            from pathlib import Path
            import sys

            INPUT_ROOT = Path('/kaggle/input')
            WORK_ROOT = Path('/kaggle/working')

            EXPERIMENT_ID = 'ridge-v7-multi-horizon-train'
            ROLLOUTS_DIR = None
            EXPECTED_POLICY_KEY = 'vacancy_teacher'  # hoặc 'v7_econ_teacher' nếu gắn rollout Gen-4A
            EXPECTED_STEPS = 8640
            HORIZONS_STEPS = (2, 6, 12, 24)          # 10m, 30m, 1h, 2h
            FEATURE_VERSION = 'zone-v2-linear'
            REGIME_MODE = 'comfort_hc'
            RIDGE_ALPHA = 50000.0
            MAX_DELTA_K = 1.5
            PURGE_STEPS = 288
            STRIDE = 2

            OUTPUT_DIR = WORK_ROOT / EXPERIMENT_ID
            """,
        ),
        _raw_code("embedded-modules", embedded_src),
        _raw_code("run-mh-train", run_cell),
    ]
    return _make_notebook(cells)


def build_submission_mpc_notebook(
    *,
    expected_model_sha256: str = DEFAULT_V6_CHAMPION_SHA256,
) -> dict:
    embedded_src = _load_embedded_sources()
    bootstrap = _bootstrap_runtime_snippet("_thermal_v7_mpc_sub_runtime")

    policy_header = dedent(
        f"""
        from pathlib import Path
        import sys

        INPUT_ROOT = Path('/kaggle/input')
        WORK_ROOT = Path('/kaggle/working')
        MODEL_PATH = None
        EXPECTED_MODEL_SHA256 = {expected_model_sha256!r}
        MULTI_HORIZON_PATH = None
        EXPECTED_MH_SHA256 = None

        RESIDUAL_SCALE = 1.0
        MAX_DELTA_K = 0.75
        VACANCY_GRACE_STEPS = 6
        COMFORT_MARGIN = 0.05
        V7_ECON_OPTIONS = {{
            'use_reward_aligned_cost': True,
            'energy_cost_scale': 1.0,
            'use_2d_pressure_opt': True,
            'use_dynamic_boiler': True,
            'use_winter_pulse_coast': True,
            'pulse_charge_k': 0.60,
            'use_asymmetric_vacancy': True,
            'use_end_of_day_coasting': True,
        }}
        V7_MPC_OPTIONS = {{
            'use_economic_mpc': True,
            'horizon_blocks': 12,
            'block_steps': 6,
            'replan_interval_steps': 3,
            'mpc_blend': 0.85,
            'mpc_precool_max_depth_k': 2.4,
            'mpc_preheat_max_boost_k': 1.2,
            'energy_cost_scale': 1.0,
        }}
        """
    ).strip()

    policy_footer = (
        bootstrap
        + "\n\n"
        + dedent(
            """
            import thermal_ridge
            import thermal_v7_mpc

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

                mh_file = None
                if MULTI_HORIZON_PATH is not None:
                    mh_file = Path(MULTI_HORIZON_PATH).resolve()
                else:
                    mh_list = sorted(INPUT_ROOT.rglob('multi_horizon_ridge.npz'))
                    if EXPECTED_MH_SHA256:
                        matched_mh = [p for p in mh_list if thermal_ridge.sha256_file(p) == EXPECTED_MH_SHA256]
                        if matched_mh:
                            mh_file = matched_mh[0]
                    elif len(mh_list) == 1:
                        mh_file = mh_list[0]

                econ_overrides = {
                    'vacancy_grace_steps': int(VACANCY_GRACE_STEPS),
                    'comfort_margin': float(COMFORT_MARGIN),
                }
                policy_cls = thermal_v7_mpc.build_v7_mpc_policy_class(
                    model_path=model_file,
                    expected_model_sha256=EXPECTED_MODEL_SHA256 if model_file is not None else None,
                    multi_horizon_model_path=mh_file,
                    expected_mh_sha256=EXPECTED_MH_SHA256 if mh_file is not None else None,
                    v7_options=V7_ECON_OPTIONS,
                    mpc_options=V7_MPC_OPTIONS,
                    economic_overrides=econ_overrides,
                    residual_scale_override=float(RESIDUAL_SCALE),
                    max_delta_k_override=float(MAX_DELTA_K),
                    policy_name='ridge_v7_mpc_submission',
                )
                return model_file, mh_file, policy_cls
            """
        ).strip()
    )

    policy_cell_text = policy_header + "\n\n" + embedded_src + "\n" + policy_footer + "\n"

    cells = [
        _md(
            "intro",
            """
            # 12 — Submission: Gen-4B Ridge V7-MPC (Multi-Horizon Ridge + 6h TOU/Carbon Economic 1D-DP MPC)

            - **Cấu hình Kaggle bắt buộc:** `Accelerator: None (CPU)`, **`Internet: Off`**.
            - Hoạt động ngay với artifact 1-step `thermal_residual_ridge.npz` (từ Notebook `10` hoặc `11_train_eval`) và tự động kích hoạt thêm `multi_horizon_ridge.npz` nếu gắn Output Notebook `12_train_multi_horizon_ridge`.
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
            _MODEL_FILE, _MH_FILE, _POLICY_CLS = resolve_submission_artifacts()


            class TransferPolicy(smart_buildings_inference_server.Policy):
                def __init__(self, building_meta_data, action_spec):
                    super().__init__(building_meta_data, action_spec)
                    self._controller = _POLICY_CLS(building_meta_data, action_spec)
                    zone_count = len(building_meta_data.get('zone_temp_indices', self._controller.policy_zone_ids))
                    print(
                        f'Loaded Gen-4B V7-MPC (res={_MODEL_FILE.name if _MODEL_FILE else "none"} | '
                        f'mh={_MH_FILE.name if _MH_FILE else "none"} | '
                        f'H={self._controller.mpc.horizon_blocks}x{self._controller.mpc.block_steps*5}m) | '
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


def write_all_v7_mpc_notebooks() -> tuple[Path, Path, Path]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pairs = (
        (EVAL_MPC_PATH, build_eval_mpc_notebook()),
        (TRAIN_MH_PATH, build_train_mh_notebook()),
        (SUBMISSION_MPC_PATH, build_submission_mpc_notebook()),
    )
    for path, nb in pairs:
        path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print("Wrote", path)
    return EVAL_MPC_PATH, TRAIN_MH_PATH, SUBMISSION_MPC_PATH


if __name__ == "__main__":
    write_all_v7_mpc_notebooks()
