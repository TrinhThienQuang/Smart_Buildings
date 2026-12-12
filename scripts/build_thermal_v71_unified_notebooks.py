"""Generate standalone Kaggle (`Internet: Off`) notebooks for Ridge V7.1 Unified (`~0.0097–0.0098` LB).

Produces three pure-NumPy notebooks in `notebooks/ridge/08_ridge_v71_unified/`:
1. `13_eval_ridge_v71_unified.ipynb`:
   Evaluates the clean 8-config V7.1 stacked ladder (`v6_baseline_ref` -> `M1+ + M3` ->
   `+ M9 AlignedBand` -> `+ M10 DeepHeating/OptimumStart (r=8.5 & 11.5)` ->
   `+ M8-Cool Cooling-Only 6h MPC (bal & strong)` -> `+ clean scale=1.15`) on
   `train5` (40 eps, ~2.2h on 4 CPUs) or `holdout10` (80 eps) with Zero-Shot or On-Policy Ridge.
2. `13_train_onpolicy_ridge_v71.ipynb`:
   All-in-one On-Policy Collector (20 train scenarios on `buildings 1, 2, 4, 5` — 0% holdout
   leakage) + Dual-Model Trainer (1-step 4-Way Residual-Load Ridge `r_free` + M7 Multi-Horizon
   Residual Ridge `10m/30m/1h/2h`), with optional immediate `holdout10` verification.
3. `13_submission_ridge_v71_unified.ipynb`:
   Official Kaggle submission notebook (`Internet: Off`, CPU, pure NumPy) for Ridge V7.1 Unified.
"""

from __future__ import annotations

import json
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "notebooks/ridge/08_ridge_v71_unified"
EVAL_V71_PATH = OUT_DIR / "13_eval_ridge_v71_unified.ipynb"
TRAIN_V71_PATH = OUT_DIR / "13_train_onpolicy_ridge_v71.ipynb"
SUBMISSION_V71_PATH = OUT_DIR / "13_submission_ridge_v71_unified.ipynb"
README_V71_PATH = OUT_DIR / "README.md"

DEFAULT_V6_CHAMPION_SHA256 = "ac904116f4d7de271ffb94815570a79f8c1ef432a816fc44a053731f4b7161d0"
DEFAULT_V71_ONPOLICY_CHAMPION_SHA256 = "b30faad32347069a903ef68df189935b7895aae8f5b5e91f5dd6ae5419fa3cea"

EMBEDDED_V71_MODULES: tuple[tuple[str, str, str], ...] = (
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
    for var_name, _filename, rel_path in EMBEDDED_V71_MODULES:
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
    for var_name, filename, _rel_path in EMBEDDED_V71_MODULES:
        lines.append(
            f"(RUNTIME_DIR / {filename!r}).write_text({var_name}, encoding='utf-8', newline='\\n')"
        )
    lines.append("if str(RUNTIME_DIR) not in sys.path:")
    lines.append("    sys.path.insert(0, str(RUNTIME_DIR))")
    return "\n".join(lines)


def build_eval_v71_unified_notebook() -> dict:
    embedded_src = _load_embedded_sources()
    bootstrap = _bootstrap_runtime_snippet("_thermal_v71_eval_runtime")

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
                    else:
                        available = {str(p): thermal_ridge.sha256_file(p) for p in all_npz}
                        raise FileNotFoundError(
                            f'Expected SHA {EXPECTED_MODEL_SHA256} not found. Available: {available}'
                        )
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

            if EVAL_SPECS is not None:
                specs = list(EVAL_SPECS)
            elif EVAL_PANEL == 'holdout10':
                specs = list(thermal_v7_mpc.DEFAULT_V71_HOLDOUT_TOP4_SPECS)
            else:
                specs = list(thermal_v7_mpc.DEFAULT_V71_UNIFIED_EVAL_SPECS)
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

            print('\\n=== RIDGE V7.1 UNIFIED LEADERBOARD ===')
            for rank, s in enumerate(report['summaries'], start=1):
                delta_txt = 'ref' if s['delta_vs_ref_pct'] is None else f"{s['delta_vs_ref_pct']:+.2f}%"
                wins_txt = '-' if s['wins_vs_ref'] is None else f"{s['wins_vs_ref']}/{s['num_scenarios']}"
                print(
                    f"#{rank} {s['policy']:26s} | score={s['mean_score']:.6f} "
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
            # 13 — Ridge V7.1 Unified Ablation

            **Nền tảng giữ nguyên từ bản V6 (`Ridge Thermal Vacancy`):** `VacancyAwareThermalPolicy` (`vacancy_grace_steps=6`, `comfort_margin=0.05`) kết hợp mô hình `4-Way Residual-Load Ridge` (`zone-v2-linear`, `scale=1.0`, `max_delta_k=0.75K`, Zero-Shot).

            **5 điểm bổ sung mới so với bản V6:**
            1. **Hàm chi phí khớp reward simulator + điện bơm nước nóng (Exact Reward-Aligned Cost + Pump Power):** thay trọng số chi phí cố định của V6 bằng trọng số biên đúng theo simulator (`80 kW/AHU` điện, `205 kW/AHU` gas, `COP=3.5`), biểu giá điện PG&E theo giờ (`16/18/20¢/kWh`), cường độ carbon theo giờ (`87.8–104.7 kg/MWh`), bổ sung công suất điện bơm nước nóng và đối chiếu chế độ tuần hoàn tối thiểu `recirc=0.7`.
            2. **Hạ nhiệt bình nước nóng khi không có người (Dynamic Boiler Tank):** tự động hạ setpoint bình đun từ `350 K` xuống `310 K` vào ban đêm hoặc khi tòa nhà trống để giảm thất thoát nhiệt thân bình, và nạp nóng trước `1h` so với chu kỳ hồi nhiệt buổi sáng.
            3. **Đồng bộ dải nhiệt độ ở biên đóng/mở lịch (AlignedBand):** khắc phục lỗi trễ 1 bước (1-step lag) của cảm biến setpoint tại đúng bước chuyển trạng thái mở cửa và đóng cửa (học offset từng phòng từ các bước ổn định, không thay đổi `obs`/`history`).
            4. **Hạ sàn sưởi đêm sâu (`30K`) + Khởi động sưởi buổi sáng thích ứng (Deep Heating Setback + Adaptive Optimum-Start Ramp):** sau khi học được giờ mở cửa `opening_phase`, hạ sàn sưởi ban đêm từ `274 K` xuống `259 K`; buổi sáng thay vì bật sưởi cứng trước 60 phút ở `comfort_soon`, tính dốc hồi nhiệt thích ứng theo độ lạnh thực tế từng phòng (lạnh sâu hồi mượt 2–3h, lạnh nhẹ lùi khởi động sát giờ mở cửa, tự bỏ qua ngày lễ khi `comfort_soon=0`).
            5. **Điều khiển dự báo kinh tế 6 giờ chỉ cho làm mát (Cooling-Only 6h TOU/Carbon Economic MPC):** giải quy hoạch động 1D trên cửa sổ 6 giờ (12 khối × 30 phút) để tích lạnh trước giờ cao điểm (`12h–18h`) khi nhiệt độ ngoài trời 24h gần nhất `>= 24°C` (`297.15 K`, đúng trần làm mát để không bật nhầm ở mùa đông/chuyển mùa như Denver); tắt hẳn nhánh tiền sưởi (`preheat=0`).

            **Các cấu hình đối chứng:**
            - `EVAL_PANEL = 'train5'`: tự chạy đủ 8 cấu hình xếp tầng.
            - `EVAL_PANEL = 'holdout10'`: tự chạy **4 cấu hình dẫn đầu**:
              1. `v6_baseline_ref`: mốc V6 (`0.00754` CV10 / `0.01018` LB)
              2. `v71_plus_deepheat_r85`: V6 + Hàm chi phí/bơm + Bình nóng động + `AlignedBand` + Sưởi đêm `30K` & hồi nhiệt thích ứng (`8.5 K/h`)
              3. `v71_full_coolmpc_bal`: thêm Cooling-Only 6h MPC (`>= 24°C`)
              4. `v71_full_coolmpc_bal_s115`: thêm `energy_cost_scale=1.15` trên nền sạch
            - **Input cần gắn:** (1) `Smart Buildings Competition`, (2) Output của Notebook `10` (`Ridge Thermal Vacancy Train/Eval`) chứa `thermal_residual_ridge.npz` (`SHA ac904116...`).
            - **Cấu hình Kaggle bắt buộc:** `Accelerator: None (CPU)`, **`Internet: Off`**.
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

            EXPERIMENT_ID = 'ridge-v71-unified-eval'
            EVAL_PANEL = 'holdout10'   # 'smoke' (2x288) | 'train5' (8x5=40 eps) | 'holdout10' (top 4x10=40 eps)
            RESUME_FROM_RECEIPTS = True
            NUM_WORKERS = 4

            MODEL_PATH = None
            EXPECTED_MODEL_SHA256 = {DEFAULT_V6_CHAMPION_SHA256!r}
            MULTI_HORIZON_PATH = None  # Tùy chọn: gắn Output Notebook 13_train_onpolicy_ridge_v71
            EVAL_SPECS = None          # None: tự chọn 8 cấu hình (train5) hoặc top 4 (holdout10)

            HORIZON_STEPS = 8640
            SMOKE_STEPS = 288
            SIMULATION_SEED = 42

            OUTPUT_DIR = WORK_ROOT / EXPERIMENT_ID
            print('EXPERIMENT_ID:', EXPERIMENT_ID, '| EVAL_PANEL:', EVAL_PANEL, '| OUTPUT_DIR:', OUTPUT_DIR)
            """,
        ),
        _raw_code("embedded-modules", embedded_src),
        _raw_code("run-v71-eval", run_cell),
    ]
    return _make_notebook(cells)


def build_train_onpolicy_v71_notebook() -> dict:
    embedded_src = _load_embedded_sources()
    bootstrap = _bootstrap_runtime_snippet("_thermal_v71_train_runtime")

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
            import json
            import thermal_ridge
            import thermal_v7_econ
            import thermal_v7_mpc

            v7_opts = thermal_v7_econ.V7EconOptions.v71_clean(
                use_aligned_band=True,
                use_deep_heating_recovery=True,
                deep_heating_setback_k=float(DEEP_HEATING_SETBACK_K),
                heat_ramp_rate_k_per_hr=float(HEAT_RAMP_RATE_K_PER_HR),
                heat_lead_hours=float(HEAT_LEAD_HOURS),
                adaptive_comfort_soon_heat=True,
                energy_cost_scale=float(ENERGY_COST_SCALE),
            )
            econ_ov = {
                'comfort_margin': float(COMFORT_MARGIN),
                'vacancy_grace_steps': int(VACANCY_GRACE_STEPS),
            }

            collect_scenarios = (
                thermal_ridge.TRAIN_SMOKE_2_SCENARIOS if RUN_MODE == 'smoke' else thermal_ridge.TRAIN_20_SCENARIOS
            )
            collect_steps = SMOKE_STEPS if RUN_MODE == 'smoke' else HORIZON_STEPS

            rollouts_data_dir = None
            if PRECOLLECTED_ROLLOUTS_DIR is not None:
                rollouts_data_dir = Path(PRECOLLECTED_ROLLOUTS_DIR).resolve()
            else:
                # Tự động tái dùng 20 rollout V7.1 đã thu xong nếu gắn Output lần chạy trước vào Input!
                found_manifests = sorted(
                    p.parent for p in INPUT_ROOT.rglob('collection_manifest.json')
                    if 'collected_v7_econ_train' in str(p.parent)
                )
                if found_manifests:
                    rollouts_data_dir = found_manifests[0]

            if rollouts_data_dir is not None and (rollouts_data_dir / 'collection_manifest.json').is_file():
                print(f'=== STEP 1: Reusing pre-collected V7.1 rollouts (0s): {rollouts_data_dir} ===')
            else:
                rollout_dir = OUTPUT_DIR / 'rollouts_v71_train20'
                print(f'=== STEP 1: Collecting {len(collect_scenarios)} On-Policy V7.1 train rollouts (0% holdout leakage) ===')
                manifest = thermal_v7_econ.collect_v7_econ_rollouts(
                    comp_dir=COMP_DIR,
                    output_dir=rollout_dir,
                    scenarios=collect_scenarios,
                    steps=collect_steps,
                    seed=SIMULATION_SEED,
                    v7_options=v7_opts,
                    economic_overrides=econ_ov,
                    resume=RESUME,
                    num_workers=NUM_WORKERS,
                )
                rollouts_data_dir = Path(manifest['rollouts_root'])
                print('Collected episodes:', len(manifest['episodes']), '| dir:', rollouts_data_dir)

            print('\\n=== STEP 2A: Training 1-Step 4-Way Residual-Load Ridge (r_free, zone-v2-linear) ===')
            train_out = OUTPUT_DIR / 'models_1step'
            train_report = thermal_v7_econ.train_v7_econ_residual_ridge(
                rollouts_dir=rollouts_data_dir,
                output_dir=train_out,
                expected_steps=collect_steps,
                feature_version='zone-v2-linear',
                regime_mode='comfort_hc',
                alpha=float(RIDGE_ALPHA),
                residual_scale=1.00,
                max_delta_k=0.75,
                purge_steps=min(288, max(12, collect_steps // 10)),
                stride=1,
            )
            vm = train_report['val_metrics']
            print(
                f"1-Step Model: {train_report['model_path']} | SHA: {train_report['model_sha256']} | "
                f"Val MAE={vm['mae']:.4f}K | Val RMSE={vm['rmse']:.4f}K | Val R2={vm['r2']:.4f}"
            )

            print('\\n=== STEP 2B: Training Multi-Horizon Residual Ridge (10m/30m/1h/2h) ===')
            mh_out = OUTPUT_DIR / 'model_multi_horizon'
            mh_report = thermal_v7_mpc.train_multi_horizon_residual_ridge(
                rollouts_dir=rollouts_data_dir,
                output_dir=mh_out,
                expected_policy=thermal_v7_econ.V7_ECON_POLICY_KEY,
                expected_steps=collect_steps,
                horizons_steps=(2, 6, 12, 24),
                feature_version='zone-v2-linear',
                regime_mode='comfort_hc',
                alpha=float(RIDGE_ALPHA),
                max_delta_k=1.5,
                purge_steps=min(288, max(12, collect_steps // 10)),
                stride=2,
            )
            print('Multi-Horizon Model:', mh_report['model_path'], '| SHA:', mh_report['model_sha256'])
            for h_key, m in mh_report['per_horizon_metrics'].items():
                print(f"  {h_key:4s} | Val MAE={m['mae']:.4f}K | Val RMSE={m['rmse']:.4f}K | Val R2={m['r2']:.4f}")

            if DO_HOLDOUT_EVAL:
                print('\\n=== STEP 3: Holdout10 Verification (V7.1 On-Policy + Cooling-Only MPC + Multi-Horizon) ===')
                eval_scenarios = (
                    thermal_ridge.HOLDOUT_SMOKE_2_SCENARIOS if RUN_MODE == 'smoke' else thermal_ridge.HOLDOUT_10_SCENARIOS
                )
                mpc_bal = thermal_v7_mpc.V7MPCOptions.v71_cooling_only(
                    mpc_blend=float(MPC_BLEND),
                    mpc_precool_max_depth_k=float(MPC_PRECOOL_MAX_DEPTH_K),
                    energy_cost_scale=float(ENERGY_COST_SCALE),
                    mpc_min_warm_oat_k=float(MPC_MIN_WARM_OAT_K),
                )
                eval_specs = [
                    {
                        'name': 'v71_no_ridge_ref',
                        'use_model': False,
                        'use_multi_horizon': False,
                        'residual_scale': 0.0,
                        'max_delta_k': None,
                        'economic_overrides': econ_ov,
                        'v7_options': v7_opts.to_dict(),
                        'mpc_options': mpc_bal.to_dict(),
                    },
                    {
                        'name': 'v71op_1step_s100_coolmpc',
                        'use_model': True,
                        'use_multi_horizon': False,
                        'residual_scale': 1.00,
                        'max_delta_k': 0.75,
                        'economic_overrides': econ_ov,
                        'v7_options': v7_opts.to_dict(),
                        'mpc_options': mpc_bal.to_dict(),
                    },
                    {
                        'name': 'v71op_1step_s100_coolmpc_mh',
                        'use_model': True,
                        'use_multi_horizon': True,
                        'residual_scale': 1.00,
                        'max_delta_k': 0.75,
                        'economic_overrides': econ_ov,
                        'v7_options': v7_opts.to_dict(),
                        'mpc_options': mpc_bal.to_dict(),
                    },
                    {
                        'name': 'v71op_1step_s125_coolmpc_mh',
                        'use_model': True,
                        'use_multi_horizon': True,
                        'residual_scale': 1.25,
                        'max_delta_k': 1.00,
                        'economic_overrides': econ_ov,
                        'v7_options': v7_opts.to_dict(),
                        'mpc_options': mpc_bal.to_dict(),
                    },
                ]
                eval_rep = thermal_v7_mpc.run_v7_mpc_evaluation(
                    comp_dir=COMP_DIR,
                    model_path=train_report['model_path'],
                    multi_horizon_model_path=mh_report['model_path'],
                    output_dir=OUTPUT_DIR / 'holdout10_eval',
                    specs=eval_specs,
                    scenarios=eval_scenarios,
                    steps=collect_steps,
                    seed=SIMULATION_SEED,
                    resume=RESUME,
                    num_workers=NUM_WORKERS,
                )
                for rank, s in enumerate(eval_rep['summaries'], start=1):
                    delta_txt = 'ref' if s['delta_vs_ref_pct'] is None else f"{s['delta_vs_ref_pct']:+.2f}%"
                    print(
                        f"#{rank} {s['policy']:28s} | score={s['mean_score']:.6f} ({delta_txt:7s}) | "
                        f"C={s['mean_comfort_regret']:.5f} E={s['mean_energy_cost']:.5f} Cb={s['mean_carbon_emission']:.5f}"
                    )
                print('\\n=== COPY-PASTE SHA-256 FOR 13_submission_ridge_v71_unified.ipynb ===')
                print('EXPECTED_MODEL_SHA256 =', repr(train_report['model_sha256']))
                print('EXPECTED_MH_SHA256    =', repr(mh_report['model_sha256']))
            """
        ).strip()
        + "\n"
    )

    cells = [
        _md(
            "intro",
            """
            # 13 — Train On-Policy Ridge V7.1 (Residual 2 bước + Multi-Horizon)

            Nhằm loại bỏ lệch phân phối từ V6 sang V7.1 và cấp mô hình dự báo đa bước thật cho bộ điều khiển làm mát 6 giờ:
            1. **Thu 20 rollout huấn luyện mới** (`buildings 1, 2, 4, 5` — `0%` rò rỉ `buildings 7, 8`) trực tiếp trên bộ điều khiển V7.1 (`~45 phút` trên 4 CPU).
            2. **Huấn luyện song song 2 mô hình Ridge thuần NumPy (`~3 phút`):**
               - `models_1step/.../thermal_residual_ridge.npz`: **4-Way Residual-Load Ridge** học tải dư nhiệt tự do `r_free` 2 bước (`zone-v2-linear`).
               - `model_multi_horizon/multi_horizon_ridge.npz`: **Multi-Horizon Residual Ridge** dự báo trôi nhiệt đa khung thời gian (`10 phút / 30 phút / 1 giờ / 2 giờ`) phục vụ bộ lập kế hoạch Cooling-Only 6h MPC.
            3. **Kiểm chứng ngay trên 10 kịch bản Holdout** (`DO_HOLDOUT_EVAL = True`, 40 eps `~2.2h`) để so trực tiếp không dùng Ridge vs 1-Step Residual Ridge vs 1-Step + Cooling-Only MPC + Multi-Horizon Ridge.

            - **Input cần gắn:** chỉ cần **`Smart Buildings Competition`** (tự sinh rollout & artifact `.npz`).
            - **Cấu hình Kaggle bắt buộc:** `Accelerator: None (CPU)`, **`Internet: Off`**.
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

            EXPERIMENT_ID = 'ridge-v71-onpolicy-train'
            RUN_MODE = 'full'          # 'smoke' (2x288) | 'full' (20x8640 collect + 10x8640 eval)
            PRECOLLECTED_ROLLOUTS_DIR = None  # None: tự động tái dùng collected_v7_econ_train trong /kaggle/input nếu có!
            DO_HOLDOUT_EVAL = True
            RESUME = True
            NUM_WORKERS = 4
            RIDGE_ALPHA = 50000.0

            # Cập nhật các thông số dưới theo cấu hình #1 thắng trên Holdout10 (0.007011):
            COMFORT_MARGIN = 0.05
            VACANCY_GRACE_STEPS = 6
            DEEP_HEATING_SETBACK_K = 30.0
            HEAT_RAMP_RATE_K_PER_HR = 8.5
            HEAT_LEAD_HOURS = 0.15
            ENERGY_COST_SCALE = 1.15
            MPC_BLEND = 0.85
            MPC_PRECOOL_MAX_DEPTH_K = 2.4
            MPC_MIN_WARM_OAT_K = 297.15  # 24 C: tắt hẳn Cooling-MPC ở khí hậu lạnh/chuyển mùa

            HORIZON_STEPS = 8640
            SMOKE_STEPS = 288
            SIMULATION_SEED = 42

            OUTPUT_DIR = WORK_ROOT / EXPERIMENT_ID
            print('EXPERIMENT_ID:', EXPERIMENT_ID, '| RUN_MODE:', RUN_MODE, '| OUTPUT_DIR:', OUTPUT_DIR)
            """,
        ),
        _raw_code("embedded-modules", embedded_src),
        _raw_code("run-v71-train", run_cell),
    ]
    return _make_notebook(cells)


def build_submission_v71_unified_notebook(
    *,
    expected_model_sha256: str = DEFAULT_V71_ONPOLICY_CHAMPION_SHA256,
) -> dict:
    embedded_src = _load_embedded_sources()
    bootstrap = _bootstrap_runtime_snippet("_thermal_v71_sub_runtime")

    policy_header = dedent(
        f"""
        from pathlib import Path
        import sys

        INPUT_ROOT = Path('/kaggle/input')
        WORK_ROOT = Path('/kaggle/working')
        MODEL_PATH = None
        EXPECTED_MODEL_SHA256 = {expected_model_sha256!r}
        USE_MULTI_HORIZON = False  # Khóa đúng bản #1 v71op_1step_s100_coolmpc (0.0070087 CV10, không nạp MH)
        MULTI_HORIZON_PATH = None
        EXPECTED_MH_SHA256 = None

        # Khóa đúng thông số bản vô địch #1 Holdout10 (v71op_1step_s100_coolmpc, 10/10 thắng):
        RESIDUAL_SCALE = 1.0
        MAX_DELTA_K = 0.75
        VACANCY_GRACE_STEPS = 6
        COMFORT_MARGIN = 0.05
        V7_ECON_OPTIONS = {{
            'use_reward_aligned_cost': True,
            'energy_cost_scale': 1.15,
            'use_pump_cost_in_m1': True,
            'use_2d_pressure_opt': False,
            'use_dynamic_boiler': True,
            'use_winter_pulse_coast': False,
            'use_asymmetric_vacancy': False,
            'use_end_of_day_coasting': False,
            'use_aligned_band': True,
            'use_deep_heating_recovery': True,
            'deep_heating_setback_k': 30.0,
            'heat_ramp_rate_k_per_hr': 8.5,
            'heat_lead_hours': 0.15,
            'adaptive_comfort_soon_heat': True,
        }}
        V7_MPC_OPTIONS = {{
            'use_economic_mpc': True,
            'horizon_blocks': 12,
            'block_steps': 6,
            'replan_interval_steps': 3,
            'mpc_blend': 0.85,
            'mpc_precool_max_depth_k': 2.4,
            'mpc_preheat_max_boost_k': 0.0,
            'mpc_cooling_only': True,
            'mpc_min_warm_oat_k': 297.15,
            'energy_cost_scale': 1.15,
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
                if USE_MULTI_HORIZON:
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
                    policy_name='ridge_v71_unified_submission',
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
            # 13 — Submission: Ridge V7.1 Unified On-Policy (`0.0070087` Holdout10 CV)

            **Bản nộp vô địch `#1` (`v71op_1step_s100_coolmpc`, thắng 10/10 Holdout, `-7.05%` vs V6 `0.01018` LB, `-88.13%` vs `pid_water`, `0` fallback):**
            - **Mô hình ML On-Policy:** 4-Way Residual-Load Ridge (`zone-v2-linear`, `alpha=50000`, `scale=1.0`, `max_delta_k=0.75K`, SHA `b30faad3...`) huấn luyện trực tiếp trên 20 rollout V7.1 (`8.49M` dòng, Val $R^2 = 0.3562$, Val MAE `-19.85%`).
            - **5 nâng cấp điều khiển nhân quả so với V6:**
              1. Hàm chi phí khớp reward simulator (`80/205 kW/AHU`, `COP=3.5`, PG&E TOU, Carbon theo giờ, `energy_cost_scale=1.15`) + điện bơm nước nóng.
              2. Bình nước nóng động (`350 K → 310 K` ban đêm/trống, nạp trước 1h).
              3. Đồng bộ dải nhiệt độ ở biên đóng/mở lịch (`AlignedBand`, sửa trễ cảm biến setpoint 1 bước).
              4. Hạ sàn sưởi đêm sâu `30 K` + khởi động sưởi buổi sáng thích ứng (`Adaptive Optimum-Start Ramp` `8.5 K/h`).
              5. Điều khiển dự báo kinh tế 6 giờ chỉ cho làm mát (`Cooling-Only 6h TOU/Carbon MPC`, chỉ bật khi max OAT 24h `>= 24°C`, tắt hẳn nhánh tiền sưởi; `USE_MULTI_HORIZON = False`).

            - **Input cần gắn:** (1) `Smart Buildings Competition`, (2) Output của **`Ridge V7.1 On-Policy Train/Eval`** (chứa `thermal_residual_ridge.npz`, SHA `b30faad3...`).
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
            _MODEL_FILE, _MH_FILE, _POLICY_CLS = resolve_submission_artifacts()


            class TransferPolicy(smart_buildings_inference_server.Policy):
                def __init__(self, building_meta_data, action_spec):
                    super().__init__(building_meta_data, action_spec)
                    self._controller = _POLICY_CLS(building_meta_data, action_spec)
                    zone_count = len(building_meta_data.get('zone_temp_indices', self._controller.policy_zone_ids))
                    print(
                        f'Loaded Ridge V7.1 Unified (res={_MODEL_FILE.name if _MODEL_FILE else "none"} | '
                        f'mh={_MH_FILE.name if _MH_FILE else "none"} | '
                        f'aligned={self._controller.v7.use_aligned_band} | '
                        f'deepheat={self._controller.v7.use_deep_heating_recovery} | '
                        f'cool_mpc={self._controller.mpc.use_economic_mpc and self._controller.mpc.mpc_cooling_only}) | '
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


def write_all_v71_unified_notebooks() -> tuple[Path, Path, Path]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pairs = (
        (EVAL_V71_PATH, build_eval_v71_unified_notebook()),
        (TRAIN_V71_PATH, build_train_onpolicy_v71_notebook()),
        (SUBMISSION_V71_PATH, build_submission_v71_unified_notebook()),
    )
    for path, nb in pairs:
        path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print("Wrote", path)

    readme_text = dedent(
        """
        # 08 — Ridge V7.1 Unified (Nâng cấp hợp nhất từ V6 `0.01018` LB)

        Phiên bản hợp nhất sạch trên nền `Ridge Thermal Vacancy` (V6), bổ sung **5 cải tiến có bằng chứng định lượng** (100% nhân quả, thuần NumPy, loại bỏ toàn bộ nhánh gây hại ở thử nghiệm trước):
        1. **Hàm chi phí khớp reward simulator + điện bơm nước nóng** (`80/205 kW/AHU`, `COP=3.5`, PG&E TOU, Carbon theo giờ, `recirc=0.7`).
        2. **Bình nước nóng động (`Dynamic Boiler`)** hạ `350 K → 310 K` khi không có người.
        3. **Đồng bộ dải nhiệt độ ở biên lịch (`AlignedBand`)** sửa trễ 1-step cảm biến setpoint.
        4. **Hạ sàn sưởi đêm `30 K` + khởi động sưởi buổi sáng thích ứng (`Adaptive Optimum-Start Ramp`)**.
        5. **Điều khiển dự báo kinh tế 6 giờ chỉ cho làm mát (`Cooling-Only 6h TOU/Carbon MPC`)**, tắt hẳn nhánh tiền sưởi.

        ## Danh sách Notebook (`Internet: Off`, CPU, thuần NumPy)
        1. `13_eval_ridge_v71_unified.ipynb` — Đánh giá xếp tầng 8 cấu hình từ V6 → V7.1 trên `train5` (Vòng 1, ~2.2h) hoặc `holdout10` (Vòng 2).
        2. `13_train_onpolicy_ridge_v71.ipynb` — Thu 20 rollout On-Policy V7.1 (`buildings 1, 2, 4, 5`, 0% leak Holdout) + huấn luyện đồng thời `4-Way Residual-Load Ridge` (2 bước) & `Multi-Horizon Ridge` (`10p/30p/1h/2h`) + kiểm chứng `holdout10`.
        3. `13_submission_ridge_v71_unified.ipynb` — Notebook nộp Kaggle chính thức (hỗ trợ cả Zero-Shot lẫn On-Policy + Multi-Horizon).
        """
    ).strip() + "\n"
    README_V71_PATH.write_text(readme_text, encoding="utf-8")
    print("Wrote", README_V71_PATH)
    return EVAL_V71_PATH, TRAIN_V71_PATH, SUBMISSION_V71_PATH


if __name__ == "__main__":
    write_all_v71_unified_notebooks()
