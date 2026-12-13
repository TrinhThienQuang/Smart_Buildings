"""Generate standalone Kaggle (`Internet: Off`) notebooks 27–30 for Thermal Boosting V6 (Gen-3.5).

Single source of truth:
- `smart_buildings/learning/vacancy_teacher.py` (frozen Gen-3.5 `VacancyAwareThermalPolicy`)
- `smart_buildings/learning/thermal_boosting_v4.py` (compiled pure-NumPy forest & training primitives)
- `smart_buildings/learning/thermal_boosting_v6.py` (V6 33-feature encoder, on-policy collector,
  multi-forest trainer, Holdout 10 evaluator, and 2D superset allocator)

Notebooks generated:
1. `notebooks/boosting/27_collect_thermal_vacancy_rollouts.ipynb`:
   Collects all 20 training scenarios (`buildings 1, 2, 4, 5`, 0% holdout leakage) under exact
   bit-for-bit `VacancyAwareThermalPolicy` (`InstrumentedVacancyTeacherV6`), saving observations,
   rewards, metadata, and exact 2-step `r_free_target` residuals across 4 CPU workers.
2. `notebooks/boosting/28_train_thermal_boosting_v6.ipynb`:
   Mounts output of NB 27 (`ngynkibi/27-collect-thermal-vacancy-rollouts`). Extracts 33-feature
   `zone-v6-vacancy` dataset (strict temporal 80/20 + `purge_steps=288`, `stride=2`), trains 3
   diverse GBDTs (`v6_hgb_l2.npz`, `v6_lgbm_l2.npz`, `v6_lgbm_huber.npz`), compiles each to flat
   pure-NumPy `.npz` (`allow_pickle=False`), and writes `thermal_boosting_v6_training_report.json`.
3. `notebooks/boosting/29_validate_thermal_boosting_v6.ipynb`:
   Mounts competition + output of NB 28 (`ngynkibi/28-train-thermal-boosting-v6`). Benchmarks 8
   candidates on all 10 Holdout scenarios (`buildings 7, 8` x 8640 steps, `seed=42`) across 4 CPUs:
   `v22_vacancy_teacher`, `v22_m005_g6`, Pure ML V6 (`grace=12, margin=0.10`), Tuned V6
   (`grace=6, margin=0.05`, `s=1.0` & `s=1.25`), Huber V6, and V6 + Upgraded 2D Allocator.
4. `notebooks/boosting/30_submission_thermal_boosting_v6.ipynb`:
   Pure-NumPy standalone submission (`Accelerator: None (CPU)`, `Internet: Off`, ZERO
   `sklearn`/`lightgbm`/`torch`/`scipy` imports) with SHA-256 verification for NB 29 winner.
"""
from __future__ import annotations

import ast
import base64
import json
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parents[1]
VACANCY_TEACHER_PATH = ROOT / "smart_buildings/learning/vacancy_teacher.py"
V4_MODULE_PATH = ROOT / "smart_buildings/learning/thermal_boosting_v4.py"
V6_MODULE_PATH = ROOT / "smart_buildings/learning/thermal_boosting_v6.py"

NB27_PATH = ROOT / "notebooks/boosting/27_collect_thermal_vacancy_rollouts.ipynb"
NB28_PATH = ROOT / "notebooks/boosting/28_train_thermal_boosting_v6.ipynb"
NB29_PATH = ROOT / "notebooks/boosting/29_validate_thermal_boosting_v6.ipynb"
NB30_PATH = ROOT / "notebooks/boosting/30_submission_thermal_boosting_v6.ipynb"

V4_STRIP_MARKER = "# === Training & Validation Helpers (stripped from submission notebook 23) ==="
V6_STRIP_MARKER = "# === Collection, Training & Validation Helpers (stripped from submission notebook 30) ==="

# Pinned NB 29 #1 Champion: v6_ens_g6_m005_s125 (Holdout 10 = 0.0075302, 9/10 wins, 0 fallback, beats Ridge V6 0.0075403)
DEFAULT_V6_SUBMISSION_PRIMARY_FILENAME = "v6_lgbm_huber.npz"
DEFAULT_V6_SUBMISSION_PRIMARY_SHA256: str | None = (
    "0b6343df100e9127f158f5fa27780e29fed9cca44fdba70d79101fe6223b0347"
)
DEFAULT_V6_SUBMISSION_SECONDARY_FILENAME: str | None = "v6_hgb_l2.npz"
DEFAULT_V6_SUBMISSION_SECONDARY_SHA256: str | None = (
    "1b8a5f58859b0a40dcb87c293a6c17555ab03359b3d2141eee89d0efca345723"
)
DEFAULT_V6_SUBMISSION_RESIDUAL_SCALE = 1.25
DEFAULT_V6_SUBMISSION_MAX_DELTA_K = 1.00
DEFAULT_V6_SUBMISSION_SECONDARY_WEIGHT = 0.5
DEFAULT_V6_SUBMISSION_VACANCY_GRACE = 6
DEFAULT_V6_SUBMISSION_COMFORT_MARGIN = 0.05
DEFAULT_V6_SUBMISSION_USE_UPGRADED_ALLOCATOR = False
DEFAULT_V6_SUBMISSION_COOLING_COP = 3.5
DEFAULT_V6_SUBMISSION_PRESSURE_CAPS = (250.0, 500.0, 950.0, 2000.0)


def _md_cell(cell_id: str, text: str) -> dict:
    return {
        "cell_type": "markdown",
        "id": cell_id,
        "metadata": {},
        "source": dedent(text).strip().splitlines(keepends=True),
    }


def _code_cell(tag: str, text: str) -> dict:
    return {
        "cell_type": "code",
        "id": tag,
        "metadata": {"tags": [tag]},
        "execution_count": None,
        "outputs": [],
        "source": dedent(text).strip().splitlines(keepends=True),
    }


def _notebook(cells: list[dict]) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def _read_module(path: Path, strip_marker: str | None = None) -> str:
    src = path.read_text(encoding="utf-8")
    if strip_marker is not None:
        if strip_marker not in src:
            raise RuntimeError(f"Missing strip marker {strip_marker!r} in {path}")
        src = src.split(strip_marker, 1)[0].rstrip() + "\n"
    return src


def _build_runtime_bootstrap_cell(tag: str, *, inference_only: bool, runtime_dirname: str) -> dict:
    """Write embedded pure-Python modules into `/kaggle/working/<runtime_dirname>` and add to sys.path."""
    modules = {
        "vacancy_teacher.py": _read_module(VACANCY_TEACHER_PATH, None),
        "thermal_boosting_v4.py": _read_module(
            V4_MODULE_PATH, V4_STRIP_MARKER if inference_only else None
        ),
        "thermal_boosting_v6.py": _read_module(
            V6_MODULE_PATH, V6_STRIP_MARKER if inference_only else None
        ),
    }
    if inference_only:
        forbidden = ("sklearn", "lightgbm", "torch", "scipy")
        for fname, text in modules.items():
            tree = ast.parse(text, filename=fname)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root_pkg = alias.name.split(".")[0]
                        if root_pkg in forbidden:
                            raise RuntimeError(
                                f"Forbidden ML import {alias.name!r} in inference-only {fname}!"
                            )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    root_pkg = node.module.split(".")[0]
                    if root_pkg in forbidden:
                        raise RuntimeError(
                            f"Forbidden ML import from {node.module!r} in inference-only {fname}!"
                        )

    lines = [
        "import base64",
        "from pathlib import Path",
        "import sys",
        "",
        f"RUNTIME_DIR = Path('/kaggle/working') / {runtime_dirname!r}",
        "RUNTIME_DIR.mkdir(parents=True, exist_ok=True)",
        "_EMBEDDED_MODULES_B64 = {",
    ]
    for fname, text in modules.items():
        b64 = base64.b64encode(text.encode("utf-8")).decode("ascii")
        lines.append(f"    {fname!r}: {b64!r},")
    lines.extend([
        "}",
        "for _fname, _b64 in _EMBEDDED_MODULES_B64.items():",
        "    (RUNTIME_DIR / _fname).write_bytes(base64.b64decode(_b64))",
        "if str(RUNTIME_DIR) not in sys.path:",
        "    sys.path.insert(0, str(RUNTIME_DIR))",
        "print(f'Bootstrapped V6 runtime modules in {RUNTIME_DIR}: {sorted(_EMBEDDED_MODULES_B64)}', flush=True)",
    ])
    return _code_cell(tag, "\n".join(lines))


def build_nb27_collect() -> dict:
    cells = [
        _md_cell(
            "md-nb27-intro",
            """
            # 27 — Collect On-Policy Gen-3.5 Vacancy Rollouts (20 Train Scenarios, 0% Leakage)

            Thu thập **20 kịch bản train** (`buildings 1, 2, 4, 5` × `8.640` bước, **0% holdout leakage**) chạy trực tiếp bằng controller đóng băng **Gen-3.5 `VacancyAwareThermalPolicy`** (`v22`, `0.01028` Public LB / `0.007601` CV10):
            - Bảo toàn **tương đương bit-for-bit** qua `InstrumentedVacancyTeacherV6` để ghi nhãn 2 bước chính xác:
              `r_free(t) = (1 + b * g) * (T_actual(t + 2) - pred_t2(t))`
            - Ghi đầy đủ `observations.npy`, `rewards.npy`, `residuals.npz`, `building_metadata.json`, `receipt.json` cho phép tiếp tục (resume) nếu gián đoạn.
            - **Cấu hình Kaggle:** `Accelerator: None (CPU)`, **`Internet: Off`**, gắn input **`neurips-2026-smart-buildings`**.
            """,
        ),
        _code_cell(
            "nb27-config",
            """
            from __future__ import annotations

            import json
            import os
            from pathlib import Path
            import sys

            for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
                os.environ[_k] = "1"
            os.environ["MPLBACKEND"] = "Agg"

            INPUT_ROOT = Path("/kaggle/input")
            OUTPUT_ROOT = Path("/kaggle/working/thermal-vacancy-rollouts-v6")
            MODE = "full"  # "smoke" (2 scenarios x 288 steps) | "full" (20 scenarios x 8640 steps)
            NUM_WORKERS = 4
            SEED = 42


            def locate_competition_root(input_root: Path = INPUT_ROOT) -> Path:
                for p in (
                    input_root / "competitions" / "neurips-2026-smart-buildings",
                    input_root / "neurips-2026-smart-buildings",
                    input_root / "smart-buildings-competition",
                    Path.cwd(),
                ):
                    if (p / "smart_buildings" / "evaluate.py").exists():
                        return p
                for match in input_root.rglob("evaluate.py"):
                    if match.parent.name == "smart_buildings":
                        return match.parent.parent
                raise FileNotFoundError(f"Could not locate smart_buildings/evaluate.py under {input_root}")


            COMP_ROOT = locate_competition_root()
            if str(COMP_ROOT) not in sys.path:
                sys.path.insert(0, str(COMP_ROOT))
            OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
            print(f"COMP_ROOT={COMP_ROOT} | MODE={MODE} | NUM_WORKERS={NUM_WORKERS}", flush=True)
            """,
        ),
        _build_runtime_bootstrap_cell("nb27-bootstrap", inference_only=False, runtime_dirname="_v6_runtime"),
        _code_cell(
            "nb27-collect",
            """
            from thermal_boosting_v6 import (
                TRAIN_20_SCENARIOS,
                VACANCY_OPTIONS_SHA256,
                collect_v6_vacancy_rollouts,
            )

            if MODE == "smoke":
                scenarios = (TRAIN_20_SCENARIOS[2], TRAIN_20_SCENARIOS[18])
                steps = 288
            elif MODE == "full":
                scenarios = TRAIN_20_SCENARIOS
                steps = 8640
            else:
                raise ValueError(f"Unsupported MODE: {MODE!r}")

            print(
                f"Collecting {len(scenarios)} on-policy VacancyAwareThermalPolicy scenarios x {steps} steps "
                f"(options_sha={VACANCY_OPTIONS_SHA256[:12]})...",
                flush=True,
            )
            report = collect_v6_vacancy_rollouts(
                comp_dir=COMP_ROOT,
                out_dir=OUTPUT_ROOT,
                scenarios=scenarios,
                steps=steps,
                seed=SEED,
                max_workers=NUM_WORKERS,
            )
            print(
                f"\\nDONE! Collected {report['scenario_count']} scenarios | "
                f"mean_score={report['mean_score']:.6f} | "
                f"mean_r_free_mae={report['mean_r_free_mae_k']:.5f}K | "
                f"mean_r_free_rmse={report['mean_r_free_rmse_k']:.5f}K",
                flush=True,
            )
            """,
        ),
    ]
    return _notebook(cells)


def build_nb28_train() -> dict:
    cells = [
        _md_cell(
            "md-nb28-intro",
            """
            # 28 — Train Thermal Boosting V6 (On-Policy Gen-3.5 Residual GBDT, 33 Features)

            Huấn luyện **3 mô hình GBDT 1 đầu ra** trực tiếp trên **20 Vacancy Rollouts Gen-3.5** từ NB 27 (`ngynkibi/27-collect-thermal-vacancy-rollouts`, 0% holdout leakage):
            - **Đặc trưng `zone-v6-vacancy` (33 feature vật lý nhân quả sạch):**
              - 30 feature của `zone-v4-thermal` (đã chuẩn hóa giải mã `num_occupants` khớp chính xác metadata của `VacancyAwareThermalPolicy`).
              - +3 feature chuyên biệt Gen-3.5: `boiler_water_temp_c` (`310K` vs `350K` demand water), `is_empty_building` (trạng thái phòng trống), `supply_minus_oat_k` (độ nâng nhiệt economizer/coil).
            - **Chia dữ liệu thời gian chuẩn (0 leakage):** 80% fit / `purge_steps = 288` (24 giờ) / 20% val, `stride = 2` (~4.25M dòng fit / ~1.1M dòng val).
            - **3 ứng viên biên dịch thuần NumPy (`allow_pickle=False`):**
              1. `v6_hgb_l2.npz` (`HistGBM L2`, `max_iter=400`, `max_leaf_nodes=63`, `max_depth=8`)
              2. `v6_lgbm_l2.npz` (`LightGBM L2`, `n_estimators=400`, `num_leaves=63`, `max_depth=8`)
              3. `v6_lgbm_huber.npz` (`LightGBM Huber`, `alpha=0.15` chống đuôi nặng `RMSE/MAE ≈ 3×`)
            """,
        ),
        _code_cell(
            "nb28-config",
            """
            from __future__ import annotations

            import gc
            import json
            import os
            from pathlib import Path
            import time

            import numpy as np

            INPUT_ROOT = Path("/kaggle/input")
            OUTPUT_ROOT = Path("/kaggle/working/thermal-boosting-v6")
            OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

            TRAIN_FRACTION = 0.8
            PURGE_STEPS = 288
            STRIDE = 2
            SEED = 42


            def locate_v6_rollout_root(input_root: Path = INPUT_ROOT) -> Path:
                matches = sorted(
                    {p.parent.resolve() for p in input_root.rglob("collection_report.json")}
                )
                v6_matches = []
                for m in matches:
                    try:
                        rep = json.loads((m / "collection_report.json").read_text(encoding="utf-8"))
                        if rep.get("policy") == "vacancy_teacher":
                            v6_matches.append(m)
                    except Exception:
                        continue
                if len(v6_matches) == 1:
                    return v6_matches[0]
                raise FileNotFoundError(
                    f"Expected 1 vacancy_teacher rollout bundle under {input_root}; found {v6_matches}"
                )


            ROLLOUT_ROOT = locate_v6_rollout_root()
            print(f"ROLLOUT_ROOT={ROLLOUT_ROOT} | OUTPUT_ROOT={OUTPUT_ROOT}", flush=True)
            """,
        ),
        _build_runtime_bootstrap_cell("nb28-bootstrap", inference_only=False, runtime_dirname="_v6_runtime"),
        _code_cell(
            "nb28-train",
            """
            from thermal_boosting_v4 import CompiledResidualForestV4, sha256_file
            from thermal_boosting_v6 import (
                FEATURE_NAMES_V6_VACANCY,
                FEATURE_VERSION_V6,
                VACANCY_OPTIONS_SHA256,
                build_v6_residual_dataset_from_rollouts,
                fit_v6_residual_model,
            )

            t0 = time.perf_counter()
            x_fit, y_fit, x_val, y_val, ep_logs = build_v6_residual_dataset_from_rollouts(
                ROLLOUT_ROOT,
                expected_steps=8640,
                expected_options_sha256=VACANCY_OPTIONS_SHA256,
                require_all_20=True,
                train_fraction=TRAIN_FRACTION,
                purge_steps=PURGE_STEPS,
                stride=STRIDE,
            )
            print(
                f"Dataset built in {time.perf_counter()-t0:.1f}s | "
                f"fit={x_fit.shape} val={x_val.shape} | "
                f"val_zero_mae={float(np.mean(np.abs(y_val))):.5f}K | "
                f"OAT_C=[{x_fit[:,8].min():.1f}, {x_fit[:,8].max():.1f}] | "
                f"BOILER_C=[{x_fit[:,30].min():.1f}, {x_fit[:,30].max():.1f}] | "
                f"EMPTY_FRAC={x_fit[:,31].mean():.3f}",
                flush=True,
            )

            MODEL_SPECS = [
                {
                    "filename": "v6_hgb_l2.npz",
                    "backend": "hist_gbm",
                    "objective": "squared_error",
                    "max_iter": 400,
                    "learning_rate": 0.05,
                    "max_leaf_nodes": 63,
                    "max_depth": 8,
                    "min_samples_leaf": 200,
                    "l2_regularization": 20.0,
                },
                {
                    "filename": "v6_lgbm_l2.npz",
                    "backend": "lightgbm",
                    "objective": "regression",
                    "max_iter": 400,
                    "learning_rate": 0.05,
                    "max_leaf_nodes": 63,
                    "max_depth": 8,
                    "min_samples_leaf": 200,
                    "l2_regularization": 20.0,
                    "subsample": 0.8,
                    "colsample_bytree": 0.8,
                },
                {
                    "filename": "v6_lgbm_huber.npz",
                    "backend": "lightgbm",
                    "objective": "huber",
                    "huber_alpha": 0.15,
                    "max_iter": 400,
                    "learning_rate": 0.05,
                    "max_leaf_nodes": 63,
                    "max_depth": 8,
                    "min_samples_leaf": 200,
                    "l2_regularization": 20.0,
                    "subsample": 0.8,
                    "colsample_bytree": 0.8,
                },
            ]

            trained_reports = {}
            for spec in MODEL_SPECS:
                fname = spec["filename"]
                kwargs = {k: v for k, v in spec.items() if k != "filename"}
                t_m = time.perf_counter()
                print(f"\\n--- Training {fname} ({kwargs['backend']}/{kwargs['objective']}) ---", flush=True)
                model, info = fit_v6_residual_model(
                    x_fit,
                    y_fit,
                    x_val,
                    y_val,
                    max_delta_k=0.75,
                    min_model_updates=12,
                    random_state=SEED,
                    **kwargs,
                )
                out_file = OUTPUT_ROOT / fname
                model.save(out_file)
                sha = sha256_file(out_file)

                # Reload parity check (pure NumPy allow_pickle=False)
                reloaded = CompiledResidualForestV4.load(out_file)
                probe = x_val[:1024].astype(np.float64)
                reload_diff = float(np.max(np.abs(model.predict_raw(probe) - reloaded.predict_raw(probe))))
                assert reload_diff == 0.0, f"Reload parity failed: {reload_diff}"

                m = info["residual_metrics"]
                top_splits = sorted(info["split_counts"].items(), key=lambda kv: -kv[1])[:8]
                info["filename"] = fname
                info["sha256"] = sha
                info["size_kb"] = round(out_file.stat().st_size / 1024.0, 2)
                info["elapsed_sec"] = round(time.perf_counter() - t_m, 1)
                trained_reports[fname] = info
                print(
                    f"[SAVED] {fname} | sha={sha[:12]} | {info['size_kb']} KB | {info['elapsed_sec']}s | "
                    f"Val MAE={m['val_mae']:.5f}K (-{m['val_mae_reduction_pct']:.2f}%) | "
                    f"RMSE={m['val_rmse']:.5f}K | R2={m['val_r2']:.4f} | "
                    f"raw_R2={m['val_raw_r2']:.4f} | max_diff={info['compiled_max_abs_diff']:.2e}",
                    flush=True,
                )
                print(f"        Top splits: {top_splits}", flush=True)
                del model, reloaded
                gc.collect()

            report = {
                "schema_version": 1,
                "feature_version": FEATURE_VERSION_V6,
                "n_features": len(FEATURE_NAMES_V6_VACANCY),
                "feature_names": list(FEATURE_NAMES_V6_VACANCY),
                "vacancy_options_sha256": VACANCY_OPTIONS_SHA256,
                "fit_rows": int(len(x_fit)),
                "val_rows": int(len(x_val)),
                "train_fraction": TRAIN_FRACTION,
                "purge_steps": PURGE_STEPS,
                "stride": STRIDE,
                "seed": SEED,
                "episodes": ep_logs,
                "models": trained_reports,
            }
            (OUTPUT_ROOT / "thermal_boosting_v6_training_report.json").write_text(
                json.dumps(report, indent=2) + "\\n", encoding="utf-8"
            )
            print("\\n=== V6 TRAINING COMPLETE ===", flush=True)
            """,
        ),
    ]
    return _notebook(cells)


def build_nb29_validate() -> dict:
    cells = [
        _md_cell(
            "md-nb29-intro",
            """
            # 29 — Validate Thermal Boosting V6 + 2D Allocator on Holdout 10 (Target `< 0.00754` CV10 / `< 0.01018` LB)

            Đánh giá **8 ứng viên Gen-3.5** trên toàn bộ **10 kịch bản Holdout** (`buildings 7, 8` × `8.640` bước, `seed=42`, 4 CPU):
            1. `v22_vacancy_teacher`: Mốc vật lý Gen-3.5 (`0.0076006` CV10 / `0.01028` LB).
            2. `v22_m005_g6`: Đối chứng không ML (`grace=6, margin=0.05`, `0.0075715` CV10).
            3. `v6_pure_ens_s100`: **Thuần ML** (`grace=12, margin=0.10`, `0.5*HGB_L2 + 0.5*LGBM_L2`, `s=1.0, d=0.75K`, allocator `v22` nguyên bản — đối đầu trực tiếp bản Thuần ML của Ridge `0.0075582`).
            4. `v6_ens_g6_m005_s100`: `grace=6, margin=0.05` + `0.5*HGB_L2 + 0.5*LGBM_L2` (`s=1.0, d=0.75K`, allocator `v22` — đối đầu trực tiếp `#1` Ridge `0.0075403` / `0.01018` LB).
            5. `v6_ens_g6_m005_s125`: Như trên với `s=1.25, d=1.0K`.
            6. `v6_huber_g6_m005_s100`: `0.5*HGB_L2 + 0.5*LGBM_Huber` (`grace=6, margin=0.05`, `s=1.0, d=0.75K`).
            7. `v6_ens_g6_m005_2d`: `v6_ens_g6_m005_s100` + **Allocator 2D Siêu Tập** (13 setpoint mịn × 4 mức áp suất `(250, 500, 950, 2000) Pa` + `COP=3.5`).
            8. `v6_ens_g6_m005_2d_s125`: `v6_ens_g6_m005_s125` + **Allocator 2D Siêu Tập**.
            """,
        ),
        _code_cell(
            "nb29-config",
            """
            from __future__ import annotations

            import json
            import os
            from pathlib import Path
            import sys

            for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
                os.environ[_k] = "1"
            os.environ["MPLBACKEND"] = "Agg"

            INPUT_ROOT = Path("/kaggle/input")
            OUTPUT_ROOT = Path("/kaggle/working/thermal-boosting-v6-validation")
            MODE = "full"  # "smoke" | "full"
            NUM_WORKERS = 4
            SEED = 42


            def locate_competition_root(input_root: Path = INPUT_ROOT) -> Path:
                for p in (
                    input_root / "competitions" / "neurips-2026-smart-buildings",
                    input_root / "neurips-2026-smart-buildings",
                    input_root / "smart-buildings-competition",
                    Path.cwd(),
                ):
                    if (p / "smart_buildings" / "evaluate.py").exists():
                        return p
                for match in input_root.rglob("evaluate.py"):
                    if match.parent.name == "smart_buildings":
                        return match.parent.parent
                raise FileNotFoundError(f"Could not locate smart_buildings/evaluate.py under {input_root}")


            def locate_v6_bundle(input_root: Path = INPUT_ROOT) -> Path:
                matches = sorted(
                    {p.parent.resolve() for p in input_root.rglob("thermal_boosting_v6_training_report.json")}
                )
                if len(matches) != 1:
                    raise ValueError(f"Expected 1 NB28 V6 bundle; found {len(matches)}: {matches}")
                return matches[0]


            COMP_ROOT = locate_competition_root()
            if str(COMP_ROOT) not in sys.path:
                sys.path.insert(0, str(COMP_ROOT))
            BUNDLE_PATH = locate_v6_bundle()
            OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
            print(f"COMP_ROOT={COMP_ROOT}\\nBUNDLE_PATH={BUNDLE_PATH}", flush=True)
            """,
        ),
        _build_runtime_bootstrap_cell("nb29-bootstrap", inference_only=False, runtime_dirname="_v6_runtime"),
        _code_cell(
            "nb29-validate",
            """
            from smart_buildings.evaluate import evaluate_policy_for_config
            from thermal_boosting_v4 import HOLDOUT_10_SCENARIOS
            from thermal_boosting_v6 import (
                ThermalBoostingV6Config,
                run_v6_holdout_validation,
            )

            hgb_path = BUNDLE_PATH / "v6_hgb_l2.npz"
            lgbm_l2_path = BUNDLE_PATH / "v6_lgbm_l2.npz"
            lgbm_huber_path = BUNDLE_PATH / "v6_lgbm_huber.npz"
            for p in (hgb_path, lgbm_l2_path, lgbm_huber_path):
                assert p.is_file(), f"Missing trained V6 model: {p}"

            candidates = [
                {
                    "label": "v22_vacancy_teacher",
                    "model_path": None,
                    "v6_config": ThermalBoostingV6Config(
                        residual_scale=0.0,
                        vacancy_grace_steps=12,
                        comfort_margin=0.10,
                        use_upgraded_allocator=False,
                    ),
                },
                {
                    "label": "v22_m005_g6",
                    "model_path": None,
                    "v6_config": ThermalBoostingV6Config(
                        residual_scale=0.0,
                        vacancy_grace_steps=6,
                        comfort_margin=0.05,
                        use_upgraded_allocator=False,
                    ),
                },
                {
                    "label": "v6_pure_hl_s100",
                    "model_path": lgbm_huber_path,
                    "secondary_model_path": lgbm_l2_path,
                    "v6_config": ThermalBoostingV6Config(
                        residual_scale=1.0,
                        max_delta_k=0.75,
                        secondary_weight=0.5,
                        vacancy_grace_steps=12,
                        comfort_margin=0.10,
                        use_upgraded_allocator=False,
                    ),
                },
                {
                    "label": "v6_huber_g6_m005_s100",
                    "model_path": lgbm_huber_path,
                    "secondary_model_path": None,
                    "v6_config": ThermalBoostingV6Config(
                        residual_scale=1.0,
                        max_delta_k=0.75,
                        secondary_weight=0.0,
                        vacancy_grace_steps=6,
                        comfort_margin=0.05,
                        use_upgraded_allocator=False,
                    ),
                },
                {
                    "label": "v6_ens_g6_m005_s100",
                    "model_path": lgbm_huber_path,
                    "secondary_model_path": hgb_path,
                    "v6_config": ThermalBoostingV6Config(
                        residual_scale=1.0,
                        max_delta_k=0.75,
                        secondary_weight=0.5,
                        vacancy_grace_steps=6,
                        comfort_margin=0.05,
                        use_upgraded_allocator=False,
                    ),
                },
                {
                    "label": "v6_ens_g6_m005_s125",
                    "model_path": lgbm_huber_path,
                    "secondary_model_path": hgb_path,
                    "v6_config": ThermalBoostingV6Config(
                        residual_scale=1.25,
                        max_delta_k=1.00,
                        secondary_weight=0.5,
                        vacancy_grace_steps=6,
                        comfort_margin=0.05,
                        use_upgraded_allocator=False,
                    ),
                },
                {
                    "label": "v6_huber_g6_m005_2d",
                    "model_path": lgbm_huber_path,
                    "secondary_model_path": None,
                    "v6_config": ThermalBoostingV6Config(
                        residual_scale=1.0,
                        max_delta_k=0.75,
                        secondary_weight=0.0,
                        vacancy_grace_steps=6,
                        comfort_margin=0.05,
                        use_upgraded_allocator=True,
                        fine_setpoints=True,
                        cooling_cop=3.5,
                        pressure_caps_pa=(250.0, 500.0, 950.0, 2000.0),
                    ),
                },
                {
                    "label": "v6_hl_g6_m005_2d_s125",
                    "model_path": lgbm_huber_path,
                    "secondary_model_path": lgbm_l2_path,
                    "v6_config": ThermalBoostingV6Config(
                        residual_scale=1.25,
                        max_delta_k=1.00,
                        secondary_weight=0.5,
                        vacancy_grace_steps=6,
                        comfort_margin=0.05,
                        use_upgraded_allocator=True,
                        fine_setpoints=True,
                        cooling_cop=3.5,
                        pressure_caps_pa=(250.0, 500.0, 950.0, 2000.0),
                    ),
                },
            ]

            if MODE == "smoke":
                scenarios = (HOLDOUT_10_SCENARIOS[7], HOLDOUT_10_SCENARIOS[8])
                steps = 288
            elif MODE == "full":
                scenarios = HOLDOUT_10_SCENARIOS
                steps = 8640
            else:
                raise ValueError(f"Unsupported MODE: {MODE!r}")

            report = run_v6_holdout_validation(
                comp_dir=COMP_ROOT,
                out_dir=OUTPUT_ROOT,
                candidate_specs=candidates,
                evaluator=evaluate_policy_for_config,
                scenarios=scenarios,
                steps=steps,
                seed=SEED,
                reference_label="v22_vacancy_teacher",
                max_workers=NUM_WORKERS,
            )

            print("\\n=== THERMAL BOOSTING V6 (GEN-3.5) HOLDOUT 10 LEADERBOARD ===", flush=True)
            ref_score = next(
                s["mean_score"] for s in report["summaries"] if s["policy"] == "v22_vacancy_teacher"
            )
            for s in report["summaries"]:
                delta_pct = (s["mean_score"] - ref_score) / max(ref_score, 1e-12) * 100.0
                print(
                    f"  {s['policy']:24s} | score={s['mean_score']:.6f} ({delta_pct:+.3f}%) | "
                    f"C={s['mean_comfort_regret']:.5f} E={s['mean_energy_cost']:.5f} "
                    f"Cb={s['mean_carbon_emission']:.5f} | wins={s['wins_vs_ref']}/10 | "
                    f"worst_reg={s['worst_rel_regression']*100:+.2f}% | gate={s['passes_improvement_gate']} | "
                    f"fb={s['total_fallback_steps']}",
                    flush=True,
                )
            """,
        ),
    ]
    return _notebook(cells)


def build_nb30_submission() -> dict:
    cells = [
        _md_cell(
            "md-nb30-intro",
            """
            # 30 — Standalone Pure-NumPy Submission: Thermal Boosting V6 (Gen-3.5 Vacancy + Multi-Forest GBDT)

            - **Cấu hình bắt buộc trên Kaggle:** `Accelerator: None (CPU)`, **`Internet: Off`** (100% thuần NumPy + stdlib, **0 import `sklearn`/`lightgbm`/`torch`/`scipy`**).
            - **Input cần gắn:**
              1. Competition: **`neurips-2026-smart-buildings`**.
              2. Output của **NB 28 (`ngynkibi/28-train-thermal-boosting-v6`)** chứa các model `.npz` đã khóa SHA-256.
            """,
        ),
        _build_runtime_bootstrap_cell("nb30-inference-core", inference_only=True, runtime_dirname="_v6_submit_runtime"),
        _code_cell(
            "nb30-submission-server",
            f"""
            import json
            import os
            from pathlib import Path
            import sys

            for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
                os.environ[_k] = "1"

            INPUT_ROOT = Path("/kaggle/input")

            from thermal_boosting_v4 import sha256_file
            from thermal_boosting_v6 import (
                VACANCY_OPTIONS_SHA256,
                ThermalBoostingV6Config,
                build_thermal_boosting_v6_policy_class,
            )

            # === Pin winning NB 29 candidate & NB 28 SHA-256 hashes before submission ===
            PRIMARY_MODEL_FILENAME = {DEFAULT_V6_SUBMISSION_PRIMARY_FILENAME!r}
            PRIMARY_EXPECTED_SHA256 = {DEFAULT_V6_SUBMISSION_PRIMARY_SHA256!r}
            SECONDARY_MODEL_FILENAME = {DEFAULT_V6_SUBMISSION_SECONDARY_FILENAME!r}
            SECONDARY_EXPECTED_SHA256 = {DEFAULT_V6_SUBMISSION_SECONDARY_SHA256!r}

            V6_CONFIG = ThermalBoostingV6Config(
                residual_scale={DEFAULT_V6_SUBMISSION_RESIDUAL_SCALE!r},
                max_delta_k={DEFAULT_V6_SUBMISSION_MAX_DELTA_K!r},
                secondary_weight={DEFAULT_V6_SUBMISSION_SECONDARY_WEIGHT!r},
                vacancy_grace_steps={DEFAULT_V6_SUBMISSION_VACANCY_GRACE!r},
                comfort_margin={DEFAULT_V6_SUBMISSION_COMFORT_MARGIN!r},
                use_upgraded_allocator={DEFAULT_V6_SUBMISSION_USE_UPGRADED_ALLOCATOR!r},
                fine_setpoints=True,
                cooling_cop={DEFAULT_V6_SUBMISSION_COOLING_COP!r},
                pressure_caps_pa={DEFAULT_V6_SUBMISSION_PRESSURE_CAPS!r},
            )


            def _locate_competition_folder() -> Path:
                for p in (
                    INPUT_ROOT / "competitions" / "neurips-2026-smart-buildings",
                    INPUT_ROOT / "neurips-2026-smart-buildings",
                    INPUT_ROOT / "smart-buildings-competition",
                ):
                    if (p / "kaggle_evaluation").exists():
                        return p
                for match in INPUT_ROOT.rglob("smart_buildings_inference_server.py"):
                    return match.parents[1]
                raise FileNotFoundError(f"Could not locate competition folder under {{INPUT_ROOT}}")


            def _locate_verified_model(filename: str, expected_sha: str | None) -> Path:
                matches = sorted(INPUT_ROOT.rglob(filename))
                if expected_sha:
                    exact = [p for p in matches if sha256_file(p) == expected_sha]
                    if len(exact) == 1:
                        return exact[0]
                    raise ValueError(f"Expected 1 {{filename}} with SHA-256 {{expected_sha}}; found {{len(exact)}}")
                if len(matches) != 1:
                    raise ValueError(f"Expected 1 {{filename}} under {{INPUT_ROOT}}; found {{len(matches)}}")
                return matches[0]


            COMP_FOLDER = _locate_competition_folder()
            for _p in (str(COMP_FOLDER), str(COMP_FOLDER / "kaggle_evaluation")):
                if _p not in sys.path:
                    sys.path.insert(0, _p)

            from kaggle_evaluation import smart_buildings_inference_server as sb_server

            PRIMARY_PATH = _locate_verified_model(PRIMARY_MODEL_FILENAME, PRIMARY_EXPECTED_SHA256)
            SECONDARY_PATH = (
                _locate_verified_model(SECONDARY_MODEL_FILENAME, SECONDARY_EXPECTED_SHA256)
                if SECONDARY_MODEL_FILENAME
                else None
            )

            POLICY_CLS = build_thermal_boosting_v6_policy_class(
                model_path=PRIMARY_PATH,
                expected_model_sha256=PRIMARY_EXPECTED_SHA256,
                secondary_model_path=SECONDARY_PATH,
                expected_secondary_sha256=SECONDARY_EXPECTED_SHA256,
                v6_config=V6_CONFIG,
                policy_name="thermal_boosting_v6_submission",
            )

            identity = {{
                "method": "Thermal Boosting V6 (Gen-3.5 VacancyAwareThermalPolicy + On-Policy Multi-Forest GBDT)",
                "primary_model": PRIMARY_PATH.name,
                "primary_sha256": sha256_file(PRIMARY_PATH),
                "secondary_model": SECONDARY_PATH.name if SECONDARY_PATH else None,
                "secondary_sha256": sha256_file(SECONDARY_PATH) if SECONDARY_PATH else None,
                "vacancy_options_sha256": VACANCY_OPTIONS_SHA256,
                "v6_config": V6_CONFIG.to_dict(),
            }}
            Path("/kaggle/working/thermal_boosting_v6_submission_identity.json").write_text(
                json.dumps(identity, indent=2) + "\\n", encoding="utf-8"
            )
            print(json.dumps(identity, indent=2), flush=True)


            class TransferPolicy(sb_server.Policy):
                def __init__(self, building_meta_data, action_spec):
                    super().__init__(building_meta_data, action_spec)
                    self._controller = POLICY_CLS(building_meta_data, action_spec)

                def get_action(self, obs):
                    return self._controller.get_action(obs)


            sb_server.SmartBuildingsInferenceServer(TransferPolicy).run(
                competition_data_folder=str(COMP_FOLDER) + "/",
            )
            """,
        ),
    ]
    return _notebook(cells)


def main() -> None:
    outputs = [
        (NB27_PATH, build_nb27_collect()),
        (NB28_PATH, build_nb28_train()),
        (NB29_PATH, build_nb29_validate()),
        (NB30_PATH, build_nb30_submission()),
    ]
    for path, nb in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Wrote {path.relative_to(ROOT)} ({len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
