"""Generate standalone Kaggle notebooks 21 (train), 22 (validate 10 holdout), and 23 (submit) for Thermal Boosting V4.

Single source of truth: `smart_buildings/learning/thermal_boosting_v4.py`.
- `notebooks/boosting/21_train_thermal_boosting_v4.ipynb`:
  Attaches ONLY `fmongnguyn/collect-thermal-rollouts` (20 Gen-3 train scenarios x 8640 steps).
  Trains 3 unweighted 1-output Residual-Load GBDT models (`LightGBM L2`, `LightGBM Huber`,
  `HistGBM L2`) on 30 strictly causal physical features (`zone-v4-thermal`), compiles each to
  pure-NumPy `.npz` (`allow_pickle=False`), verifies SHA-256 of `teacher/best_config.json`,
  and writes `thermal_boosting_v4_training_report.json` with Val MAE/RMSE/R2 & Feature Splits.
- `notebooks/boosting/22_validate_thermal_boosting_v4.ipynb`:
  Attaches `neurips-2026-smart-buildings` + output of Notebook 21 (`ngynkibi/21-train-thermal-boosting-v4`).
  Evaluates 5 candidates (`thermal_teacher`, `lgbm_l2_s100_d075`, `lgbm_l2_s075_d075`,
  `lgbm_huber_s100_d075`, `hgb_l2_s100_d075`) across all 10 holdout scenarios (`buildings 7, 8`
  x 8640 steps, `seed=42`) in parallel on 4 CPU workers with atomic resume receipts.
- `notebooks/boosting/23_submission_thermal_boosting_v4.ipynb`:
  Pure-NumPy standalone submission (`Accelerator: None (CPU)`, `Internet: Off`, zero
  `sklearn`/`lightgbm`/`torch` imports) pinning winning V4 `.npz`, `RESIDUAL_SCALE`,
  `MAX_DELTA_K`, and `EXPECTED_MODEL_SHA256`.
"""
from __future__ import annotations

import json
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "smart_buildings/learning/thermal_boosting_v4.py"
NB21_PATH = ROOT / "notebooks/boosting/21_train_thermal_boosting_v4.ipynb"
NB22_PATH = ROOT / "notebooks/boosting/22_validate_thermal_boosting_v4.ipynb"
NB23_PATH = ROOT / "notebooks/boosting/23_submission_thermal_boosting_v4.ipynb"
NB24_PATH = ROOT / "notebooks/boosting/24_ablate_thermal_boosting_v5.ipynb"
NB25_PATH = ROOT / "notebooks/boosting/25_submission_thermal_boosting_v5.ipynb"
NB26_PATH = ROOT / "notebooks/boosting/26_ablate_thermal_boosting_v51.ipynb"
STRIP_MARKER = "# === Training & Validation Helpers (stripped from submission notebook 23) ==="

# Pinned NB 25 V5 submission winner from NB 24 Holdout 10 ablation
V5_PRIMARY_FILENAME = "thermal_boosting_hgb_l2.npz"
V5_PRIMARY_SHA256 = "1bdf7860d74e9af54389bb2fc017b1aa97fa673182db3870cebb1ad068510a81"
V5_SECONDARY_FILENAME = "thermal_boosting_lgbm_l2.npz"
V5_SECONDARY_SHA256 = "1066e29c61077107ac4ee549b860a4018ff291af2267cf110690f903779ca33b"

# Pinned NB 23 submission winner config from NB 22 Holdout 10 validation
DEFAULT_SUBMISSION_MODEL_FILENAME = "thermal_boosting_hgb_l2.npz"
DEFAULT_SUBMISSION_RESIDUAL_SCALE = 1.0
DEFAULT_SUBMISSION_MAX_DELTA_K = 0.75
DEFAULT_SUBMISSION_EXPECTED_SHA256: str | None = (
    "1bdf7860d74e9af54389bb2fc017b1aa97fa673182db3870cebb1ad068510a81"
)
DEFAULT_SUBMISSION_COMMENT = (
    "NB 22 Holdout 10 Champion: hgb_l2_s100_d075 "
    "(0.009570 vs 0.009628 thermal_teacher, 10/10 wins, worst_reg -0.084%, PASS both gates)"
)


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


def _load_module_source(*, inference_only: bool) -> str:
    source = MODULE_PATH.read_text(encoding="utf-8")
    if inference_only:
        if STRIP_MARKER not in source:
            raise RuntimeError(f"Missing strip marker in {MODULE_PATH}")
        source = source.split(STRIP_MARKER, 1)[0].rstrip() + "\n"
    return source


def build_train_notebook() -> dict:
    full_source = _load_module_source(inference_only=False)
    cells = [
        _md_cell(
            "md-nb21-intro",
            """
            # 21 — Train Thermal Boosting V4 (Physics-Informed Residual-Load GBDT trên Gen-3)

            **Nâng cấp từ Gen-2 Direct Tree Boosting (`0.02127` LB) lên Gen-3 Residual-Load Boosting (`FastThermalLoadPolicy`):**
            - **Dữ liệu train chung Gen-3:** Đọc trực tiếp **20/20 kịch bản train × 8.640 bước** (`buildings 1, 2, 4, 5`, 0 leakage) từ `fmongnguyn/collect-thermal-rollouts` (`teacher_config_sha256 = fa9cb199...`, `r_free_target` 2 bước).
            - **Đặc trưng (`zone-v4-thermal`, 30 feature vật lý nhân quả sạch):** Kế thừa 27 feature của `zone-v3-phys` (đã sửa lỗi thang °C cho OAT/SAT bằng `_physical_kelvin`) + 3 feature động lực người dùng (`est_occupants_norm`, `delta_occupants_1step`, `delta_occupants_6step`) đánh thẳng vào độ trễ RLS lúc chuyển lịch/vào-ra tòa nhà.
            - **Huấn luyện 3 ứng viên GBDT 1 đầu ra (unweighted, temporal 80/20, purge=288, stride=2):**
              1. `thermal_boosting_lgbm_l2.npz` (`LightGBM`, `objective="regression"`)
              2. `thermal_boosting_lgbm_huber.npz` (`LightGBM`, `objective="huber"`, `alpha=0.10` chống nhiễu đuôi nặng)
              3. `thermal_boosting_hgb_l2.npz` (`HistGradientBoostingRegressor`, `loss="squared_error"`)
            - **Biên dịch thuần NumPy (`CompiledResidualForestV4`, `allow_pickle=False`):** 0 import `sklearn`/`lightgbm`/`torch` lúc suy luận, kiểm chứng `max_abs_diff < 1e-4` & reload bit-for-bit.

            **Cách chạy trên Kaggle:**
            1. `Accelerator: None (CPU)`, **`Internet: Off`**.
            2. **Add Input → Notebook Output:** gắn `fmongnguyn/collect-thermal-rollouts` (chỉ cần đúng 1 input này!).
            3. Chạy **Save Version → Save & Run All** (~6–12 phút CPU).
            """,
        ),
        _code_cell(
            "nb21-config",
            """
            from __future__ import annotations

            import json
            from pathlib import Path
            import time

            import numpy as np

            INPUT_ROOT = Path("/kaggle/input")
            ROLLOUT_ROOT: str | None = None  # None: tự tìm collection_report.json của thermal_teacher
            EXPERIMENT_ID = "thermal-boosting-v4"
            OUTPUT_ROOT = Path("/kaggle/working") / EXPERIMENT_ID

            EXPECTED_STEPS = 8640
            TRAIN_FRACTION = 0.8
            PURGE_STEPS = 288
            STRIDE = 2
            SEED = 42

            MAX_ITER = 350
            LEARNING_RATE = 0.05
            MAX_LEAF_NODES = 31
            MAX_DEPTH = 6
            MIN_SAMPLES_LEAF = 300
            L2_REGULARIZATION = 20.0
            SUBSAMPLE = 0.8
            COLSAMPLE_BYTREE = 0.8
            HUBER_ALPHA = 0.10
            MAX_DELTA_K = 0.75
            MIN_MODEL_UPDATES = 12

            MODEL_SPECS = (
                {
                    "key": "lgbm_l2",
                    "filename": "thermal_boosting_lgbm_l2.npz",
                    "backend": "lightgbm",
                    "objective": "regression",
                },
                {
                    "key": "lgbm_huber",
                    "filename": "thermal_boosting_lgbm_huber.npz",
                    "backend": "lightgbm",
                    "objective": "huber",
                },
                {
                    "key": "hgb_l2",
                    "filename": "thermal_boosting_hgb_l2.npz",
                    "backend": "hist_gbm",
                    "objective": "squared_error",
                },
            )

            OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
            print(f"EXPERIMENT_ID={EXPERIMENT_ID} | OUTPUT_ROOT={OUTPUT_ROOT}", flush=True)
            """,
        ),
        _code_cell("nb21-module", full_source),
        _code_cell(
            "nb21-train",
            """
            t0 = time.perf_counter()
            rollout_dir = find_thermal_rollout_root(INPUT_ROOT, explicit=ROLLOUT_ROOT)
            print("Resolved thermal rollout_dir:", rollout_dir, flush=True)

            teacher_cfg, teacher_cfg_sha = load_verified_thermal_teacher_config(rollout_dir)
            save_verified_thermal_teacher_config(OUTPUT_ROOT, teacher_cfg)
            print(f"Verified Gen-3 thermal teacher config SHA-256: {teacher_cfg_sha}", flush=True)

            x_fit, y_fit, x_val, y_val, ep_logs = build_v4_residual_dataset_from_rollouts(
                rollout_dir,
                expected_steps=EXPECTED_STEPS,
                expected_config_sha256=teacher_cfg_sha,
                require_all_20=True,
                train_fraction=TRAIN_FRACTION,
                purge_steps=PURGE_STEPS,
                stride=STRIDE,
            )
            print(
                f"Dataset built in {time.perf_counter() - t0:.1f}s: "
                f"episodes={len(ep_logs)} | x_fit={x_fit.shape} | x_val={x_val.shape}",
                flush=True,
            )

            oat_col = FEATURE_NAMES_V4_THERMAL.index("outdoor_temperature_c")
            sat_col = FEATURE_NAMES_V4_THERMAL.index("supply_temperature_c")
            occ_col = FEATURE_NAMES_V4_THERMAL.index("est_occupants_norm")
            print(
                f"Physical sanity check: "
                f"OAT_C=[{x_fit[:, oat_col].min():.1f}, {x_fit[:, oat_col].max():.1f}] | "
                f"SAT_C=[{x_fit[:, sat_col].min():.1f}, {x_fit[:, sat_col].max():.1f}] | "
                f"OCC_NORM=[{x_fit[:, occ_col].min():.2f}, {x_fit[:, occ_col].max():.2f}] | "
                f"y_fit_abs_mean={np.mean(np.abs(y_fit)):.5f}K | y_val_zero_mae={np.mean(np.abs(y_val)):.5f}K",
                flush=True,
            )

            trained_models: dict[str, dict] = {}
            for spec in MODEL_SPECS:
                key = spec["key"]
                tb = time.perf_counter()
                try:
                    model, info = fit_v4_residual_model(
                        x_fit,
                        y_fit,
                        x_val,
                        y_val,
                        backend=spec["backend"],
                        objective=spec["objective"],
                        huber_alpha=HUBER_ALPHA,
                        max_iter=MAX_ITER,
                        learning_rate=LEARNING_RATE,
                        max_leaf_nodes=MAX_LEAF_NODES,
                        max_depth=MAX_DEPTH,
                        min_samples_leaf=MIN_SAMPLES_LEAF,
                        l2_regularization=L2_REGULARIZATION,
                        subsample=SUBSAMPLE,
                        colsample_bytree=COLSAMPLE_BYTREE,
                        max_delta_k=MAX_DELTA_K,
                        min_model_updates=MIN_MODEL_UPDATES,
                        random_state=SEED,
                    )
                except ImportError as exc:
                    print(f"[SKIP] {key} unavailable: {exc}", flush=True)
                    continue

                out_file = OUTPUT_ROOT / spec["filename"]
                model.save(out_file)
                reloaded = CompiledResidualForestV4.load(out_file)
                np.testing.assert_array_equal(model.predict(x_val[:512]), reloaded.predict(x_val[:512]))

                file_sha = sha256_file(out_file)
                info["key"] = key
                info["filename"] = out_file.name
                info["sha256"] = file_sha
                info["train_seconds"] = round(time.perf_counter() - tb, 2)
                trained_models[key] = info

                rm = info["residual_metrics"]
                print(
                    f"[TRAINED {key:11s}] {out_file.name} ({file_sha[:12]}) in {info['train_seconds']:.1f}s | "
                    f"Val MAE={rm['val_mae']:.5f}K (zero={rm['val_zero_baseline_mae']:.5f}K, "
                    f"red={rm['val_mae_reduction_pct']:+.2f}%) | "
                    f"Val RMSE={rm['val_rmse']:.5f}K | Val R2={rm['val_r2']:.4f} | "
                    f"max_diff={info['compiled_max_abs_diff']:.2e}",
                    flush=True,
                )
                top10 = sorted(info["split_counts"].items(), key=lambda kv: -kv[1])[:10]
                print(f"  Top 10 splits ({key}): {top10}", flush=True)

            if not trained_models:
                raise RuntimeError("No residual boosting model succeeded!")

            print("\\nReference comparison: Phong Thermal Ridge V5-B Val MAE ~0.01301K / R2 ~0.505", flush=True)

            report = {
                "schema_version": 1,
                "status": "trained_not_closed_loop_validated",
                "feature_version": FEATURE_VERSION_V4,
                "feature_names": list(FEATURE_NAMES_V4_THERMAL),
                "teacher_config_sha256": teacher_cfg_sha,
                "rollout_collection_report_sha256": (
                    sha256_file(rollout_dir / "collection_report.json")
                    if (rollout_dir / "collection_report.json").is_file()
                    else None
                ),
                "split": {
                    "expected_steps": EXPECTED_STEPS,
                    "train_fraction": TRAIN_FRACTION,
                    "purge_steps": PURGE_STEPS,
                    "stride": STRIDE,
                    "seed": SEED,
                },
                "fit_rows": int(len(x_fit)),
                "val_rows": int(len(x_val)),
                "episodes": ep_logs,
                "models": trained_models,
            }
            (OUTPUT_ROOT / "thermal_boosting_v4_training_report.json").write_text(
                json.dumps(report, indent=2) + "\\n", encoding="utf-8"
            )
            print("Saved thermal_boosting_v4_training_report.json successfully!", flush=True)
            """,
        ),
    ]
    return _notebook(cells)


def build_validate_notebook() -> dict:
    full_source = _load_module_source(inference_only=False)
    cells = [
        _md_cell(
            "md-nb22-intro",
            """
            # 22 — Validate Thermal Boosting V4 trên 10 kịch bản Holdout (Song song 4 CPU)

            Đánh giá vòng kín đầy đủ **10 kịch bản holdout** (`building_train_7`, `building_train_8` × 8.640 bước, `seed = 42`) so trực tiếp với Gen-3 **`thermal_teacher`** (`0.009628`) và mốc **Thermal Ridge V5-B** (`0.009571`):
            1. `thermal_teacher` (mốc chuẩn Gen-3 `FastThermalLoadPolicy`, `fa9cb199...`)
            2. `lgbm_l2_s100_d075` (`LightGBM L2`, `scale=1.00`, `max_delta_k=0.75`)
            3. `lgbm_l2_s075_d075` (`LightGBM L2`, `scale=0.75`, `max_delta_k=0.75`)
            4. `lgbm_huber_s100_d075` (`LightGBM Huber`, `scale=1.00`, `max_delta_k=0.75`)
            5. `hgb_l2_s100_d075` (`HistGBM L2`, `scale=1.00`, `max_delta_k=0.75`)

            **Cách chạy trên Kaggle:**
            1. `Accelerator: None (CPU)`, **`Internet: Off`**.
            2. **Add Input:** gắn **Smart Buildings Competition** (`neurips-2026-smart-buildings`) + **Output của Notebook 21 (`ngynkibi/21-train-thermal-boosting-v4`)**.
            3. Chạy **Save Version → Save & Run All** trên 4 CPU workers (`fork` + atomic resume receipts).
            """,
        ),
        _code_cell(
            "nb22-config",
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
            MODE = "full"  # "smoke" (2 scen x 288 steps) | "full" (10 holdout x 8640 steps)
            EXPERIMENT_ID = "thermal-boosting-v4-val10"
            OUTPUT_ROOT = Path("/kaggle/working") / EXPERIMENT_ID
            BUNDLE_DIR: str | None = None  # None: tự tìm thermal_boosting_v4_training_report.json
            NUM_WORKERS = min(4, os.cpu_count() or 1)
            SEED = 42

            OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
            print(f"MODE={MODE} | NUM_WORKERS={NUM_WORKERS} | OUTPUT_ROOT={OUTPUT_ROOT}", flush=True)
            """,
        ),
        _code_cell(
            "nb22-locate",
            """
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


            def locate_v4_bundle(input_root: Path = INPUT_ROOT, explicit: str | None = BUNDLE_DIR) -> Path:
                if explicit is not None:
                    p = Path(explicit).resolve()
                    if not (p / "thermal_boosting_v4_training_report.json").is_file():
                        raise FileNotFoundError(f"Missing thermal_boosting_v4_training_report.json in {p}")
                    return p
                matches = sorted({p.parent.resolve() for p in input_root.rglob("thermal_boosting_v4_training_report.json")})
                if len(matches) != 1:
                    raise ValueError(f"Expected exactly 1 NB21 output bundle; found {len(matches)}: {matches}")
                return matches[0]


            COMP_ROOT = locate_competition_root()
            if str(COMP_ROOT) not in sys.path:
                sys.path.insert(0, str(COMP_ROOT))
            BUNDLE_PATH = locate_v4_bundle()
            print("COMP_ROOT  :", COMP_ROOT, flush=True)
            print("BUNDLE_PATH:", BUNDLE_PATH, flush=True)
            """,
        ),
        _code_cell("nb22-module", full_source),
        _code_cell(
            "nb22-run-validation",
            """
            teacher_cfg, teacher_cfg_sha = load_verified_thermal_teacher_config(BUNDLE_PATH)
            train_report = json.loads(
                (BUNDLE_PATH / "thermal_boosting_v4_training_report.json").read_text(encoding="utf-8")
            )
            print(
                f"Teacher verified: config_sha={teacher_cfg_sha[:12]} | "
                f"fit_rows={train_report['fit_rows']} | val_rows={train_report['val_rows']}",
                flush=True,
            )

            lgbm_l2_path = BUNDLE_PATH / "thermal_boosting_lgbm_l2.npz"
            lgbm_huber_path = BUNDLE_PATH / "thermal_boosting_lgbm_huber.npz"
            hgb_l2_path = BUNDLE_PATH / "thermal_boosting_hgb_l2.npz"

            candidates: list[dict] = [
                {"label": "thermal_teacher", "model_path": None, "residual_scale": 0.0, "max_delta_k": 0.75}
            ]
            if lgbm_l2_path.is_file():
                candidates.append({
                    "label": "lgbm_l2_s100_d075",
                    "model_path": lgbm_l2_path,
                    "residual_scale": 1.0,
                    "max_delta_k": 0.75,
                })
                candidates.append({
                    "label": "lgbm_l2_s075_d075",
                    "model_path": lgbm_l2_path,
                    "residual_scale": 0.75,
                    "max_delta_k": 0.75,
                })
            if lgbm_huber_path.is_file():
                candidates.append({
                    "label": "lgbm_huber_s100_d075",
                    "model_path": lgbm_huber_path,
                    "residual_scale": 1.0,
                    "max_delta_k": 0.75,
                })
            if hgb_l2_path.is_file():
                candidates.append({
                    "label": "hgb_l2_s100_d075",
                    "model_path": hgb_l2_path,
                    "residual_scale": 1.0,
                    "max_delta_k": 0.75,
                })

            if len(candidates) == 1:
                raise FileNotFoundError(f"No compiled V4 .npz models found under {BUNDLE_PATH}")

            if MODE == "smoke":
                scenarios = (HOLDOUT_10_SCENARIOS[2], HOLDOUT_10_SCENARIOS[8])  # fairbanks_7, phoenix_4
                steps = 288
            elif MODE == "full":
                scenarios = HOLDOUT_10_SCENARIOS
                steps = 8640
            else:
                raise ValueError(f"Unsupported MODE: {MODE!r}")

            report = run_v4_holdout_evaluation(
                comp_dir=COMP_ROOT,
                candidates=candidates,
                output_dir=OUTPUT_ROOT,
                teacher_config=teacher_cfg,
                scenarios=scenarios,
                steps=steps,
                seed=SEED,
                resume=True,
                num_workers=NUM_WORKERS,
            )
            print("\\n=== HOLDOUT 10 SUMMARY TABLE ===", flush=True)
            for row in report["summaries"]:
                print(
                    f"  {row['policy']:22s} | score={row['mean_score']:.6f} | "
                    f"C={row['mean_comfort_regret']:.4f} E={row['mean_energy_cost']:.4f} "
                    f"Cb={row['mean_carbon_emission']:.4f} | wins={row['wins_vs_ref']}/10 | "
                    f"worst_reg={row['worst_rel_regression']*100:+.2f}% | "
                    f"gate={row['passes_improvement_gate']} | active={row['mean_tree_active_steps']:.0f} "
                    f"fb={row['total_fallback_steps']}",
                    flush=True,
                )
            print("\\n=== PAIRED GATES VS THERMAL_TEACHER ===", flush=True)
            print(json.dumps(report["comparisons"], indent=2), flush=True)
            """,
        ),
    ]
    return _notebook(cells)


def build_submission_notebook(
    *,
    model_filename: str = DEFAULT_SUBMISSION_MODEL_FILENAME,
    residual_scale: float = DEFAULT_SUBMISSION_RESIDUAL_SCALE,
    max_delta_k: float = DEFAULT_SUBMISSION_MAX_DELTA_K,
    expected_model_sha256: str | None = DEFAULT_SUBMISSION_EXPECTED_SHA256,
    winner_comment: str = DEFAULT_SUBMISSION_COMMENT,
) -> dict:
    inference_source = _load_module_source(inference_only=True)
    sha_literal = repr(expected_model_sha256)
    cells = [
        _md_cell(
            "md-nb23-intro",
            """
            # 23 — Standalone Pure-NumPy Submission: Thermal Boosting V4 (Gen-3 `FastThermalLoadPolicy` + Residual-Load GBDT)

            - **Cấu hình bắt buộc trên Kaggle:** `Accelerator: None (CPU)`, **`Internet: Off`** (thuần NumPy, 0 import `sklearn`/`lightgbm`/`torch`).
            - **Input cần gắn:**
              1. Competition: **`Smart Buildings Competition`** (`neurips-2026-smart-buildings`).
              2. Output của **Notebook 21 (`ngynkibi/21-train-thermal-boosting-v4`)** (chứa `teacher/best_config.json` + các model `.npz`).
            - **Cơ chế an toàn & khóa cứng bản nộp:**
              - Khóa cứng `MODEL_FILENAME`, `RESIDUAL_SCALE`, `MAX_DELTA_K`, `EXPECTED_MODEL_SHA256`, và `THERMAL_TEACHER_CONFIG_SHA256`.
              - Tiêm phần dư bị chặn `clip(r_hat, -max_delta_k, max_delta_k)` vào `free` trước `_allocate()` để loại bỏ hoàn toàn rung van và giữ parity tuyệt đối với `FastThermalLoadPolicy`.
            """,
        ),
        _code_cell("nb23-inference-core", inference_source),
        _code_cell(
            "nb23-submission-server",
            f"""
            import json
            import os
            from pathlib import Path
            import sys

            for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
                os.environ[_k] = "1"

            INPUT_ROOT = Path("/kaggle/input")

            # === {winner_comment} ===
            MODEL_FILENAME = {model_filename!r}
            RESIDUAL_SCALE = {float(residual_scale)!r}
            MAX_DELTA_K = {float(max_delta_k)!r}
            EXPECTED_MODEL_SHA256: str | None = {sha_literal}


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


            def _locate_model_file(filename: str) -> Path:
                matches = sorted(INPUT_ROOT.rglob(filename))
                if not matches:
                    raise FileNotFoundError(f"Could not find {{filename}} under {{INPUT_ROOT}}")
                if EXPECTED_MODEL_SHA256 is not None:
                    exact = [p for p in matches if sha256_file(p) == EXPECTED_MODEL_SHA256]
                    if len(exact) == 1:
                        return exact[0]
                    raise ValueError(
                        f"No single {{filename}} matched EXPECTED_MODEL_SHA256={{EXPECTED_MODEL_SHA256}}"
                    )
                if len(matches) != 1:
                    raise ValueError(f"Found multiple {{filename}}: {{matches}}. Set EXPECTED_MODEL_SHA256.")
                return matches[0]


            COMP_FOLDER = _locate_competition_folder()
            for _p in (str(COMP_FOLDER), str(COMP_FOLDER / "kaggle_evaluation")):
                if _p not in sys.path:
                    sys.path.insert(0, _p)

            from kaggle_evaluation import smart_buildings_inference_server as sb_server

            MODEL_PATH = _locate_model_file(MODEL_FILENAME)
            TEACHER_CFG_PATH = MODEL_PATH.parent / "teacher" / "best_config.json"
            if TEACHER_CFG_PATH.is_file():
                TEACHER_CFG = AdaptivePlantConfig.from_json(TEACHER_CFG_PATH)
            else:
                TEACHER_CFG = resolve_thermal_teacher_config(None)
            TEACHER_CFG_SHA = canonical_config_sha256(TEACHER_CFG)
            if TEACHER_CFG_SHA != THERMAL_TEACHER_CONFIG_SHA256:
                raise ValueError(
                    f"Teacher config SHA-256 mismatch: expected {{THERMAL_TEACHER_CONFIG_SHA256}}, got {{TEACHER_CFG_SHA}}"
                )

            POLICY_CLS = build_thermal_boosting_v4_policy_class(
                model_path=MODEL_PATH,
                expected_model_sha256=EXPECTED_MODEL_SHA256,
                teacher_config=TEACHER_CFG,
                residual_scale=RESIDUAL_SCALE,
                max_delta_k=MAX_DELTA_K,
                policy_name="thermal_boosting_v4_submission",
            )

            identity = {{
                "method": "Gen-3 FastThermalLoadPolicy + Pure-NumPy Thermal Boosting V4",
                "model_file": str(MODEL_PATH),
                "model_filename": MODEL_PATH.name,
                "model_sha256": sha256_file(MODEL_PATH),
                "residual_scale": RESIDUAL_SCALE,
                "max_delta_k": MAX_DELTA_K,
                "teacher_config_sha256": TEACHER_CFG_SHA,
            }}
            Path("/kaggle/working/thermal_boosting_v4_submission_identity.json").write_text(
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


def build_v5_ablation_notebook() -> dict:
    full_source = _load_module_source(inference_only=False)
    cells = [
        _md_cell(
            "md-nb24-intro",
            """
            # 24 — Ablate Thermal Boosting V5 (Cấp 1 + Cấp 2 Energy/Carbon Allocator + HGB/LGBM Ensemble)

            So sánh trực tiếp **6 ứng viên** trên toàn bộ **10 kịch bản Holdout** (`buildings 7, 8` × 8.640 bước, `seed = 42`, tái dùng trực tiếp model đã train từ NB 21 `ngynkibi/21-train-thermal-boosting-v4`, 0 phút train lại):
            1. `v4_hgb_ref`: Đương kim vô địch NB 22 (`hgb_l2_s100_d075` = `0.009570`, 10/10 thắng `thermal_teacher`).
            2. `v5a_ens_fine_pump` *(Cấp 1)*: Ensemble 50/50 `HGB L2 + LGBM L2`, lưới `setpoints` mịn 11 mức (`285..305K`), `COP=3.5`, điều tốc bơm nước nóng (`wp ∝ max_valve²`), giảm `margin` (`0.10K / 0.0K`).
            3. `v5b_reward_aligned` *(Cấp 1 + Reward-Aligned `_cost`)*: Căn chỉnh hàm `_cost()` đúng tỷ lệ thực `0.6 / (5 * N_zones)` vs giá điện theo giờ & carbon gas/điện chuẩn hóa theo `N_ahu` (`80kW / 205kW`), `margin = 0.05K`.
            4. `v5c_occ_aware_soft` *(Cấp 2 — Soft Occupancy Eco)*: Thêm cơ chế nhận diện `num_occupants == 0` (đêm/cuối tuần) với `eco_cost_weight = 0.05` + pre-heating sớm 1.5–2h sáng ngày làm việc.
            5. `v5d_occ_aware_idle` *(Cấp 2 — Full Zero-Regret Idling)*: Tắt hoàn toàn AHU/nồi hơi (`eco_cost_weight = 0.0`) khi không có người & ngoài khung pre-conditioning.
            6. `v5e_occ_idle_oat` *(Cấp 2 — Zero Margin + OAT-Gated HGB/LGBM + scale 1.15)*: `comfort_margin_k = 0.0`, gate mượt theo nhiệt độ ngoài trời (lạnh dùng HGB, nóng dùng LGBM), `residual_scale = 1.15`.

            **Cách chạy trên Kaggle:** `Accelerator: None (CPU)`, **`Internet: Off`**, input `neurips-2026-smart-buildings` + `ngynkibi/21-train-thermal-boosting-v4`.
            """,
        ),
        _code_cell(
            "nb24-config",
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
            MODE = "full"  # "smoke" (2 scen x 288 steps) | "full" (10 holdout x 8640 steps)
            EXPERIMENT_ID = "thermal-boosting-v5-ablation"
            OUTPUT_ROOT = Path("/kaggle/working") / EXPERIMENT_ID
            BUNDLE_DIR: str | None = None
            NUM_WORKERS = min(4, os.cpu_count() or 1)
            SEED = 42

            OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
            print(f"MODE={MODE} | NUM_WORKERS={NUM_WORKERS} | OUTPUT_ROOT={OUTPUT_ROOT}", flush=True)
            """,
        ),
        _code_cell(
            "nb24-locate",
            """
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


            def locate_v4_bundle(input_root: Path = INPUT_ROOT, explicit: str | None = BUNDLE_DIR) -> Path:
                if explicit is not None:
                    p = Path(explicit).resolve()
                    if not (p / "thermal_boosting_v4_training_report.json").is_file():
                        raise FileNotFoundError(f"Missing thermal_boosting_v4_training_report.json in {p}")
                    return p
                matches = sorted({p.parent.resolve() for p in input_root.rglob("thermal_boosting_v4_training_report.json")})
                if len(matches) != 1:
                    raise ValueError(f"Expected exactly 1 NB21 output bundle; found {len(matches)}: {matches}")
                return matches[0]


            COMP_ROOT = locate_competition_root()
            if str(COMP_ROOT) not in sys.path:
                sys.path.insert(0, str(COMP_ROOT))
            BUNDLE_PATH = locate_v4_bundle()
            print("COMP_ROOT  :", COMP_ROOT, flush=True)
            print("BUNDLE_PATH:", BUNDLE_PATH, flush=True)
            """,
        ),
        _code_cell("nb24-module", full_source),
        _code_cell(
            "nb24-run-ablation",
            """
            teacher_cfg, teacher_cfg_sha = load_verified_thermal_teacher_config(BUNDLE_PATH)
            hgb_path = BUNDLE_PATH / "thermal_boosting_hgb_l2.npz"
            lgbm_path = BUNDLE_PATH / "thermal_boosting_lgbm_l2.npz"
            if not hgb_path.is_file() or not lgbm_path.is_file():
                raise FileNotFoundError(f"Missing V4 HGB/LGBM artifacts under {BUNDLE_PATH}")

            print(
                f"Verified inputs: teacher={teacher_cfg_sha[:12]} | "
                f"hgb={sha256_file(hgb_path)[:12]} | lgbm={sha256_file(lgbm_path)[:12]}",
                flush=True,
            )

            candidates: list[dict] = [
                {
                    "label": "v4_hgb_ref",
                    "model_path": hgb_path,
                    "residual_scale": 1.0,
                    "max_delta_k": 0.75,
                },
                {
                    "label": "v5a_ens_fine_pump",
                    "model_path": hgb_path,
                    "secondary_model_path": lgbm_path,
                    "residual_scale": 1.0,
                    "max_delta_k": 0.75,
                    "v5_config": ThermalBoostingV5Config(
                        ensemble_mode="fixed",
                        secondary_weight=0.5,
                        fine_setpoints=True,
                        cooling_cop=3.5,
                        comfort_margin_k=0.10,
                        eco_margin_k=0.0,
                        modulate_water_pressure=True,
                        reward_aligned_cost=False,
                        occupancy_aware=False,
                    ),
                },
                {
                    "label": "v5b_reward_aligned",
                    "model_path": hgb_path,
                    "secondary_model_path": lgbm_path,
                    "residual_scale": 1.0,
                    "max_delta_k": 0.75,
                    "v5_config": ThermalBoostingV5Config(
                        ensemble_mode="fixed",
                        secondary_weight=0.5,
                        fine_setpoints=True,
                        cooling_cop=3.5,
                        comfort_margin_k=0.05,
                        eco_margin_k=0.0,
                        modulate_water_pressure=True,
                        reward_aligned_cost=True,
                        occupancy_aware=False,
                    ),
                },
                {
                    "label": "v5c_occ_aware_soft",
                    "model_path": hgb_path,
                    "secondary_model_path": lgbm_path,
                    "residual_scale": 1.0,
                    "max_delta_k": 0.75,
                    "v5_config": ThermalBoostingV5Config(
                        ensemble_mode="fixed",
                        secondary_weight=0.5,
                        fine_setpoints=True,
                        cooling_cop=3.5,
                        comfort_margin_k=0.05,
                        eco_margin_k=0.0,
                        modulate_water_pressure=True,
                        reward_aligned_cost=True,
                        occupancy_aware=True,
                        eco_cost_weight=0.05,
                        precond_cost_weight=0.70,
                        preheat_lead_hours=1.5,
                        cold_preheat_lead_hours=2.0,
                    ),
                },
                {
                    "label": "v5d_occ_aware_idle",
                    "model_path": hgb_path,
                    "secondary_model_path": lgbm_path,
                    "residual_scale": 1.0,
                    "max_delta_k": 0.75,
                    "v5_config": ThermalBoostingV5Config(
                        ensemble_mode="fixed",
                        secondary_weight=0.5,
                        fine_setpoints=True,
                        cooling_cop=3.5,
                        comfort_margin_k=0.05,
                        eco_margin_k=0.0,
                        modulate_water_pressure=True,
                        reward_aligned_cost=True,
                        occupancy_aware=True,
                        eco_cost_weight=0.0,
                        precond_cost_weight=0.70,
                        preheat_lead_hours=1.5,
                        cold_preheat_lead_hours=2.0,
                    ),
                },
                {
                    "label": "v5e_occ_idle_oat",
                    "model_path": hgb_path,
                    "secondary_model_path": lgbm_path,
                    "residual_scale": 1.15,
                    "max_delta_k": 0.75,
                    "v5_config": ThermalBoostingV5Config(
                        ensemble_mode="oat_gated",
                        oat_gate_low_c=5.0,
                        oat_gate_high_c=20.0,
                        fine_setpoints=True,
                        cooling_cop=3.5,
                        comfort_margin_k=0.0,
                        eco_margin_k=0.0,
                        modulate_water_pressure=True,
                        reward_aligned_cost=True,
                        occupancy_aware=True,
                        eco_cost_weight=0.0,
                        precond_cost_weight=0.75,
                        preheat_lead_hours=1.5,
                        cold_preheat_lead_hours=2.0,
                    ),
                },
            ]

            if MODE == "smoke":
                scenarios = (HOLDOUT_10_SCENARIOS[2], HOLDOUT_10_SCENARIOS[8])
                steps = 288
            elif MODE == "full":
                scenarios = HOLDOUT_10_SCENARIOS
                steps = 8640
            else:
                raise ValueError(f"Unsupported MODE: {MODE!r}")

            report = run_v4_holdout_evaluation(
                comp_dir=COMP_ROOT,
                candidates=candidates,
                output_dir=OUTPUT_ROOT,
                teacher_config=teacher_cfg,
                scenarios=scenarios,
                steps=steps,
                seed=SEED,
                resume=True,
                num_workers=NUM_WORKERS,
            )
            print("\\n=== V5 ABLATION HOLDOUT 10 SUMMARY TABLE ===", flush=True)
            for row in report["summaries"]:
                print(
                    f"  {row['policy']:22s} | score={row['mean_score']:.6f} | "
                    f"C={row['mean_comfort_regret']:.4f} E={row['mean_energy_cost']:.4f} "
                    f"Cb={row['mean_carbon_emission']:.4f} | wins={row['wins_vs_ref']}/10 | "
                    f"worst_reg={row['worst_rel_regression']*100:+.2f}% | "
                    f"gate={row['passes_improvement_gate']} | fb={row['total_fallback_steps']}",
                    flush=True,
                )
            print("\\n=== PAIRED GATES VS V4_HGB_REF (0.009570) ===", flush=True)
            print(json.dumps(report["comparisons"], indent=2), flush=True)
            """,
        ),
    ]
    return _notebook(cells)


def build_v5_submission_notebook() -> dict:
    inference_source = _load_module_source(inference_only=True)
    cells = [
        _md_cell(
            "md-nb25-intro",
            """
            # 25 — Standalone Pure-NumPy Submission: Thermal Boosting V5 (`v5c_occ_aware_soft`, Holdout 10 = `0.008106`)

            - **Cấu hình bắt buộc trên Kaggle:** `Accelerator: None (CPU)`, **`Internet: Off`** (thuần NumPy, 0 import `sklearn`/`lightgbm`/`torch`).
            - **Input cần gắn:**
              1. Competition: **`Smart Buildings Competition`** (`neurips-2026-smart-buildings`).
              2. Output của **Notebook 21 (`ngynkibi/21-train-thermal-boosting-v4`)** chứa `thermal_boosting_hgb_l2.npz` (`1bdf7860...`) + `thermal_boosting_lgbm_l2.npz` (`1066e29c...`).
            - **Thành tích Holdout 10 (NB 24):** **`0.008106`** (**`-15.30%`** vs V4 `0.009570` / `0.01261` LB, **`-15.81%`** vs `thermal_teacher` `0.009628` / `0.01269` LB, thắng **10/10 kịch bản**, `worst_reg = -7.96%`, `0` fallback).
            """,
        ),
        _code_cell("nb25-inference-core", inference_source),
        _code_cell(
            "nb25-submission-server",
            f"""
            import json
            import os
            from pathlib import Path
            import sys

            for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
                os.environ[_k] = "1"

            INPUT_ROOT = Path("/kaggle/input")

            # === NB 24 Champion: v5c_occ_aware_soft (Holdout10 0.008106, -15.30% vs V4, 10/10 wins) ===
            PRIMARY_MODEL_FILENAME = {V5_PRIMARY_FILENAME!r}
            PRIMARY_EXPECTED_SHA256 = {V5_PRIMARY_SHA256!r}
            SECONDARY_MODEL_FILENAME = {V5_SECONDARY_FILENAME!r}
            SECONDARY_EXPECTED_SHA256 = {V5_SECONDARY_SHA256!r}
            RESIDUAL_SCALE = 1.0
            MAX_DELTA_K = 0.75

            V5_CONFIG = ThermalBoostingV5Config(
                ensemble_mode="fixed",
                secondary_weight=0.5,
                fine_setpoints=True,
                cooling_cop=3.5,
                comfort_margin_k=0.05,
                eco_margin_k=0.0,
                modulate_water_pressure=True,
                min_water_pressure_bar=0.5,
                min_water_valve=1e-3,
                reward_aligned_cost=True,
                occupancy_aware=True,
                eco_cost_weight=0.05,
                precond_cost_weight=0.70,
                preheat_lead_hours=1.5,
                cold_preheat_lead_hours=2.0,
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


            def _locate_verified_model(filename: str, expected_sha: str) -> Path:
                matches = sorted(INPUT_ROOT.rglob(filename))
                exact = [p for p in matches if sha256_file(p) == expected_sha]
                if len(exact) == 1:
                    return exact[0]
                raise ValueError(f"Expected 1 {{filename}} with SHA-256 {{expected_sha}}; found {{len(exact)}}")


            COMP_FOLDER = _locate_competition_folder()
            for _p in (str(COMP_FOLDER), str(COMP_FOLDER / "kaggle_evaluation")):
                if _p not in sys.path:
                    sys.path.insert(0, _p)

            from kaggle_evaluation import smart_buildings_inference_server as sb_server

            PRIMARY_PATH = _locate_verified_model(PRIMARY_MODEL_FILENAME, PRIMARY_EXPECTED_SHA256)
            SECONDARY_PATH = _locate_verified_model(SECONDARY_MODEL_FILENAME, SECONDARY_EXPECTED_SHA256)

            TEACHER_CFG_PATH = PRIMARY_PATH.parent / "teacher" / "best_config.json"
            TEACHER_CFG = (
                AdaptivePlantConfig.from_json(TEACHER_CFG_PATH)
                if TEACHER_CFG_PATH.is_file()
                else resolve_thermal_teacher_config(None)
            )
            TEACHER_CFG_SHA = canonical_config_sha256(TEACHER_CFG)
            if TEACHER_CFG_SHA != THERMAL_TEACHER_CONFIG_SHA256:
                raise ValueError(
                    f"Teacher config SHA-256 mismatch: expected {{THERMAL_TEACHER_CONFIG_SHA256}}, got {{TEACHER_CFG_SHA}}"
                )

            POLICY_CLS = build_thermal_boosting_v5_policy_class(
                model_path=PRIMARY_PATH,
                expected_model_sha256=PRIMARY_EXPECTED_SHA256,
                secondary_model_path=SECONDARY_PATH,
                expected_secondary_sha256=SECONDARY_EXPECTED_SHA256,
                teacher_config=TEACHER_CFG,
                v5_config=V5_CONFIG,
                residual_scale=RESIDUAL_SCALE,
                max_delta_k=MAX_DELTA_K,
                policy_name="thermal_boosting_v5c_submission",
            )

            identity = {{
                "method": "Thermal Boosting V5 (v5c_occ_aware_soft: HGB+LGBM Ensemble + Reward-Aligned Allocator + Occupancy-Aware Soft Eco)",
                "primary_model": PRIMARY_PATH.name,
                "primary_sha256": PRIMARY_EXPECTED_SHA256,
                "secondary_model": SECONDARY_PATH.name,
                "secondary_sha256": SECONDARY_EXPECTED_SHA256,
                "residual_scale": RESIDUAL_SCALE,
                "max_delta_k": MAX_DELTA_K,
                "v5_config": V5_CONFIG.to_dict(),
                "teacher_config_sha256": TEACHER_CFG_SHA,
            }}
            Path("/kaggle/working/thermal_boosting_v5_submission_identity.json").write_text(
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


def build_v51_ablation_notebook() -> dict:
    full_source = _load_module_source(inference_only=False)
    cells = [
        _md_cell(
            "md-nb26-intro",
            """
            # 26 — Ablate Thermal Boosting V5.1 (Post-Departure Idling + Adaptive Pre-conditioning + Boiler Boost + 2D Pressure Cap)

            Đánh giá **6 ứng viên V5.1** đấu trực tiếp với vô địch NB 24 (`v5c_occ_aware_soft = 0.008106`) trên toàn bộ **10 kịch bản Holdout** (`buildings 7, 8` × 8.640 bước, `seed = 42`, tái dùng 2 model NB 21):
            1. `v5c_ref`: Đương kim vô địch NB 24 (`0.008106`, 10/10 thắng V4).
            2. `v51a_post_depart`: + **Đòn 1** (tắt máy tức thì ngay sau khi người cuối rời đi buổi chiều `>= 13:00`).
            3. `v51b_adapt_pre`: + **Đòn 2a** (phục hồi thích nghi theo độ thiếu nhiệt: pre-cool nóng chỉ `0.25–0.75h`, pre-heat lạnh sâu tối đa `3.0h` với `preheat_blend=1.0`).
            4. `v51c_boiler_boost`: + **Đòn 2b** (nâng động nhiệt độ nước nồi hơi `tw` lên tới `+30K` khi coil bão hòa lúc sưởi phục hồi buổi sáng ở `fairbanks_8`).
            5. `v51d_2d_pressure`: `v51b` + **Đòn 3** (tối ưu 2 chiều `11 setpoints × 4 pressure caps (250, 500, 950, 2000 Pa)` phá thế 1 zone kéo áp suất quạt cả AHU).
            6. `v51e_full_combo`: Kết hợp trọn bộ Đòn 1 + 2a + 2b + 3 + `eco_cost_weight=0.02`, `comfort_margin_k=0.04`.
            """,
        ),
        _code_cell(
            "nb26-config",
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
            MODE = "full"
            EXPERIMENT_ID = "thermal-boosting-v51-ablation"
            OUTPUT_ROOT = Path("/kaggle/working") / EXPERIMENT_ID
            BUNDLE_DIR: str | None = None
            NUM_WORKERS = min(4, os.cpu_count() or 1)
            SEED = 42

            OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
            print(f"MODE={MODE} | NUM_WORKERS={NUM_WORKERS} | OUTPUT_ROOT={OUTPUT_ROOT}", flush=True)
            """,
        ),
        _code_cell(
            "nb26-locate",
            """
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


            def locate_v4_bundle(input_root: Path = INPUT_ROOT, explicit: str | None = BUNDLE_DIR) -> Path:
                if explicit is not None:
                    p = Path(explicit).resolve()
                    if not (p / "thermal_boosting_v4_training_report.json").is_file():
                        raise FileNotFoundError(f"Missing thermal_boosting_v4_training_report.json in {p}")
                    return p
                matches = sorted({p.parent.resolve() for p in input_root.rglob("thermal_boosting_v4_training_report.json")})
                if len(matches) != 1:
                    raise ValueError(f"Expected exactly 1 NB21 output bundle; found {len(matches)}: {matches}")
                return matches[0]


            COMP_ROOT = locate_competition_root()
            if str(COMP_ROOT) not in sys.path:
                sys.path.insert(0, str(COMP_ROOT))
            BUNDLE_PATH = locate_v4_bundle()
            print("COMP_ROOT  :", COMP_ROOT, flush=True)
            print("BUNDLE_PATH:", BUNDLE_PATH, flush=True)
            """,
        ),
        _code_cell("nb26-module", full_source),
        _code_cell(
            "nb26-run-ablation",
            """
            teacher_cfg, teacher_cfg_sha = load_verified_thermal_teacher_config(BUNDLE_PATH)
            hgb_path = BUNDLE_PATH / "thermal_boosting_hgb_l2.npz"
            lgbm_path = BUNDLE_PATH / "thermal_boosting_lgbm_l2.npz"

            base_v5c = dict(
                ensemble_mode="fixed",
                secondary_weight=0.5,
                fine_setpoints=True,
                cooling_cop=3.5,
                comfort_margin_k=0.05,
                eco_margin_k=0.0,
                modulate_water_pressure=True,
                reward_aligned_cost=True,
                occupancy_aware=True,
                eco_cost_weight=0.05,
                precond_cost_weight=0.70,
                preheat_lead_hours=1.5,
                cold_preheat_lead_hours=2.0,
            )

            candidates: list[dict] = [
                {
                    "label": "v5c_ref",
                    "model_path": hgb_path,
                    "secondary_model_path": lgbm_path,
                    "residual_scale": 1.0,
                    "max_delta_k": 0.75,
                    "v5_config": ThermalBoostingV5Config(**base_v5c),
                },
                {
                    "label": "v51a_post_depart",
                    "model_path": hgb_path,
                    "secondary_model_path": lgbm_path,
                    "residual_scale": 1.0,
                    "max_delta_k": 0.75,
                    "v5_config": ThermalBoostingV5Config(
                        **base_v5c,
                        post_departure_idle=True,
                        post_departure_min_hour=13.0,
                    ),
                },
                {
                    "label": "v51b_adapt_pre",
                    "model_path": hgb_path,
                    "secondary_model_path": lgbm_path,
                    "residual_scale": 1.0,
                    "max_delta_k": 0.75,
                    "v5_config": ThermalBoostingV5Config(
                        **base_v5c,
                        post_departure_idle=True,
                        post_departure_min_hour=13.0,
                        adaptive_precond=True,
                        preheat_blend_override=1.0,
                        precool_blend_override=0.60,
                        max_cold_preheat_hours=3.0,
                        max_warm_precool_hours=0.75,
                    ),
                },
                {
                    "label": "v51c_boiler_boost",
                    "model_path": hgb_path,
                    "secondary_model_path": lgbm_path,
                    "residual_scale": 1.0,
                    "max_delta_k": 0.75,
                    "v5_config": ThermalBoostingV5Config(
                        **base_v5c,
                        post_departure_idle=True,
                        post_departure_min_hour=13.0,
                        adaptive_precond=True,
                        preheat_blend_override=1.0,
                        precool_blend_override=0.60,
                        max_cold_preheat_hours=3.0,
                        max_warm_precool_hours=0.75,
                        dynamic_water_temp=True,
                        max_water_temp_boost_k=30.0,
                        water_boost_shortfall_k=0.30,
                    ),
                },
                {
                    "label": "v51d_2d_pressure",
                    "model_path": hgb_path,
                    "secondary_model_path": lgbm_path,
                    "residual_scale": 1.0,
                    "max_delta_k": 0.75,
                    "v5_config": ThermalBoostingV5Config(
                        **base_v5c,
                        post_departure_idle=True,
                        post_departure_min_hour=13.0,
                        adaptive_precond=True,
                        preheat_blend_override=1.0,
                        precool_blend_override=0.60,
                        max_cold_preheat_hours=3.0,
                        max_warm_precool_hours=0.75,
                        pressure_caps_pa=(250.0, 500.0, 950.0, 2000.0),
                    ),
                },
                {
                    "label": "v51e_full_combo",
                    "model_path": hgb_path,
                    "secondary_model_path": lgbm_path,
                    "residual_scale": 1.0,
                    "max_delta_k": 0.75,
                    "v5_config": ThermalBoostingV5Config(
                        **{**base_v5c, "eco_cost_weight": 0.02, "comfort_margin_k": 0.04},
                        post_departure_idle=True,
                        post_departure_min_hour=13.0,
                        adaptive_precond=True,
                        preheat_blend_override=1.0,
                        precool_blend_override=0.60,
                        max_cold_preheat_hours=3.0,
                        max_warm_precool_hours=0.75,
                        dynamic_water_temp=True,
                        max_water_temp_boost_k=30.0,
                        water_boost_shortfall_k=0.30,
                        pressure_caps_pa=(250.0, 500.0, 950.0, 2000.0),
                    ),
                },
            ]

            scenarios = HOLDOUT_10_SCENARIOS if MODE == "full" else (HOLDOUT_10_SCENARIOS[2], HOLDOUT_10_SCENARIOS[8])
            steps = 8640 if MODE == "full" else 288

            report = run_v4_holdout_evaluation(
                comp_dir=COMP_ROOT,
                candidates=candidates,
                output_dir=OUTPUT_ROOT,
                teacher_config=teacher_cfg,
                scenarios=scenarios,
                steps=steps,
                seed=SEED,
                resume=True,
                num_workers=NUM_WORKERS,
            )
            print("\\n=== V5.1 ABLATION HOLDOUT 10 SUMMARY TABLE ===", flush=True)
            for row in report["summaries"]:
                print(
                    f"  {row['policy']:22s} | score={row['mean_score']:.6f} | "
                    f"C={row['mean_comfort_regret']:.4f} E={row['mean_energy_cost']:.4f} "
                    f"Cb={row['mean_carbon_emission']:.4f} | wins={row['wins_vs_ref']}/10 | "
                    f"worst_reg={row['worst_rel_regression']*100:+.2f}% | "
                    f"gate={row['passes_improvement_gate']} | fb={row['total_fallback_steps']}",
                    flush=True,
                )
            print("\\n=== PAIRED GATES VS V5C_REF (0.008106) ===", flush=True)
            print(json.dumps(report["comparisons"], indent=2), flush=True)
            """,
        ),
    ]
    return _notebook(cells)


def main() -> None:
    NB21_PATH.write_text(json.dumps(build_train_notebook(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    NB22_PATH.write_text(json.dumps(build_validate_notebook(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    NB23_PATH.write_text(json.dumps(build_submission_notebook(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    NB24_PATH.write_text(json.dumps(build_v5_ablation_notebook(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    NB25_PATH.write_text(json.dumps(build_v5_submission_notebook(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    NB26_PATH.write_text(json.dumps(build_v51_ablation_notebook(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {NB21_PATH}")
    print(f"Wrote {NB22_PATH}")
    print(f"Wrote {NB23_PATH}")
    print(f"Wrote {NB24_PATH}")
    print(f"Wrote {NB25_PATH}")
    print(f"Wrote {NB26_PATH}")


if __name__ == "__main__":
    main()
