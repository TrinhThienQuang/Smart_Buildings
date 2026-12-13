"""Generate standalone Kaggle notebooks 18 (train), 19 (validate 10 holdout), and 20 (submit) for Boosting V3.

Single source of truth: `smart_buildings/learning/adaptive_boosting_v3.py`.
- `notebooks/boosting/18_train_adaptive_boosting_v3.ipynb`:
  Attaches ONLY Quang's `exp-quang-adaptive-rollouts` output (20 train scenarios x 8640 steps).
  Trains unweighted HistGBM & LightGBM on 27 physically consistent causal features (`zone-v3-phys`),
  compiles both to pure-NumPy `.npz`, copies the hash-verified frozen `teacher/` files into the
  output folder, and writes `boosting_v3_training_report.json` with Feature Split Counts & SHA-256.
- `notebooks/boosting/19_validate_adaptive_boosting_v3.ipynb`:
  Attaches `Smart Buildings Competition` + output of Notebook 18.
  Evaluates `adaptive_teacher`, `hgb_direct`, `lgbm_direct`, and `lgbm_cold_gated` across all
  10 holdout scenarios (`buildings 7, 8` x 8640 steps) in parallel on 4 CPU workers with atomic
  resume receipts, reporting Score/Comfort/Energy/Carbon, `tree_active_steps`, and both gates.
- `notebooks/boosting/20_submission_adaptive_boosting_v3.ipynb`:
  Pure-NumPy standalone submission (`Accelerator: None (CPU)`, `Internet: Off`, zero ML library
  imports) locking frozen teacher SHA-256s + chosen V3 model SHA-256.
"""
from __future__ import annotations

import json
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "smart_buildings/learning/adaptive_boosting_v3.py"
NB18_PATH = ROOT / "notebooks/boosting/18_train_adaptive_boosting_v3.ipynb"
NB19_PATH = ROOT / "notebooks/boosting/19_validate_adaptive_boosting_v3.ipynb"
NB20_PATH = ROOT / "notebooks/boosting/20_submission_adaptive_boosting_v3.ipynb"
STRIP_MARKER = "# === Training & Validation Helpers (stripped from submission notebook 20) ==="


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
            "md-nb18-intro",
            """
            # 18 — Train Adaptive Boosting V3 (20 kịch bản chung `exp-quang-adaptive-rollouts` + Frozen Plant)

            **Thiết kế đối chứng 1-biến chuẩn khoa học ngang hàng với `MLP V5` (`0.02122` LB) và `Adaptive Ridge V2` (`0.02208` LB):**
            - **Dữ liệu train chung:** Đọc trực tiếp **20/20 kịch bản train × 8.640 bước** (`buildings 1, 2, 4, 5`, 0 leakage) từ output `exp-quang-adaptive-rollouts` của Quang (khóa cứng `config_sha256 = a4b5ef33...`, `policy_sha256 = 1b243673...`).
            - **Tầng Plant:** Giữ **100% Frozen `AdaptivePlantPolicy`** (tắt mọi nút chỉnh tay `comfort_margin_k`).
            - **Đặc trưng (`zone-v3-phys`, 27 feature nhân quả sạch):** Sửa chuẩn đơn vị vật lý °C (`_physical_kelvin`) cho OAT/SAT, thêm độ dốc nhiệt 5 phút (`delta_temp_1step_k`) & 30 phút (`delta_temp_6step_k`, `delta_outdoor_6step_k`) và ngữ cảnh cùng AHU.
            - **Huấn luyện:** **Unweighted** (`HistGBM` + `LightGBM`), split thời gian `80/20` với `purge=288`, `stride=2`, biên dịch sang mảng phẳng thuần NumPy (`allow_pickle=False`).

            **Cách chạy trên Kaggle:**
            1. `Accelerator: None (CPU)`, **`Internet: Off`**.
            2. **Add Input → Notebook Output:** gắn `https://www.kaggle.com/code/soraking2k6/exp-quang-adaptive-rollouts` (chỉ cần đúng 1 input này!).
            3. Chạy **Save Version → Save & Run All** (~5–10 phút CPU). Output tự kèm sẵn thư mục `teacher/` để Notebook 19 & 20 chỉ cần gắn đúng output này.
            """,
        ),
        _code_cell(
            "nb18-config",
            """
            from __future__ import annotations

            import json
            import os
            from pathlib import Path
            import time

            import numpy as np

            INPUT_ROOT = Path("/kaggle/input")
            ROLLOUT_ROOT: str | None = None  # None: tự tìm distillation_collection.json trong /kaggle/input
            EXPERIMENT_ID = "adaptive-boosting-v3"
            OUTPUT_ROOT = Path("/kaggle/working") / EXPERIMENT_ID

            SMOKE_ONLY = False
            TRAIN_FRACTION = 0.8
            PURGE_STEPS = 288
            STRIDE = 2
            MAX_ZONES_PER_STEP: int | None = None  # None = lấy toàn bộ zone (tầm ~2.3M dòng, ~250MB float32)
            SEED = 42

            # Train cả 2 họ GBDT phổ biến để đối chứng sạch trên 10 holdout (NB 19)
            TRAIN_BACKENDS = ("hist_gbm", "lightgbm")
            MAX_ITER = 300
            LEARNING_RATE = 0.05
            MAX_LEAF_NODES = 31
            MAX_DEPTH = 6
            MIN_SAMPLES_LEAF = 200
            L2_REGULARIZATION = 10.0

            OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
            print(f"EXPERIMENT_ID={EXPERIMENT_ID} | OUTPUT_ROOT={OUTPUT_ROOT} | SMOKE_ONLY={SMOKE_ONLY}")
            """,
        ),
        _code_cell("nb18-module", full_source),
        _code_cell(
            "nb18-train",
            """
            t0 = time.perf_counter()
            rollout_dir = find_adaptive_rollout_root(INPUT_ROOT, explicit=ROLLOUT_ROOT, smoke=SMOKE_ONLY)
            print("Resolved rollout_dir:", rollout_dir, flush=True)

            teacher = load_frozen_adaptive_teacher(rollout_dir)
            save_frozen_teacher(OUTPUT_ROOT, teacher)
            print(
                f"Verified frozen teacher: config={teacher['config_sha256'][:12]} "
                f"policy={teacher['policy_sha256'][:12]}",
                flush=True,
            )

            x_fit, y_fit, x_val, y_val, ep_logs = build_v3_dataset_from_rollouts(
                rollout_dir,
                smoke=SMOKE_ONLY,
                train_fraction=TRAIN_FRACTION,
                purge_steps=PURGE_STEPS,
                stride=STRIDE,
                max_zones_per_step=MAX_ZONES_PER_STEP,
                seed=SEED,
            )
            print(
                f"Dataset built in {time.perf_counter() - t0:.1f}s: "
                f"episodes={len(ep_logs)} | x_fit={x_fit.shape} | x_val={x_val.shape}",
                flush=True,
            )

            # Kiểm tra nhanh thang đo vật lý °C của outdoor_temperature_c và supply_temperature_c
            oat_col = FEATURE_NAMES_V3_PHYS.index("outdoor_temperature_c")
            sat_col = FEATURE_NAMES_V3_PHYS.index("supply_temperature_c")
            print(
                f"Physical sanity check: OAT_C=[{x_fit[:, oat_col].min():.1f}, {x_fit[:, oat_col].max():.1f}] | "
                f"SAT_C=[{x_fit[:, sat_col].min():.1f}, {x_fit[:, sat_col].max():.1f}]",
                flush=True,
            )

            trained_models: dict[str, dict] = {}
            filename_map = {"hist_gbm": "zone_boosting_hgb.npz", "lightgbm": "zone_boosting_lgbm.npz"}

            for backend in TRAIN_BACKENDS:
                tb = time.perf_counter()
                try:
                    model, info = fit_v3_tree_model(
                        x_fit,
                        y_fit,
                        x_val,
                        y_val,
                        backend=backend,
                        max_iter=MAX_ITER,
                        learning_rate=LEARNING_RATE,
                        max_leaf_nodes=MAX_LEAF_NODES,
                        max_depth=MAX_DEPTH,
                        min_samples_leaf=MIN_SAMPLES_LEAF,
                        l2_regularization=L2_REGULARIZATION,
                        random_state=SEED,
                    )
                except ImportError as exc:
                    print(f"[SKIP] backend={backend} unavailable: {exc}", flush=True)
                    continue

                out_file = OUTPUT_ROOT / filename_map[backend]
                model.save(out_file)
                reloaded = CompiledZoneForestV3.load(out_file)
                np.testing.assert_array_equal(model.predict(x_val[:512]), reloaded.predict(x_val[:512]))

                file_sha = sha256_file(out_file)
                info["filename"] = out_file.name
                info["sha256"] = file_sha
                info["train_seconds"] = round(time.perf_counter() - tb, 2)
                trained_models[backend] = info

                im = info["imitation_metrics"]
                print(
                    f"[TRAINED {backend:8s}] {out_file.name} ({file_sha[:12]}) in {info['train_seconds']:.1f}s | "
                    f"Val MAE={im['val_mae']:.5f} (damper={im['val_damper_mae']:.5f}, reheat={im['val_reheat_mae']:.5f}) "
                    f"vs mean_base={im['train_mean_baseline_val_mae']:.5f}",
                    flush=True,
                )
                for tgt in TARGET_FIELDS:
                    top8 = sorted(info["split_counts"][tgt].items(), key=lambda kv: -kv[1])[:8]
                    print(f"  Top splits ({backend} / {tgt}): {top8}", flush=True)

            if not trained_models:
                raise RuntimeError("No boosting backend succeeded!")

            report = {
                "schema_version": 1,
                "status": "smoke_training_only" if SMOKE_ONLY else "trained_not_closed_loop_validated",
                "feature_version": FEATURE_VERSION_V3,
                "feature_names": list(FEATURE_NAMES_V3_PHYS),
                "rollout_collection_sha256": sha256_file(rollout_dir / "distillation_collection.json"),
                "teacher_config_sha256": teacher["config_sha256"],
                "teacher_policy_sha256": teacher["policy_sha256"],
                "split": {
                    "train_fraction": TRAIN_FRACTION,
                    "purge_steps": PURGE_STEPS,
                    "stride": STRIDE,
                    "max_zones_per_step": MAX_ZONES_PER_STEP,
                    "seed": SEED,
                },
                "fit_rows": int(len(x_fit)),
                "val_rows": int(len(x_val)),
                "episodes": ep_logs,
                "models": trained_models,
            }
            (OUTPUT_ROOT / "boosting_v3_training_report.json").write_text(
                json.dumps(report, indent=2) + "\\n", encoding="utf-8"
            )
            print("Saved boosting_v3_training_report.json successfully!", flush=True)
            """,
        ),
    ]
    return _notebook(cells)


def build_validate_notebook() -> dict:
    full_source = _load_module_source(inference_only=False)
    cells = [
        _md_cell(
            "md-nb19-intro",
            """
            # 19 — Validate Adaptive Boosting V3 trên 10 kịch bản Holdout (Song song 4 CPU)

            Đánh giá vòng kín đầy đủ **10 kịch bản holdout** (`building_train_7`, `building_train_8` × 8.640 bước, `seed = 42`) trên cùng nền **Frozen `AdaptivePlantPolicy`** (`0.01984`):
            1. `adaptive_teacher` (mốc chuẩn frozen `a4b5ef33...`)
            2. `hgb_direct` (HistGBM V3, thay toàn bộ tầng Zone — so 1-1 với `MLP V5` và `Ridge V2`)
            3. `lgbm_direct` (LightGBM V3, thay toàn bộ tầng Zone)
            4. `lgbm_cold_gated` *(hoặc `hgb_cold_gated`)* (cùng model V3 nhưng chỉ kích hoạt trong regime sưởi lạnh sâu trên Frozen Plant)

            **Cách chạy trên Kaggle:**
            1. `Accelerator: None (CPU)`, **`Internet: Off`**.
            2. **Add Input:** gắn **Smart Buildings Competition** + **Output của Notebook 18 (`adaptive-boosting-v3`)**.
            3. Chạy thử `MODE = "smoke"` (~1–2 phút) để kiểm chứng không lỗi, sau đó đổi `MODE = "full"` và bấm **Save Version → Save & Run All** (~1.5–2.5 giờ chạy nền trên 4 CPU workers, có receipt tự resume).
            """,
        ),
        _code_cell(
            "nb19-config",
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
            EXPERIMENT_ID = "adaptive-boosting-v3-val10"
            OUTPUT_ROOT = Path("/kaggle/working") / EXPERIMENT_ID
            BUNDLE_DIR: str | None = None  # None: tự tìm boosting_v3_training_report.json
            NUM_WORKERS = min(4, os.cpu_count() or 1)
            SEED = 42

            OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
            print(f"MODE={MODE} | NUM_WORKERS={NUM_WORKERS} | OUTPUT_ROOT={OUTPUT_ROOT}")
            """,
        ),
        _code_cell(
            "nb19-locate",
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


            def locate_v3_bundle(input_root: Path = INPUT_ROOT, explicit: str | None = BUNDLE_DIR) -> Path:
                if explicit is not None:
                    p = Path(explicit).resolve()
                    if not (p / "boosting_v3_training_report.json").is_file():
                        raise FileNotFoundError(f"Missing boosting_v3_training_report.json in {p}")
                    return p
                matches = sorted({p.parent.resolve() for p in input_root.rglob("boosting_v3_training_report.json")})
                if len(matches) != 1:
                    raise ValueError(f"Expected exactly 1 NB18 output bundle; found {len(matches)}: {matches}")
                return matches[0]


            COMP_ROOT = locate_competition_root()
            if str(COMP_ROOT) not in sys.path:
                sys.path.insert(0, str(COMP_ROOT))
            BUNDLE_PATH = locate_v3_bundle()
            print("COMP_ROOT  :", COMP_ROOT)
            print("BUNDLE_PATH:", BUNDLE_PATH)
            """,
        ),
        _code_cell("nb19-module", full_source),
        _code_cell(
            "nb19-run-validation",
            """
            teacher = load_frozen_adaptive_teacher(BUNDLE_PATH)
            train_report = json.loads((BUNDLE_PATH / "boosting_v3_training_report.json").read_text(encoding="utf-8"))
            print(
                f"Teacher verified: config={teacher['config_sha256'][:12]} | "
                f"policy={teacher['policy_sha256'][:12]} | train_status={train_report['status']}",
                flush=True,
            )

            hgb_path = BUNDLE_PATH / "zone_boosting_hgb.npz"
            lgbm_path = BUNDLE_PATH / "zone_boosting_lgbm.npz"

            candidates: list[tuple[str, Path | None, str]] = [("adaptive_teacher", None, "direct")]
            if hgb_path.is_file():
                candidates.append(("hgb_direct", hgb_path, "direct"))
            if lgbm_path.is_file():
                candidates.append(("lgbm_direct", lgbm_path, "direct"))
                candidates.append(("lgbm_cold_gated", lgbm_path, "cold_gated"))
            elif hgb_path.is_file():
                candidates.append(("hgb_cold_gated", hgb_path, "cold_gated"))

            if len(candidates) == 1:
                raise FileNotFoundError(f"No compiled V3 .npz models found under {BUNDLE_PATH}")

            if MODE == "smoke":
                scenarios = (HOLDOUT_10_SCENARIOS[7], HOLDOUT_10_SCENARIOS[8])  # fairbanks_8, phoenix_4
                steps = 288
            elif MODE == "full":
                scenarios = HOLDOUT_10_SCENARIOS
                steps = 8640
            else:
                raise ValueError(f"Unsupported MODE: {MODE!r}")

            report = run_v3_holdout_evaluation(
                comp_dir=COMP_ROOT,
                teacher=teacher,
                candidates=candidates,
                output_dir=OUTPUT_ROOT,
                scenarios=scenarios,
                steps=steps,
                seed=SEED,
                resume=True,
                num_workers=NUM_WORKERS,
            )
            print("=== SUMMARY TABLE ===", flush=True)
            for row in report["summaries"]:
                print(
                    f"  {row['policy']:18s} ({row['boosting_mode']:12s}) | score={row['mean_score']:.5f} | "
                    f"C={row['mean_comfort_regret']:.4f} E={row['mean_energy_cost']:.4f} Cb={row['mean_carbon_emission']:.4f} | "
                    f"active={row['mean_tree_active_steps']:.0f} fb={row['total_fallback_steps']}",
                    flush=True,
                )
            print("=== PAIRED GATES VS ADAPTIVE_TEACHER ===", flush=True)
            print(json.dumps(report["comparisons"], indent=2), flush=True)
            """,
        ),
    ]
    return _notebook(cells)


def build_submission_notebook() -> dict:
    inference_source = _load_module_source(inference_only=True)
    cells = [
        _md_cell(
            "md-nb20-intro",
            """
            # 20 — Standalone Pure-NumPy Submission: Adaptive Boosting V3 (Frozen Plant + GBDT Zone)

            - **Cấu hình bắt buộc trên Kaggle:** `Accelerator: None (CPU)`, **`Internet: Off`** (thuần NumPy, 0 import `sklearn`/`lightgbm`/`torch`).
            - **Input cần gắn:**
              1. Competition: **`Smart Buildings Competition`** (`neurips-2026-smart-buildings`).
              2. Output của **Notebook 18 (`adaptive-boosting-v3`)** (chứa `teacher/` + `zone_boosting_hgb.npz` / `zone_boosting_lgbm.npz`).
            - **Cách chọn bản nộp (sau khi xem bảng Holdout 10 ở Notebook 19):**
              - Đổi `MODEL_FILENAME` (`"zone_boosting_lgbm.npz"` hoặc `"zone_boosting_hgb.npz"`),
              - Đổi `BOOSTING_MODE` (`"direct"` hoặc `"cold_gated"`),
              - Dán `EXPECTED_MODEL_SHA256` từ `boosting_v3_training_report.json` để khóa cứng phiên bản model.
            """,
        ),
        _code_cell("nb20-inference-core", inference_source),
        _code_cell(
            "nb20-submission-server",
            """
            import json
            import os
            from pathlib import Path
            import sys

            for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
                os.environ[_k] = "1"

            INPUT_ROOT = Path("/kaggle/input")

            # === Ứng viên thắng cuộc từ NB 19 (lgbm_cold_gated: Holdout 10 = 0.019776 vs 0.019837, PASS cả 2 gate) ===
            MODEL_FILENAME = "zone_boosting_lgbm.npz"
            BOOSTING_MODE = "cold_gated"
            COLD_BOOST_ALPHA = 1.0
            EXPECTED_MODEL_SHA256: str | None = "ed84a743803053fe72f0cbeec6b5eec6f41984edac976ae187a523015b82e3f9"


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
                raise FileNotFoundError(f"Could not locate competition folder under {INPUT_ROOT}")


            def _locate_model_file(filename: str) -> Path:
                matches = sorted(INPUT_ROOT.rglob(filename))
                if not matches:
                    raise FileNotFoundError(f"Could not find {filename} under {INPUT_ROOT}")
                if EXPECTED_MODEL_SHA256 is not None:
                    exact = [p for p in matches if sha256_file(p) == EXPECTED_MODEL_SHA256]
                    if len(exact) == 1:
                        return exact[0]
                    raise ValueError(
                        f"No single {filename} matched EXPECTED_MODEL_SHA256={EXPECTED_MODEL_SHA256}"
                    )
                if len(matches) != 1:
                    raise ValueError(f"Found multiple {filename}: {matches}. Set EXPECTED_MODEL_SHA256.")
                return matches[0]


            COMP_FOLDER = _locate_competition_folder()
            for _p in (str(COMP_FOLDER), str(COMP_FOLDER / "kaggle_evaluation")):
                if _p not in sys.path:
                    sys.path.insert(0, _p)

            from kaggle_evaluation import smart_buildings_inference_server as sb_server

            MODEL_PATH = _locate_model_file(MODEL_FILENAME)
            TEACHER = load_frozen_adaptive_teacher(find_teacher_dir(INPUT_ROOT))
            POLICY_CLS = build_adaptive_boosting_v3_policy_class(
                TEACHER,
                model_path=MODEL_PATH,
                expected_model_sha256=EXPECTED_MODEL_SHA256,
                boosting_mode=BOOSTING_MODE,
                cold_boost_alpha=COLD_BOOST_ALPHA,
                policy_name=f"adaptive_boosting_v3_{BOOSTING_MODE}",
            )

            identity = {
                "method": "Frozen AdaptivePlantPolicy + Pure-NumPy Boosting V3",
                "model_file": str(MODEL_PATH),
                "model_sha256": sha256_file(MODEL_PATH),
                "boosting_mode": BOOSTING_MODE,
                "teacher_config_sha256": TEACHER["config_sha256"],
                "teacher_policy_sha256": TEACHER["policy_sha256"],
            }
            Path("/kaggle/working/boosting_v3_submission_identity.json").write_text(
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
    NB18_PATH.write_text(json.dumps(build_train_notebook(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    NB19_PATH.write_text(json.dumps(build_validate_notebook(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    NB20_PATH.write_text(json.dumps(build_submission_notebook(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {NB18_PATH}")
    print(f"Wrote {NB19_PATH}")
    print(f"Wrote {NB20_PATH}")


if __name__ == "__main__":
    main()
