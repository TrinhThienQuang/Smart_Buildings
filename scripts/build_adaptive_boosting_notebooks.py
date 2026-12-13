"""Generate clean, report-ready Kaggle notebooks 13 (train/ablation) & 14 (submission).

Single source of truth:
- `notebooks/boosting/13_train_adaptive_boosting.ipynb`: 3 simple modes:
  1. `smoke` (~2 min): verify bit-for-bit parity with Quang's `AdaptivePlantPolicy` (0.02128)
     and preview the 3 simple contextual knobs on `fairbanks_8` & `phoenix_4`.
  2. `train_boosting` (~20–30 min CPU): collect leak-free train rollouts from
     `AdaptivePlantPolicy` (buildings 1,2,4,5), train Reward-Weighted Pure-NumPy Boosting
     (`zone-v3-ctx`, 24 causal features: `direct` distillation + `residual` bounded correction),
     and print Top Feature Split Counts for the course report.
  3. `validate_holdout_10`: evaluate clean 1-variable ablations (`anchor`, `occ_only`,
     `climate_only`, `occ_climate`, `boosting_distilled`, `ctx_plus_boosting`) on all
     10 holdout scenarios (`buildings 7, 8` × 8,640 steps) with Score/Comfort/Energy/Carbon.
- `notebooks/boosting/14_submission_adaptive_boosting.ipynb`: Pure-NumPy standalone Kaggle submission
  (`Internet: Off`, zero `sklearn`/`lightgbm`/`torch` imports).
"""
from __future__ import annotations

import json
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "smart_buildings/learning/adaptive_contextual.py"
TRAIN_NOTEBOOK_PATH = ROOT / "notebooks/boosting/13_train_adaptive_boosting.ipynb"
SUBMISSION_NOTEBOOK_PATH = ROOT / "notebooks/boosting/14_submission_adaptive_boosting.ipynb"
STRIP_MARKER = "# === Training & Validation Helpers (stripped from submission notebook 14) ==="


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
    module_source = _load_module_source(inference_only=False)
    cells = [
        _md_cell(
            "md-intro",
            """
            # 13 — Simple Contextual Margin (3 nút) + Pure-NumPy Tree Boosting trên nền `AdaptivePlantPolicy`

            **Thiết kế tinh gọn để dễ hiểu, kiểm chứng sạch từng biến và bảo vệ báo cáo môn Machine Learning:**
            1. **Nền giữ nguyên của nhóm:** `AdaptivePlantPolicy` (`TEAM_ADAPTIVE_V1_CONFIG`, holdout 10 = `0.01984`, Public LB = `0.02128`).
            2. **3 nút ngữ cảnh trực quan (đánh vào `57.9%` Energy + Carbon còn lại):**
               - `occ_empty_margin_scale = 0.0`: bỏ margin khi tòa nhà trống (`num_occupants == 0`).
               - `cold_margin_delta_k = -0.25`: nới nhẹ margin khi trời cực lạnh (`fairbanks_8`, Carbon chiếm 40% loss).
               - `hot_margin_delta_k = -0.35`: nới nhẹ margin khi trời cực nóng (`phoenix_4`, Energy chiếm 46% loss).
            3. **Trọng tâm ML (Tree Boosting thuần NumPy, `zone-v3-ctx` 24 đặc trưng nhân quả):**
               - Train cây nông (`max_depth=4`, `L2=20`) có **Reward-Weighted** trên 8 kịch bản TRAIN (`buildings 1,2,4,5`, 0 leakage) từ Teacher mới `AdaptivePlantPolicy`:
                 - `zone_boosting_distilled.npz` (**Distillation**): so thẳng với V1 Boosting học `pid_water` (`0.07506`).
                 - `zone_boosting_residual.npz` (**Bounded Residual**): hiệu chỉnh nhẹ tầng Zone có chặn biên `±0.20`.

            **Cách chạy trên Kaggle (`Accelerator: None (CPU)`, `Internet: Off`, chỉ cần gắn `Smart Buildings Competition`):**
            - `MODE = "smoke"` (~2–3 phút): kiểm tra chạy sạch & xác nhận `neutral_parity=OK`.
            - `MODE = "train_boosting"` (~20–30 phút): thu rollout train từ Teacher mới + train 2 model Boosting + in Top Feature Importance.
            - `MODE = "validate_holdout_10"` (~3–4 giờ chạy nền, tự lưu receipt chống gián đoạn): chấm bảng so sánh đầy đủ trên 10 kịch bản holdout (`buildings 7, 8` × 8.640 bước).
            """,
        ),
        _code_cell(
            "config",
            """
            from __future__ import annotations

            from concurrent.futures import ProcessPoolExecutor, as_completed
            import csv
            import hashlib
            import json
            import multiprocessing
            import os
            from pathlib import Path
            import sys
            import time
            from typing import Any

            import numpy as np

            for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
                os.environ[_k] = "1"
            os.environ["MPLBACKEND"] = "Agg"

            # === Chọn 1 trong 3 chế độ gọn ===
            MODE = "smoke"  # "smoke" | "train_boosting" | "validate_holdout_10"
            VALIDATION_SUITE = "v2_gated"  # "v2_gated" | "v1_ablation"
            EXPERIMENT_ID = "adaptive-boosting-simple-v1"
            OUTPUT_ROOT = Path("/kaggle/working") / EXPERIMENT_ID
            INPUT_ROOT = Path("/kaggle/input")

            SIMULATION_SEED = 42
            SMOKE_STEPS = 288
            HOLDOUT_STEPS = 8640
            HOLDOUT_WORKERS = min(4, os.cpu_count() or 1)

            # Tham số Tree Boosting (cây nông điều chuẩn mạnh, dễ giải thích)
            BOOSTING_BACKEND = "hist_gbm"  # "hist_gbm" | "lightgbm"
            BOOSTING_FEATURE_VERSION = "zone-v3-ctx"
            TRAIN_STEPS_PER_SCENARIO = 2880
            BOOSTING_MAX_ITER = 120
            BOOSTING_MAX_DEPTH = 4
            BOOSTING_MAX_LEAF_NODES = 15
            BOOSTING_MIN_SAMPLES_LEAF = 500
            BOOSTING_L2 = 20.0
            RESIDUAL_ALPHA_TEST = 0.25
            RESIDUAL_MAX_DELTA = 0.20

            OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
            print(f"MODE={MODE} | OUTPUT_ROOT={OUTPUT_ROOT}")
            """,
        ),
        _code_cell(
            "locate-competition",
            """
            def locate_competition_root(input_root: Path = INPUT_ROOT) -> Path:
                for c in (
                    input_root / "neurips-2026-smart-buildings",
                    input_root / "smart-buildings-competition",
                    Path.cwd(),
                ):
                    if (c / "smart_buildings" / "evaluate.py").exists():
                        return c
                if input_root.exists():
                    for p in input_root.rglob("evaluate.py"):
                        if p.parent.name == "smart_buildings":
                            return p.parent.parent
                raise FileNotFoundError(f"Could not find smart_buildings/evaluate.py under {input_root}")


            def find_file(filename: str, roots: tuple[Path, ...]) -> Path | None:
                for r in roots:
                    if r.exists():
                        matches = sorted(r.rglob(filename))
                        if matches:
                            return matches[0]
                return None


            COMP_ROOT = locate_competition_root()
            if str(COMP_ROOT) not in sys.path:
                sys.path.insert(0, str(COMP_ROOT))
            os.chdir(COMP_ROOT)
            print("COMP_ROOT:", COMP_ROOT)
            """,
        ),
        _code_cell(
            "embed-adaptive-contextual",
            module_source,
        ),
        _code_cell(
            "simulator-runner",
            """
            def sha256_file(path: Path) -> str:
                h = hashlib.sha256()
                with path.open("rb") as f:
                    for chunk in iter(lambda: f.read(1 << 20), b""):
                        h.update(chunk)
                return h.hexdigest()


            def _run_holdout_worker(task: tuple[str, str, str, dict[str, float], dict[str, Any] | None, str | None, int]) -> dict[str, Any]:
                label, b, w, base_dict, ctx_dict, mpath_str, steps = task
                for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
                    os.environ[_k] = "1"
                os.chdir(COMP_ROOT)
                row = run_episode(
                    b,
                    w,
                    AdaptivePlantConfig(**base_dict),
                    ctx_cfg=(SimpleContextConfig(**ctx_dict) if ctx_dict is not None else None),
                    tree_model_path=mpath_str,
                    steps=steps,
                )
                row["label"] = label
                return row


            def run_episode(
                building: str,
                weather: str,
                base_cfg: AdaptivePlantConfig,
                ctx_cfg: SimpleContextConfig | None = None,
                tree_model_path: str | Path | None = None,
                steps: int = HOLDOUT_STEPS,
                capture_rollout: bool = False,
            ) -> dict[str, Any]:
                from smart_buildings.evaluate import (
                    SimulationTracker,
                    create_building_meta_data,
                    load_hybrid_environment,
                    validate_action,
                )

                gin_path = COMP_ROOT / "smart_buildings" / "training_scenarios" / building / weather / "config.gin"
                np.random.seed(SIMULATION_SEED)
                env = load_hybrid_environment(gin_path)
                env.metrics_path = None
                env._occupancy_normalization_constant = 125.0
                meta = create_building_meta_data(env, gin_path.parent)
                spec = env.action_spec()

                if ctx_cfg is None and tree_model_path is None:
                    policy: Any = AdaptivePlantPolicy(meta, spec, config=base_cfg)
                else:
                    policy = ContextualAdaptivePolicy(
                        meta,
                        spec,
                        base_config=base_cfg,
                        contextual_config=ctx_cfg or SimpleContextConfig(),
                        tree_model=tree_model_path,
                    )

                tracker = SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
                tracker.reset()
                obs = tracker.last_obs
                obs_list, act_list, rew_list = [], [], []
                t0 = time.perf_counter()
                total_reward = 0.0
                actual_steps = 0

                for _ in range(steps):
                    obs_arr = np.asarray(obs, dtype=np.float32)
                    act = validate_action(policy.get_action(obs_arr), spec)
                    obs, rew, terminated, truncated, _ = tracker.step(act)
                    rew_f = float(rew)
                    total_reward += rew_f
                    actual_steps += 1
                    if capture_rollout:
                        obs_list.append(obs_arr.copy())
                        act_list.append(np.asarray(act["continuous_action"], dtype=np.float32).copy())
                        rew_list.append(rew_f)
                    if terminated or truncated:
                        break

                comfort = float(sum(r.get("normalized_productivity_regret", 0.0) for r in tracker.reward_components))
                energy = float(sum(r.get("normalized_energy_cost", 0.0) for r in tracker.reward_components))
                carbon = float(sum(r.get("normalized_carbon_emission", 0.0) for r in tracker.reward_components))
                out: dict[str, Any] = {
                    "scenario": f"{building}/{weather}",
                    "building": building,
                    "weather": weather,
                    "steps": actual_steps,
                    "total_reward": float(total_reward),
                    "score": float(abs(total_reward) / max(1, actual_steps)),
                    "comfort_regret": comfort,
                    "energy_cost": energy,
                    "carbon_emission": carbon,
                    "prediction_steps": int(getattr(policy, "prediction_steps", 0)),
                    "fallback_steps": int(getattr(policy, "fallback_steps", 0)),
                    "elapsed_seconds": float(time.perf_counter() - t0),
                }
                if capture_rollout:
                    out["rollout"] = {
                        "metadata": meta,
                        "observations": np.asarray(obs_list, dtype=np.float32),
                        "continuous_actions": np.asarray(act_list, dtype=np.float32),
                        "rewards": np.asarray(rew_list, dtype=np.float64),
                    }
                del env
                return out
            """,
        ),
        _code_cell(
            "run-mode",
            """
            base_cfg_path = find_file("best_config.json", (INPUT_ROOT, OUTPUT_ROOT))
            base_cfg = AdaptivePlantConfig.from_json(base_cfg_path) if base_cfg_path else AdaptivePlantConfig.team_v1()
            print("Base AdaptivePlantConfig:", base_cfg_path or "embedded TEAM_ADAPTIVE_V1_CONFIG (0.02128)")

            presets = SimpleContextConfig.ablation_presets()

            if MODE == "smoke":
                smoke_pairs = (HOLDOUT_10_SCENARIOS[7], HOLDOUT_10_SCENARIOS[8])  # fairbanks_8, phoenix_4
                for b, w in smoke_pairs:
                    r_base = run_episode(b, w, base_cfg, steps=SMOKE_STEPS)
                    r_neutral = run_episode(b, w, base_cfg, ctx_cfg=presets["anchor_neutral"], steps=SMOKE_STEPS)
                    assert abs(r_base["total_reward"] - r_neutral["total_reward"]) < 1e-9, "Neutral parity failed!"
                    r_occ = run_episode(b, w, base_cfg, ctx_cfg=presets["ctx_occ_only"], steps=SMOKE_STEPS)
                    r_clim = run_episode(b, w, base_cfg, ctx_cfg=presets["ctx_climate_only"], steps=SMOKE_STEPS)
                    r_both = run_episode(b, w, base_cfg, ctx_cfg=presets["ctx_occ_climate"], steps=SMOKE_STEPS)
                    print(
                        f"[SMOKE {b}/{w}] anchor={r_base['score']:.5f} (parity=OK) | "
                        f"occ={r_occ['score']:.5f} | clim={r_clim['score']:.5f} | both={r_both['score']:.5f}"
                    )

            elif MODE == "train_boosting":
                assert_no_holdout_leakage(DEFAULT_TRAIN_PANEL)
                teacher_ctx = presets["ctx_occ_climate"]
                x_parts, y_direct_parts, y_res_parts, w_parts = [], [], [], []

                for b, w in DEFAULT_TRAIN_PANEL:
                    ep = run_episode(
                        b, w, base_cfg, ctx_cfg=teacher_ctx, steps=TRAIN_STEPS_PER_SCENARIO, capture_rollout=True
                    )
                    roll = ep["rollout"]
                    meta, obs, teacher_act, rew = (
                        roll["metadata"], roll["observations"], roll["continuous_actions"], roll["rewards"]
                    )

                    anchor_pol = AdaptivePlantPolicy(meta, None, config=base_cfg)
                    anchor_act = np.array([anchor_pol.get_action(o)["continuous_action"] for o in obs], dtype=np.float32)

                    enc = ContextualZoneFeatureEncoder(meta, feature_version=BOOSTING_FEATURE_VERSION)
                    feats = enc.transform_episode(obs)
                    idx = enc.action_indices
                    y_direct = teacher_act[:, idx]
                    y_res = np.clip((teacher_act[:, idx] - anchor_act[:, idx]) / RESIDUAL_MAX_DELTA, -1.0, 1.0)
                    sw = compute_reward_sample_weights(rew)

                    cut = max(1, int(0.8 * len(obs)) - 288)  # temporal 80/20 split + 288-step purge
                    x_parts.append(feats[:cut].reshape(-1, feats.shape[-1]).astype(np.float32))
                    y_direct_parts.append(y_direct[:cut].reshape(-1, 2).astype(np.float32))
                    y_res_parts.append(y_res[:cut].reshape(-1, 2).astype(np.float32))
                    w_parts.append(np.broadcast_to(sw[:cut, None], (cut, feats.shape[1])).reshape(-1).astype(np.float32))
                    print(f"  collected {b}/{w}: teacher_score={ep['score']:.5f}, fit_rows={x_parts[-1].shape[0]}")

                x_all = np.concatenate(x_parts, axis=0)
                y_dir_all = np.concatenate(y_direct_parts, axis=0)
                y_res_all = np.concatenate(y_res_parts, axis=0)
                w_all = np.concatenate(w_parts, axis=0)

                m_dir, info_dir = fit_tree_model(
                    x_all, y_dir_all, sample_weight=w_all,
                    feature_version=BOOSTING_FEATURE_VERSION, backend=BOOSTING_BACKEND, mode="direct", target_scale=1.0,
                    max_iter=BOOSTING_MAX_ITER, max_depth=BOOSTING_MAX_DEPTH, max_leaf_nodes=BOOSTING_MAX_LEAF_NODES,
                    min_samples_leaf=BOOSTING_MIN_SAMPLES_LEAF, l2_regularization=BOOSTING_L2,
                )
                p_dir = OUTPUT_ROOT / "zone_boosting_distilled.npz"
                m_dir.save(p_dir)
                info_dir["sha256"] = sha256_file(p_dir)

                m_res, info_res = fit_tree_model(
                    x_all, y_res_all, sample_weight=w_all,
                    feature_version=BOOSTING_FEATURE_VERSION, backend=BOOSTING_BACKEND, mode="residual", target_scale=RESIDUAL_MAX_DELTA,
                    max_iter=BOOSTING_MAX_ITER, max_depth=BOOSTING_MAX_DEPTH, max_leaf_nodes=BOOSTING_MAX_LEAF_NODES,
                    min_samples_leaf=BOOSTING_MIN_SAMPLES_LEAF, l2_regularization=BOOSTING_L2,
                )
                p_res = OUTPUT_ROOT / "zone_boosting_residual.npz"
                m_res.save(p_res)
                info_res["sha256"] = sha256_file(p_res)

                report = {"n_fit_rows": int(len(x_all)), "distilled": info_dir, "residual": info_res}
                (OUTPUT_ROOT / "boosting_training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

                for tgt in TARGET_FIELDS:
                    top5 = sorted(info_dir["split_counts"][tgt].items(), key=lambda kv: -kv[1])[:8]
                    print(f"Top features (distilled {tgt}): {top5}")
                print("Saved:", p_dir.name, info_dir["sha256"][:12], "|", p_res.name, info_res["sha256"][:12])

            elif MODE == "validate_holdout_10":
                receipt_dir = OUTPUT_ROOT / "holdout10_receipts"
                receipt_dir.mkdir(parents=True, exist_ok=True)

                distilled_path = find_file("zone_boosting_distilled.npz", (OUTPUT_ROOT, INPUT_ROOT))
                residual_path = find_file("zone_boosting_residual.npz", (OUTPUT_ROOT, INPUT_ROOT))
                print("distilled_path:", distilled_path, sha256_file(distilled_path)[:12] if distilled_path else None)
                print("residual_path :", residual_path, sha256_file(residual_path)[:12] if residual_path else None)

                if VALIDATION_SUITE == "v2_gated":
                    candidates = [
                        ("adaptive_anchor", None, None),
                        ("load_gated_margin", presets["load_gated_margin"], None),
                    ]
                    if distilled_path is not None:
                        candidates.extend([
                            ("cold_gated_boost_a0.5", presets["cold_gated_boost_a0.5"], distilled_path),
                            ("cold_gated_boost_a1.0", presets["cold_gated_boost_a1.0"], distilled_path),
                            ("load_margin_plus_cold_boost", presets["load_margin_plus_cold_boost"], distilled_path),
                        ])
                else:
                    candidates = [
                        ("adaptive_anchor", None, None),
                        ("ctx_occ_only", presets["ctx_occ_only"], None),
                        ("ctx_climate_only", presets["ctx_climate_only"], None),
                        ("ctx_occ_climate", presets["ctx_occ_climate"], None),
                    ]
                    if distilled_path is not None:
                        candidates.append((
                            "boosting_distilled",
                            SimpleContextConfig(
                                occ_empty_margin_scale=0.0,
                                cold_margin_delta_k=-0.25,
                                hot_margin_delta_k=-0.35,
                                boosting_mode="direct",
                            ),
                            distilled_path,
                        ))
                    if residual_path is not None:
                        candidates.append((
                            f"ctx_plus_residual_a{RESIDUAL_ALPHA_TEST:.2f}",
                            SimpleContextConfig(
                                occ_empty_margin_scale=0.0,
                                cold_margin_delta_k=-0.25,
                                hot_margin_delta_k=-0.35,
                                boosting_mode="residual",
                                residual_alpha=RESIDUAL_ALPHA_TEST,
                                residual_max_delta=RESIDUAL_MAX_DELTA,
                            ),
                            residual_path,
                        ))

                rows: list[dict[str, Any]] = []
                pending: list[tuple[Path, tuple[str, str, str, dict[str, float], dict[str, Any] | None, str | None, int]]] = []
                base_dict = base_cfg.to_dict()
                for label, ccfg, mpath in candidates:
                    for b, w in HOLDOUT_10_SCENARIOS:
                        rcpt = receipt_dir / f"{label}__{b}__{w}.json"
                        if rcpt.exists():
                            rows.append(json.loads(rcpt.read_text(encoding="utf-8")))
                        else:
                            pending.append((
                                rcpt,
                                (label, b, w, base_dict, ccfg.to_dict() if ccfg is not None else None, str(mpath) if mpath is not None else None, HOLDOUT_STEPS),
                            ))

                print(f"Holdout jobs: {len(rows)} cached, {len(pending)} pending (workers={HOLDOUT_WORKERS})", flush=True)
                if pending:
                    if HOLDOUT_WORKERS > 1 and hasattr(multiprocessing, "get_context") and "fork" in multiprocessing.get_all_start_methods():
                        ctx_mp = multiprocessing.get_context("fork")
                        with ProcessPoolExecutor(max_workers=HOLDOUT_WORKERS, mp_context=ctx_mp) as ex:
                            fut_to_rcpt = {ex.submit(_run_holdout_worker, task): rcpt for rcpt, task in pending}
                            for fut in as_completed(fut_to_rcpt):
                                rcpt = fut_to_rcpt[fut]
                                row = fut.result()
                                tmp_rcpt = rcpt.with_suffix(".json.tmp")
                                tmp_rcpt.write_text(json.dumps(row, indent=2), encoding="utf-8")
                                tmp_rcpt.replace(rcpt)
                                rows.append(row)
                                print(
                                    f"[{row['label']:<22}] {row['scenario']}: score={row['score']:.5f} "
                                    f"(C={row['comfort_regret']:.1f}, E={row['energy_cost']:.1f}, CO2={row['carbon_emission']:.1f}, {row['elapsed_seconds']:.0f}s)",
                                    flush=True,
                                )
                    else:
                        for rcpt, task in pending:
                            row = _run_holdout_worker(task)
                            rcpt.write_text(json.dumps(row, indent=2), encoding="utf-8")
                            rows.append(row)
                            print(
                                f"[{row['label']:<22}] {row['scenario']}: score={row['score']:.5f} "
                                f"(C={row['comfort_regret']:.1f}, E={row['energy_cost']:.1f}, CO2={row['carbon_emission']:.1f}, {row['elapsed_seconds']:.0f}s)",
                                flush=True,
                            )

                rows.sort(key=lambda r: (r["label"], r["scenario"]))
                csv_path = OUTPUT_ROOT / "holdout10_per_scenario.csv"
                with csv_path.open("w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                    writer.writeheader()
                    writer.writerows(rows)

                ref_map = {r["scenario"]: r["score"] for r in rows if r["label"] == "adaptive_anchor"}
                summary = {
                    "status": "complete_holdout_10",
                    "reference_mean": float(np.mean(list(ref_map.values()))),
                    "distilled_sha256": sha256_file(distilled_path) if distilled_path else None,
                    "residual_sha256": sha256_file(residual_path) if residual_path else None,
                    "comparisons": {},
                }
                for label, _, _ in candidates:
                    if label == "adaptive_anchor":
                        continue
                    cand_map = {r["scenario"]: r["score"] for r in rows if r["label"] == label}
                    summary["comparisons"][label] = evaluate_development_gate(cand_map, ref_map)
                (OUTPUT_ROOT / "holdout10_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
                print(json.dumps(summary, indent=2), flush=True)
            else:
                raise ValueError(f"Unsupported MODE: {MODE}")
            """,
        ),
    ]
    return _notebook(cells)


def build_submission_notebook() -> dict:
    inference_source = _load_module_source(inference_only=True)
    cells = [
        _md_cell(
            "md-submit-intro",
            """
            # 14 — Standalone Pure-NumPy Submission: Simple Contextual + Tree Boosting (`AdaptivePlantPolicy`)

            - **Cấu hình Kaggle:** `Accelerator: None (CPU)`, **`Internet: Off`** (thuần NumPy, 0 phụ thuộc ngoài).
            - **Chọn chế độ nộp bằng đúng 1 biến `PRESET_NAME`:**
              - `"ctx_occ_only"` / `"ctx_climate_only"` / `"ctx_occ_climate"` (3 nút ngữ cảnh, không cần file `.npz`), hoặc
              - `"boosting_distilled"` (gắn `zone_boosting_distilled.npz` từ notebook 13), hoặc
              - `"ctx_plus_residual"` (gắn `zone_boosting_residual.npz` từ notebook 13).
            - **Quy tắc an toàn:** Chỉ submit sau khi `holdout10_report.json` của notebook 13 xác nhận thắng mốc `0.01984` trên 10 kịch bản holdout.
            """,
        ),
        _code_cell("embed-inference-policy", inference_source),
        _code_cell(
            "submission-server",
            """
            import hashlib
            from pathlib import Path
            import sys

            INPUT_ROOT = Path("/kaggle/input")
            # Preset thắng tốt nhất từ 13b-validate-adaptive-boosting Version #2 (Holdout 10 = 0.01932 vs 0.01984):
            PRESET_NAME = "load_margin_plus_cold_boost"
            RESIDUAL_ALPHA = 0.25
            EXPECTED_MODEL_SHA256: str | None = "8280d1111e580b1131864d29f6f76388b9dfa669b906fa079541a93cfd78f7d3"


            def _sha256(path: Path) -> str:
                h = hashlib.sha256()
                with path.open("rb") as f:
                    for chunk in iter(lambda: f.read(1 << 20), b""):
                        h.update(chunk)
                return h.hexdigest()


            def _find_input(filename: str) -> Path | None:
                if INPUT_ROOT.exists():
                    matches = sorted(INPUT_ROOT.rglob(filename))
                    if matches:
                        return matches[0]
                return None


            def _locate_competition_folder() -> Path:
                for p in (
                    INPUT_ROOT / "competitions" / "neurips-2026-smart-buildings",
                    INPUT_ROOT / "neurips-2026-smart-buildings",
                    INPUT_ROOT / "smart-buildings-competition",
                ):
                    if (p / "kaggle_evaluation").exists():
                        return p
                if INPUT_ROOT.exists():
                    for match in INPUT_ROOT.rglob("smart_buildings_inference_server.py"):
                        return match.parents[1]
                raise FileNotFoundError(f"Could not locate competition folder under {INPUT_ROOT}")


            COMP_FOLDER = _locate_competition_folder()
            for _p in (str(COMP_FOLDER), str(COMP_FOLDER / "kaggle_evaluation")):
                if _p not in sys.path:
                    sys.path.insert(0, _p)

            from kaggle_evaluation import smart_buildings_inference_server as sb_server


            class TransferPolicy(sb_server.Policy):
                def __init__(self, building_meta_data, action_spec):
                    super().__init__(building_meta_data, action_spec)
                    base_path = _find_input("best_config.json")
                    base_cfg = AdaptivePlantConfig.from_json(base_path) if base_path else AdaptivePlantConfig.team_v1()

                    presets = SimpleContextConfig.ablation_presets()
                    model_path: Path | None = None
                    if PRESET_NAME in presets:
                        ctx_cfg = presets[PRESET_NAME]
                        if ctx_cfg.boosting_mode == "cold_gated":
                            model_path = _find_input("zone_boosting_distilled.npz")
                            if model_path is None:
                                raise FileNotFoundError("Missing zone_boosting_distilled.npz under /kaggle/input")
                    elif PRESET_NAME == "boosting_distilled":
                        model_path = _find_input("zone_boosting_distilled.npz")
                        if model_path is None:
                            raise FileNotFoundError("Missing zone_boosting_distilled.npz under /kaggle/input")
                        ctx_cfg = SimpleContextConfig(
                            occ_empty_margin_scale=0.0, cold_margin_delta_k=-0.25, hot_margin_delta_k=-0.35,
                            boosting_mode="direct",
                        )
                    elif PRESET_NAME == "ctx_plus_residual":
                        model_path = _find_input("zone_boosting_residual.npz")
                        if model_path is None:
                            raise FileNotFoundError("Missing zone_boosting_residual.npz under /kaggle/input")
                        ctx_cfg = SimpleContextConfig(
                            occ_empty_margin_scale=0.0, cold_margin_delta_k=-0.25, hot_margin_delta_k=-0.35,
                            boosting_mode="residual", residual_alpha=RESIDUAL_ALPHA, residual_max_delta=0.20,
                        )
                    else:
                        raise ValueError(f"Unknown PRESET_NAME: {PRESET_NAME}")

                    if model_path is not None and EXPECTED_MODEL_SHA256 is not None:
                        got = _sha256(model_path)
                        if got != EXPECTED_MODEL_SHA256:
                            raise ValueError(f"Model SHA-256 mismatch: {got} != {EXPECTED_MODEL_SHA256}")

                    self._controller = ContextualAdaptivePolicy(
                        building_meta_data, action_spec,
                        base_config=base_cfg, contextual_config=ctx_cfg, tree_model=model_path,
                    )
                    print(f"Loaded {PRESET_NAME} | base={base_path or 'TEAM_ADAPTIVE_V1'} | model={model_path or 'none'}", flush=True)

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
    TRAIN_NOTEBOOK_PATH.write_text(json.dumps(build_train_notebook(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    SUBMISSION_NOTEBOOK_PATH.write_text(json.dumps(build_submission_notebook(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {TRAIN_NOTEBOOK_PATH}")
    print(f"Wrote {SUBMISSION_NOTEBOOK_PATH}")


if __name__ == "__main__":
    main()
