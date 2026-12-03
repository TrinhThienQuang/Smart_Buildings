"""Direct closed-loop reward optimization for AdaptivePlantConfig.

Optimizes policy parameters directly against simulator episode scores on
training buildings (1, 2, 4, 5) without imitating PID actions.
Uses multi-core CPU evaluation (ProcessPoolExecutor) and incremental JSON
checkpointing so long Kaggle runs remain resumable.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

from smart_buildings.evaluate import (
    create_building_meta_data,
    load_hybrid_environment,
    validate_action,
)
from smart_buildings.learning.adaptive_plant_policy import AdaptivePlantConfig, AdaptivePlantPolicy

# Balanced 8-scenario training panel spanning buildings 1, 2, 4, 5 and all 5 climates
# (with extra representation of extreme cold/hot where baseline regret concentrates).
DEFAULT_TRAIN_PANEL: tuple[tuple[str, str], ...] = (
    ("building_train_1", "fairbanks_1"),
    ("building_train_1", "phoenix_5"),
    ("building_train_2", "phoenix_6"),
    ("building_train_2", "singapore_1"),
    ("building_train_4", "fairbanks_4"),
    ("building_train_4", "denver_2"),
    ("building_train_5", "atlanta_6"),
    ("building_train_5", "singapore_4"),
)


def evaluate_config_on_scenario(
    comp_dir: str | Path,
    building: str,
    weather: str,
    cfg_dict: dict[str, float],
    steps: int,
) -> dict[str, Any]:
    """Run one closed-loop episode for AdaptivePlantPolicy and return score + breakdown."""
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    comp_root = Path(comp_dir).resolve()
    gin_path = comp_root / "smart_buildings" / "training_scenarios" / building / weather / "config.gin"
    prev_cwd = Path.cwd()
    os.chdir(comp_root)  # Official Gin paths are relative to competition root.
    try:
        env = load_hybrid_environment(gin_path)
        meta = create_building_meta_data(env, gin_path.parent)
        spec = env.action_spec()
        policy = AdaptivePlantPolicy(meta, spec, AdaptivePlantConfig(**cfg_dict))

        obs, _ = env.reset()
        total_reward = 0.0
        actual = 0
        for _ in range(steps):
            act = validate_action(policy.get_action(obs), spec)
            obs, reward, term, trunc, _ = env.step(act)
            total_reward += float(reward)
            actual += 1
            if term or trunc:
                break
    finally:
        os.chdir(prev_cwd)
    if actual <= 0 or not np.isfinite(total_reward):
        raise ValueError(f"Invalid episode result for {building}/{weather}")
    return {
        "building": building,
        "weather": weather,
        "steps": actual,
        "score": abs(total_reward / actual),
        "total_reward": total_reward,
    }


def _eval_worker(args: tuple[str, str, str, dict[str, float], int]) -> dict[str, Any]:
    comp_dir, building, weather, cfg_dict, steps = args
    return evaluate_config_on_scenario(comp_dir, building, weather, cfg_dict, steps)


def evaluate_panel(
    comp_dir: Path,
    panel: tuple[tuple[str, str], ...],
    cfg: AdaptivePlantConfig,
    steps: int,
    workers: int = 1,
    worst_weight: float = 0.15,
) -> dict[str, Any]:
    """Evaluate a parameter config across a panel of scenarios."""
    cfg_dict = cfg.to_dict()
    jobs = [(str(comp_dir), b, w, cfg_dict, steps) for b, w in panel]
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            rows = list(pool.map(_eval_worker, jobs))
    else:
        rows = [_eval_worker(j) for j in jobs]
    scores = [r["score"] for r in rows]
    mean_score = float(np.mean(scores))
    max_score = float(np.max(scores))
    objective = mean_score + worst_weight * max_score
    return {
        "objective": objective,
        "mean_score": mean_score,
        "max_score": max_score,
        "scenarios": rows,
    }


def optimize_direct_reward(
    comp_dir: Path,
    output_dir: Path,
    *,
    train_panel: tuple[tuple[str, str], ...] = DEFAULT_TRAIN_PANEL,
    fast_steps: int = 864,
    confirm_steps: int = 2880,
    n_iterations: int = 24,
    pop_size: int = 4,
    seed: int = 42,
    workers: int = 4,
    initial_config: AdaptivePlantConfig | None = None,
) -> dict[str, Any]:
    """Separable Evolution Strategies + top-k confirmation on training scenarios."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    specs = AdaptivePlantConfig.param_specs()
    lo = np.array([s[1] for s in specs], dtype=np.float64)
    hi = np.array([s[2] for s in specs], dtype=np.float64)
    span = hi - lo

    base_cfg = initial_config or AdaptivePlantConfig()
    mean_vec = base_cfg.to_vector()
    sigma = 0.18 * span
    rng = np.random.default_rng(seed)

    history: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    # Evaluate baseline starting point
    best_eval = evaluate_panel(comp_dir, train_panel, base_cfg, fast_steps, workers=workers)
    best_vec = mean_vec.copy()
    best_cfg = base_cfg
    history.append({
        "iter": 0,
        "kind": "init",
        "mean_score": best_eval["mean_score"],
        "max_score": best_eval["max_score"],
        "objective": best_eval["objective"],
        "config": base_cfg.to_dict(),
    })

    # Antithetic Evolution Strategies loop (1+lambda elitist + weighted update)
    top_candidates: list[tuple[float, np.ndarray]] = [(best_eval["objective"], best_vec.copy())]
    for it in range(1, n_iterations + 1):
        candidates: list[np.ndarray] = []
        half = max(1, pop_size // 2)
        for _ in range(half):
            eps = rng.normal(size=len(specs))
            candidates.append(np.clip(mean_vec + sigma * eps, lo, hi))
            candidates.append(np.clip(mean_vec - sigma * eps, lo, hi))
        if len(candidates) < pop_size:
            candidates.append(np.clip(mean_vec + sigma * rng.normal(size=len(specs)), lo, hi))

        evals: list[tuple[float, np.ndarray, dict[str, Any]]] = []
        for cand_vec in candidates:
            cand_cfg = AdaptivePlantConfig.from_vector(cand_vec, base=base_cfg)
            res = evaluate_panel(comp_dir, train_panel, cand_cfg, fast_steps, workers=workers)
            evals.append((res["objective"], cand_vec, res))
            top_candidates.append((res["objective"], cand_vec.copy()))

        evals.sort(key=lambda x: x[0])
        elite_k = max(1, len(evals) // 2)
        weights = np.array([np.log(elite_k + 0.5) - np.log(k + 1) for k in range(elite_k)])
        weights /= weights.sum()
        new_mean = np.sum([w * evals[k][1] for k, w in enumerate(weights)], axis=0)
        mean_vec = np.clip(0.5 * mean_vec + 0.5 * new_mean, lo, hi)
        sigma = np.maximum(0.03 * span, sigma * 0.94)

        if evals[0][0] < best_eval["objective"]:
            best_eval = evals[0][2]
            best_vec = evals[0][1].copy()
            best_cfg = AdaptivePlantConfig.from_vector(best_vec, base=base_cfg)

        history.append({
            "iter": it,
            "kind": "es",
            "iter_best_obj": evals[0][0],
            "best_obj": best_eval["objective"],
            "best_mean_score": best_eval["mean_score"],
            "best_max_score": best_eval["max_score"],
            "elapsed_s": round(time.perf_counter() - t_start, 1),
        })
        (output_dir / "optimization_history.json").write_text(
            json.dumps(history, indent=2) + "\n", encoding="utf-8"
        )
        (output_dir / "best_config.json").write_text(
            json.dumps(best_cfg.to_dict(), indent=2) + "\n", encoding="utf-8"
        )

    # Stage 2: Promote unique top candidates + default to longer confirm_steps horizon
    unique_vecs: list[np.ndarray] = [base_cfg.to_vector()]
    for _, vec in sorted(top_candidates, key=lambda x: x[0]):
        if all(np.linalg.norm((vec - u) / span) > 0.05 for u in unique_vecs):
            unique_vecs.append(vec)
        if len(unique_vecs) >= 4:
            break

    confirm_results: list[dict[str, Any]] = []
    chosen_cfg = base_cfg
    chosen_obj = float("inf")
    for idx, vec in enumerate(unique_vecs):
        cand_cfg = AdaptivePlantConfig.from_vector(vec, base=base_cfg)
        res = evaluate_panel(comp_dir, train_panel, cand_cfg, confirm_steps, workers=workers)
        confirm_results.append({
            "candidate_rank": idx,
            "is_default": idx == 0,
            "mean_score": res["mean_score"],
            "max_score": res["max_score"],
            "objective": res["objective"],
            "config": cand_cfg.to_dict(),
        })
        if res["objective"] < chosen_obj:
            chosen_obj = res["objective"]
            chosen_cfg = cand_cfg

    (output_dir / "best_config.json").write_text(
        json.dumps(chosen_cfg.to_dict(), indent=2) + "\n", encoding="utf-8"
    )
    summary = {
        "train_panel": [list(p) for p in train_panel],
        "fast_steps": fast_steps,
        "confirm_steps": confirm_steps,
        "n_iterations": n_iterations,
        "pop_size": pop_size,
        "default_fast_mean_score": history[0]["mean_score"],
        "best_fast_mean_score": best_eval["mean_score"],
        "confirm_results": confirm_results,
        "chosen_config": chosen_cfg.to_dict(),
        "total_elapsed_s": round(time.perf_counter() - t_start, 1),
    }
    (output_dir / "optimization_report.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary
