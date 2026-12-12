#!/usr/bin/env python3
"""Fast closed-loop diagnostic & ablation runner on selected scenarios."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import time
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np

from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy
from smart_buildings.evaluate import (
    create_building_meta_data,
    load_hybrid_environment,
    validate_action,
)
from smart_buildings.learning.adaptive_plant_policy import AdaptivePlantConfig, AdaptivePlantPolicy
from smart_buildings.smart_control.utils.scenario_generator import SimulationTracker

REPO_ROOT = Path(__file__).resolve().parents[1]


def run_episode(
    scenario: str,
    policy_name: str,
    cfg_dict: dict[str, float] | None,
    steps: int,
    scenarios_dir: Path,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    gin_path = scenarios_dir / scenario / "config.gin"
    env = load_hybrid_environment(gin_path)
    tracker = SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    meta = create_building_meta_data(env, gin_path.parent)
    spec = env.action_spec()
    if policy_name == "pid_water":
        policy = PIDWaterResetPolicy(meta, spec)
    else:
        policy = AdaptivePlantPolicy(meta, spec, AdaptivePlantConfig(**(cfg_dict or {})))

    tracker.reset()
    obs = tracker.last_obs
    total_reward = 0.0
    actual = 0

    for _ in range(steps):
        act = validate_action(policy.get_action(obs), spec)
        obs, reward, term, trunc, _ = tracker.step(act)
        total_reward += float(reward)
        actual += 1
        if term or trunc:
            break

    prod_sum = sum(float(r.get("normalized_productivity_regret", 0.0)) for r in tracker.reward_components)
    energy_sum = sum(float(r.get("normalized_energy_cost", 0.0)) for r in tracker.reward_components)
    carbon_sum = sum(float(r.get("normalized_carbon_emission", 0.0)) for r in tracker.reward_components)

    return {
        "scenario": scenario,
        "policy": policy_name,
        "steps": actual,
        "score": abs(total_reward / max(1, actual)),
        "total_reward": total_reward,
        "productivity_regret": prod_sum,
        "energy_cost": energy_sum,
        "carbon_emission": carbon_sum,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def _worker(args: tuple[str, str, dict[str, float] | None, int, str]) -> dict[str, Any]:
    scenario, name, cfg, steps, sdir = args
    return run_episode(scenario, name, cfg, steps, Path(sdir))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1440)
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=["building_train_8/fairbanks_8", "building_train_8/phoenix_4"],
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--config-json", type=Path, default=None)
    args = parser.parse_args()

    scenarios_dir = REPO_ROOT / "smart_buildings" / "training_scenarios"
    base_cfg = (
        AdaptivePlantConfig.from_json(args.config_json).to_dict()
        if args.config_json
        else AdaptivePlantConfig().to_dict()
    )

    jobs: list[tuple[str, str, dict[str, float] | None, int, str]] = []
    for scen in args.scenarios:
        jobs.append((scen, "pid_water", None, args.steps, str(scenarios_dir)))
        jobs.append((scen, "adaptive_default", base_cfg, args.steps, str(scenarios_dir)))

    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        results = list(pool.map(_worker, jobs))

    for r in results:
        print(
            f"{r['scenario']:30s} | {r['policy']:18s} | steps={r['steps']:4d} | "
            f"score={r['score']:.5f} | prod={r['productivity_regret']:8.2f} | "
            f"eng={r['energy_cost']:7.2f} | carb={r['carbon_emission']:7.2f} | {r['elapsed_s']}s"
        )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
