"""Seeded full-episode paired experiments with hash-bound, per-episode resume.

All candidates are selected on train buildings. The formerly inspected 7/8
panel is development validation, never an independent hidden-test estimate.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import hashlib
import importlib.metadata
import inspect
import json
import multiprocessing
import os
from pathlib import Path
import platform
import random
import time

import numpy as np

from smart_buildings.learning.adaptive_plant_policy import AdaptivePlantConfig, AdaptivePlantPolicy
from smart_buildings.learning.efficient_adaptive_policy import EfficiencyConfig, EfficientAdaptivePolicy

TRAIN_PANEL = (
    ("building_train_1", "fairbanks_1"),
    ("building_train_1", "phoenix_5"),
    ("building_train_2", "singapore_1"),
    ("building_train_4", "denver_2"),
    ("building_train_5", "atlanta_6"),
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def candidates(base):
    """Small predeclared candidate grid; no 26-dimensional blind search."""
    def candidate(efficiency=None, **overrides):
        return {"plant": replace(base, **overrides).to_dict(),
                "efficiency": asdict(efficiency) if efficiency is not None else None}
    return {
        "champion": candidate(),
        "pressure_reset": candidate(EfficiencyConfig()),
        "lead1": candidate(EfficiencyConfig(lead_steps=1.0)),
        "lead2_margin03": candidate(EfficiencyConfig(lead_steps=2.0), comfort_margin_k=0.3),
    }


def _worker(job):
    root, b, w, name, candidate, steps, seed = job
    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment, validate_action
    random.seed(seed)
    np.random.seed(seed)
    root = Path(root)
    previous = Path.cwd()
    started = time.perf_counter()
    env, original_compute_reward = None, None
    try:
        os.chdir(root)
        config = root / "smart_buildings/training_scenarios" / b / w / "config.gin"
        env = load_hybrid_environment(config)
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0
        # Retain the response actually used by step(). Re-querying reward_info
        # duplicates occupancy/energy accounting and can advance legacy sensors.
        original_compute_reward = env.reward_function.compute_reward
        latest_response = None
        def capture_reward(info):
            nonlocal latest_response
            latest_response = original_compute_reward(info)
            return latest_response
        env.reward_function.compute_reward = capture_reward
        meta, spec = create_building_meta_data(env, config.parent), env.action_spec()
        if candidate["efficiency"] is None:
            policy = AdaptivePlantPolicy(meta, spec, config=candidate["plant"])
        else:
            policy = EfficientAdaptivePolicy(meta, spec, config=candidate["plant"], efficiency=candidate["efficiency"])
        obs, _ = env.reset(seed=seed)
        total, components, trace = 0., np.zeros(3), []
        for step in range(steps):
            raw = policy.get_action(obs)
            if (not np.isfinite(raw["continuous_action"]).all()
                or np.any(np.abs(raw["continuous_action"]) > 1)
                or not np.isin(raw["discrete_action"], [0, 1]).all()):
                raise ValueError("Invalid raw policy action")
            action = validate_action(raw, spec)
            obs, reward, term, trunc, _ = env.step(action)
            if not np.isfinite(reward):
                raise ValueError("Nonfinite reward or rejected action")
            total += float(reward)
            response = latest_response
            if response is None:
                raise ValueError("Environment did not produce a reward response")
            components += (-response.normalized_productivity_regret,
                           response.normalized_energy_cost, response.normalized_carbon_emission)
            if (step + 1) % 288 == 0:
                trace.append({"day": (step + 1) // 288, "cumulative_reward": total})
            if (step + 1) % 1440 == 0:
                print(f"PROGRESS {name} {b}/{w}: {step + 1}/{steps}", flush=True)
            if term or trunc:
                break
        actual = step + 1
        if actual != steps:
            raise ValueError(f"Incomplete episode {actual}/{steps}")
        weights = env.reward_function.weights
        weighted = components * np.array([weights["productivity_weight"], weights["energy_cost_weight"],
                                         weights["carbon_emission_weight"]]) / sum(weights.values()) / actual
        score = abs(total / actual)
        if not np.isclose(weighted.sum(), score, rtol=1e-6, atol=1e-9):
            raise ValueError("Reward component reconstruction failed")
        return {"building": b, "weather": w, "policy": name, "seed": seed, "steps": actual,
                "score": score, "total_reward": total,
                "comfort_loss": float(weighted[0]), "energy_loss": float(weighted[1]),
                "carbon_loss": float(weighted[2]), "daily_trace": trace,
                "elapsed_s": round(time.perf_counter() - started, 2)}
    finally:
        if original_compute_reward is not None:
            env.reward_function.compute_reward = original_compute_reward
        os.chdir(previous)


def summarize(rows, pairs, keys, steps):
    expected = {(b, w, key) for b, w in pairs for key in keys}
    if (len(rows) != len(expected) or {(r["building"], r["weather"], r["policy"]) for r in rows} != expected
        or any(r["steps"] != steps or not np.isfinite(r["score"]) for r in rows)):
        raise ValueError("Missing, duplicate or invalid paired episodes")
    if "champion" not in keys:
        raise ValueError("Champion baseline required")
    comparisons = {}
    reference = np.array([next(r["score"] for r in rows if (r["building"], r["weather"], r["policy"]) == (b, w, "champion")) for b, w in pairs])
    for key in keys:
        values = np.array([next(r["score"] for r in rows if (r["building"], r["weather"], r["policy"]) == (b, w, key)) for b, w in pairs])
        delta = values - reference
        loo = float(max((delta.sum() - d) / (len(delta) - 1) for d in delta)) if len(delta) > 1 else None
        improvement = float(1 - values.mean() / reference.mean()) if reference.mean() > 0 else None
        worst = float(np.max(delta / np.maximum(reference, 1e-12)))
        comparisons[key] = {"mean_score": float(values.mean()), "relative_improvement": improvement,
                            "wins": int((delta < 0).sum()), "worst_relative_regression": worst,
                            "worst_leave_one_out_delta": loo,
                            "passes_gate": bool(steps == 8640 and len(pairs) >= 5 and key != "champion"
                                                and improvement is not None and improvement >= .05
                                                and (delta < 0).sum() >= np.ceil(.7 * len(pairs))
                                                and worst <= .10 and loo is not None and loo < 0)}
    return {"status": "complete_full_episodes" if steps == 8640 else "smoke_only",
            "steps": steps, "scenario_count": len(pairs), "comparisons": comparisons,
            "target_score": .01, "metric": "mean(abs(total_reward / 8640)); lower is better",
            "note": "Local development only. No new Kaggle Public/private score."}


def run(root, output, panel, configs, *, steps=8640, seed=42, workers=3):
    root, output = Path(root).resolve(), Path(output).resolve()
    if not panel or len(set(panel)) != len(panel) or steps < 1 or steps > 8640 or workers < 1:
        raise ValueError("Invalid panel/horizon/worker count")
    if not configs or "champion" not in configs or len(set(configs)) != len(configs):
        raise ValueError("Unique candidates including champion required")
    files = set((root / "smart_buildings").rglob("*.py"))
    files.update((root / "smart_buildings/weather").rglob("*.csv"))
    for b, w in panel:
        files.update(p for p in (root / "smart_buildings/training_scenarios" / b / w).iterdir() if p.is_file())
    identity = {"schema": "efficient-adaptive-experiment-v1", "panel": list(map(list, panel)),
                "configs": configs, "steps": steps, "seed": seed,
                "python": platform.python_version(), "runner_sha256": digest(__file__),
                # Kaggle loads these modules from the notebook output overlay,
                # outside the competition root; hash their actual loaded files.
                "runtime_sources": {"adaptive_plant_policy.py": digest(inspect.getfile(AdaptivePlantPolicy)),
                                    "efficient_adaptive_policy.py": digest(inspect.getfile(EfficientAdaptivePolicy))},
                "packages": {p: importlib.metadata.version(p) for p in ("numpy", "scipy", "numba", "pandas", "gin-config", "gymnasium")},
                "files": {str(p.relative_to(root)): digest(p) for p in sorted(files)}}
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != identity:
            raise ValueError("Source/config/environment changed; use a new output directory")
    elif any(output.iterdir()):
        raise ValueError("Nonempty directory without manifest")
    else:
        atomic_json(manifest, identity)
    manifest_sha = digest(manifest)
    rows, pending = [], []
    for name, cfg in configs.items():
        for b, w in panel:
            path = output / f"{b}__{w}__{name}.json"
            if path.exists():
                cached = json.loads(path.read_text())
                result = cached["result"]
                if (cached["manifest_sha256"] != manifest_sha
                    or hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest() != cached["result_sha256"]
                    or (result["building"], result["weather"], result["policy"], result["steps"], result["seed"]) != (b, w, name, steps, seed)):
                    raise ValueError("Invalid episode cache")
                rows.append(result)
            else:
                pending.append(((str(root), b, w, name, cfg, steps, seed), path))
    # Spawn isolates Gin globals and avoids forking BLAS/Numba threads.
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {pool.submit(_worker, job): path for job, path in pending}
        for future in as_completed(futures):
            row = future.result()
            receipt = {"manifest_sha256": manifest_sha, "result": row,
                       "result_sha256": hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()}
            atomic_json(futures[future], receipt)
            rows.append(row)
            atomic_json(output / "progress.json", {"complete": len(rows), "total": len(panel) * len(configs)})
            print(row["policy"], row["building"], row["weather"], f"score={row['score']:.8f}",
                  f"{len(rows)}/{len(panel)*len(configs)}", flush=True)
    rows.sort(key=lambda r: (r["building"], r["weather"], r["policy"]))
    report = summarize(rows, panel, tuple(configs), steps)
    atomic_json(output / "report.json", report)
    atomic_json(output / "results.json", rows)
    import csv
    columns = ("building", "weather", "policy", "seed", "steps", "score", "comfort_loss", "energy_loss", "carbon_loss", "elapsed_s")
    with (output / "per_scenario.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return report
