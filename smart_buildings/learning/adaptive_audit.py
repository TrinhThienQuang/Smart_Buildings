"""Frozen-artifact confirmation and mechanism ablation; no parameter optimization."""
from __future__ import annotations

from dataclasses import asdict, replace
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import sys
import time
import types

import numpy as np
import pandas as pd

from smart_buildings.learning.mlp_ablation import HOLDOUT_PAIRS, sha256_file, write_json

TRAIN_PAIRS = (
    ("building_train_1", "atlanta_2"), ("building_train_1", "denver_7"),
    ("building_train_1", "fairbanks_1"), ("building_train_1", "phoenix_5"), ("building_train_1", "singapore_8"),
    ("building_train_2", "atlanta_3"), ("building_train_2", "denver_8"),
    ("building_train_2", "fairbanks_2"), ("building_train_2", "phoenix_6"), ("building_train_2", "singapore_1"),
    ("building_train_4", "atlanta_5"), ("building_train_4", "denver_2"),
    ("building_train_4", "fairbanks_4"), ("building_train_4", "phoenix_8"), ("building_train_4", "singapore_3"),
    ("building_train_5", "atlanta_6"), ("building_train_5", "denver_3"),
    ("building_train_5", "fairbanks_5"), ("building_train_5", "phoenix_1"), ("building_train_5", "singapore_4"),
)
ARCHIVED_FILES = ("learning/mlp_ablation.py", "learning/adaptive_plant_policy.py",
                  "learning/direct_reward_optimizer.py", "learning/adaptive_validation.py")
COMPONENTS = ("avg_occupancy", "total_normalized_productivity_regret", "total_normalized_energy_cost",
              "total_normalized_carbon_emission", "productivity_weight", "energy_weight", "carbon_weight")


def load_module(source, name):
    # dataclasses needs the defining module registered, including for frozen inputs.
    module = types.ModuleType(name)
    sys.modules[name] = module
    exec(compile(source, name + ".py", "exec"), module.__dict__)
    return module


def load_artifact(input_root, reference_source, explicit_config=None):
    """Require notebook11 full output and verify its source/config against its receipt."""
    matches = ([Path(explicit_config)] if explicit_config is not None else
               sorted(p for p in Path(input_root).rglob("best_config.json") if p.parent.name == "adaptive-opt-full"))
    if len(matches) != 1:
        raise ValueError(f"Attach exactly one notebook11 full output, or set CONFIG_PATH; found {len(matches)}")
    config_path = matches[0]
    if config_path.parent.name != "adaptive-opt-full":
        raise ValueError("Use adaptive-opt-full/best_config.json; smoke configs are not accepted")
    root = config_path.parent.parent
    source_root = root / "adaptive_plant_runtime"
    source_hashes = {"smart_buildings/" + name: sha256_file(source_root / "smart_buildings" / name)
                     for name in ARCHIVED_FILES}
    aggregate = hashlib.sha256(json.dumps(source_hashes, sort_keys=True).encode()).hexdigest()
    aggregate = hashlib.sha256((aggregate + reference_source).encode()).hexdigest()
    manifest = json.loads((root / "adaptive-val-full/manifest.json").read_text())
    if manifest["policy_source_sha256"] != aggregate:
        raise ValueError("Archived notebook11 source does not match its validation manifest; do not substitute current code")
    if manifest["model_sha256"] != sha256_file(config_path):
        raise ValueError("best_config.json is not the config used in notebook11 full validation")
    validation = json.loads((root / "adaptive-val-full/ablation_report.json").read_text())
    if (validation.get("status") != "complete_holdout_10"
            or not validation.get("comparisons", {}).get("adaptive_optimized", {}).get("passes_development_gate")):
        raise ValueError("Notebook11 must have completed the 10-scenario gate for adaptive_optimized")
    optimization = json.loads((config_path.parent / "optimization_report.json").read_text())
    data = json.loads(config_path.read_text())
    if data != optimization["chosen_config"]:
        raise ValueError("Chosen optimizer config and best_config.json differ")
    panel = tuple(tuple(p) for p in optimization["train_panel"])
    if not panel or len(set(panel)) != len(panel) or not set(panel) <= set(TRAIN_PAIRS):
        raise ValueError("Invalid optimization panel; only train buildings 1/2/4/5 allowed")
    source = (source_root / "smart_buildings/learning/adaptive_plant_policy.py").read_text()
    source_sha = hashlib.sha256(source.encode()).hexdigest()
    module = load_module(source, "frozen_adaptive_" + source_sha[:12])
    if set(data) != set(asdict(module.AdaptivePlantConfig())) or not all(np.isfinite(v) for v in data.values()):
        raise ValueError("Config must contain all and only finite fields from the archived policy")
    config = module.AdaptivePlantConfig(**data)
    return {"module": module, "config": config, "source": source, "config_bytes": config_path.read_bytes(),
            "optimization_panel": panel, "source_sha256": source_sha, "config_sha256": sha256_file(config_path),
            "prior_validation_mean": validation["mean_score"]["adaptive_optimized"]}


def plan(artifact, mode):
    if mode == "generalization":
        pairs = tuple(p for p in TRAIN_PAIRS if p not in artifact["optimization_panel"])
        if not pairs:
            raise ValueError("No unused optimization pairs remain")
        return pairs, ("frozen_optimized", "adaptive_default"), 8640
    if mode == "ablation":
        return HOLDOUT_PAIRS, ("frozen_optimized", "no_lookahead", "no_damping", "coupled_heat_pressure"), 8640
    if mode == "smoke":
        return (HOLDOUT_PAIRS[7], HOLDOUT_PAIRS[8]), (
            "frozen_optimized", "no_lookahead", "no_damping", "coupled_heat_pressure"), 288
    raise ValueError("MODE must be smoke, generalization or ablation")


def build_policies(artifact, keys):
    source, module, config = artifact["source"], artifact["module"], artifact["config"]
    classes = {}
    for key in keys:
        base = module.AdaptivePlantPolicy
        cfg = config
        if key == "adaptive_default":
            cfg = module.AdaptivePlantConfig()
        elif key == "no_damping":
            # Commands span [-1,1], so max_du=2 removes the slew limit entirely.
            # This is an ablation override, intentionally outside optimizer's max_du<=1 search bound.
            cfg = replace(config, u_ema_alpha=1., max_du_per_step=2., cool_pressure_ema_alpha=1.)
        elif key == "coupled_heat_pressure":
            needle = "if u >= 0.0 and cold_ambient:"
            if source.count(needle) != 1:
                raise ValueError("Archived pressure branch differs; cannot apply a precise ablation")
            patched = source.replace(needle, "if False:  # audit: use coupled pressure in every climate")
            base = load_module(patched, "coupled_pressure_" + artifact["source_sha256"][:12]).AdaptivePlantPolicy
        elif key not in {"frozen_optimized", "no_lookahead"}:
            raise ValueError(f"Unknown ablation: {key}")

        def make(key=key, base=base, cfg=cfg):
            class Audited(base):
                name = key
                last_instance = None

                def __init__(self, metadata, action_spec):
                    super().__init__(metadata, action_spec, config=cfg)
                    self.action_calls = 0
                    type(self).last_instance = self

                def get_action(self, obs):
                    if key == "no_lookahead":
                        obs = np.asarray(obs).copy()
                        if self.comfort_soon_idx is None or self.comfort_now_idx is None:
                            raise ValueError("Lookahead ablation requires both comfort flags")
                        obs[self.comfort_soon_idx] = obs[self.comfort_now_idx]
                    action = super().get_action(obs)
                    cont, disc = action["continuous_action"], action["discrete_action"]
                    if (cont.shape != (self.n_continuous,) or disc.shape != (self.n_discrete,)
                            or not np.isfinite(cont).all() or np.any(np.abs(cont) > 1)
                            or not np.isin(disc, [0, 1]).all()):
                        raise ValueError(f"Invalid raw action: {key}")
                    self.action_calls += 1
                    return action
            return Audited
        classes[key] = make()
    return classes


def summarize(rows, pairs, keys, steps, mode):
    expected = {(b, w, k) for b, w in pairs for k in keys}
    if len(rows) != len(expected) or {(r["building"], r["weather"], r["policy"]) for r in rows} != expected:
        raise ValueError("Missing or duplicate scenario/controller rows")
    frame = pd.DataFrame(rows)
    if (not (frame.total_steps == steps).all() or not (frame.action_calls == steps).all()
            or not np.isfinite(frame.score).all()):
        raise ValueError("Incomplete episode or invalid score")
    wide = frame.pivot(index=["building", "weather"], columns="policy", values="score")
    for key in keys:
        if key != "frozen_optimized":
            wide[key + "_minus_frozen"] = wide[key] - wide.frozen_optimized
    grouped = frame.assign(climate=frame.weather.str.rsplit("_", n=1).str[0]).groupby(["climate", "policy"]).score.mean()
    report = {"status": "smoke_only" if steps != 8640 else "complete_" + mode,
              "scenario_count": len(pairs), "steps_per_episode": steps,
              "mean_score": {k: float(wide[k].mean()) for k in keys},
              "mean_delta_variant_minus_frozen": {k: float((wide[k] - wide.frozen_optimized).mean())
                                                  for k in keys if k != "frozen_optimized"},
              "climate_means": {c: {k: float(grouped.loc[c, k]) for k in keys}
                                for c in frame.weather.str.rsplit("_", n=1).str[0].unique()},
              "metric": "mean(abs(total_reward / actual_steps)); lower is better",
              "note": "Frozen confirmation only; no tuning or automatic submission. Unused pairs are not new buildings "
                      "or hidden test data. Ablations remove one mechanism from the same optimized config, without "
                      "re-optimization; effects interact and must not be summed. Reward components are normalized, not kWh/kgCO2."}
    return frame, wide.reset_index(), report


def run(comp_dir, artifact, output, mode="generalization", evaluator=None, *, test_steps=None):
    comp_dir, output = Path(comp_dir).resolve(), Path(output).resolve()
    pairs, keys, steps = plan(artifact, mode)
    if test_steps is not None:
        if not 1 <= test_steps <= steps:
            raise ValueError("Invalid test horizon")
        steps = test_steps
    policies = build_policies(artifact, keys)
    if evaluator is None:
        from smart_buildings.evaluate import evaluate_policy_for_config
        evaluator = evaluate_policy_for_config
    files = set((comp_dir / "smart_buildings").rglob("*.py")) | set((comp_dir / "smart_buildings/weather").rglob("*.csv"))
    for b, w in pairs:
        scenario = comp_dir / "smart_buildings/training_scenarios" / b / w
        if not (scenario / "config.gin").is_file():
            raise FileNotFoundError(scenario)
        files.update(p for p in scenario.iterdir() if p.is_file())
    identity = {"schema": "adaptive-frozen-audit-v1", "mode": mode, "pairs": [list(p) for p in pairs],
                "policies": list(keys), "steps": steps, "seed": 42,
                "config_sha256": artifact["config_sha256"], "policy_sha256": artifact["source_sha256"],
                "optimization_panel": [list(p) for p in artifact["optimization_panel"]],
                "runner_sha256": sha256_file(__file__), "python": platform.python_version(),
                "packages": {p: importlib.metadata.version(p) for p in ("numpy", "numba", "pandas", "scipy", "gin-config", "gymnasium")},
                "simulator_files": {str(p.relative_to(comp_dir)): sha256_file(p) for p in sorted(files)}}
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != identity:
            raise ValueError("Manifest changed; use a new output directory, never mix cached episodes")
    elif any(output.iterdir()):
        raise ValueError("Output is nonempty without a manifest")
    else:
        write_json(manifest, identity)
    frozen = output / "frozen_artifact"
    frozen.mkdir(exist_ok=True)
    (frozen / "best_config.json").write_bytes(artifact["config_bytes"])
    (frozen / "adaptive_plant_policy.py").write_text(artifact["source"])
    manifest_sha = sha256_file(manifest)
    rows, previous_cwd = [], Path.cwd()
    try:
        os.chdir(comp_dir)
        for b, w in pairs:
            for key in keys:
                result = output / b / w
                receipt = result / key / "audit_receipt.json"
                summary_path = result / key / "summary.json"
                if receipt.exists():
                    cached = json.loads(receipt.read_text())
                    if cached["manifest_sha256"] != manifest_sha or cached["summary_sha256"] != sha256_file(summary_path):
                        raise ValueError("Invalid cached receipt")
                    row = cached["row"]
                    if (row["building"], row["weather"], row["policy"], row["total_steps"], row["action_calls"]) != (b, w, key, steps, steps):
                        raise ValueError("Mismatched receipt")
                    print("RESUME", b, w, key, flush=True)
                else:
                    random.seed(42)
                    np.random.seed(42)
                    started = time.perf_counter()
                    print("RUN", b, w, key, steps, flush=True)
                    summary = evaluator(result, comp_dir / "smart_buildings/training_scenarios" / b / w, key, policies[key], steps)
                    calls = policies[key].last_instance.action_calls
                    if summary["total_steps"] != steps or calls != steps or not np.isfinite(summary["total_reward"]):
                        raise ValueError("Episode incomplete; not accepted")
                    row = {"building": b, "weather": w, "policy": key, "total_steps": steps, "action_calls": calls,
                           "total_reward": summary["total_reward"], "score": abs(float(summary["total_reward"]) / steps),
                           "elapsed_seconds": time.perf_counter() - started,
                           **{k: summary[k] for k in COMPONENTS if k in summary}}
                    write_json(receipt, {"manifest_sha256": manifest_sha, "summary_sha256": sha256_file(summary_path), "row": row})
                rows.append(row)
                pd.DataFrame(rows).to_csv(output / "progress.csv", index=False)
    finally:
        os.chdir(previous_cwd)
    frame, comparison, report = summarize(rows, pairs, keys, steps, mode)
    frame.to_csv(output / "per_scenario.csv", index=False)
    comparison.to_csv(output / "paired_comparison.csv", index=False)
    write_json(output / "audit_report.json", report)
    print(json.dumps(report, indent=2), flush=True)
    return report
