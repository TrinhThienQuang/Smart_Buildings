"""Frozen-model 2x2 closed-loop validation, also embedded in Kaggle notebook 07."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd

HOLDOUT_PAIRS = (
    ("building_train_7", "atlanta_8"),
    ("building_train_7", "denver_5"),
    ("building_train_7", "fairbanks_7"),
    ("building_train_7", "phoenix_3"),
    ("building_train_7", "singapore_6"),
    ("building_train_8", "atlanta_1"),
    ("building_train_8", "denver_6"),
    ("building_train_8", "fairbanks_8"),
    ("building_train_8", "phoenix_4"),
    ("building_train_8", "singapore_7"),
)
POLICY_KEYS = ("pid_original", "pid_upgraded", "mlp_original", "mlp_upgraded")
V2_MODEL_SHA256 = "d0bad8cba9b48b8b3bda305975d375e1927abeaee8852a4a1196a633371678c6"


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    """Replace only complete JSON files, so an interruption cannot create a cache hit."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def find_frozen_model(input_root, expected_sha256=V2_MODEL_SHA256, explicit=None):
    candidates = [Path(explicit)] if explicit else sorted(Path(input_root).rglob("zone_mlp.npz"))
    matches = [p.resolve() for p in candidates if p.is_file() and sha256_file(p) == expected_sha256]
    if not matches:
        raise ValueError("Không có zone_mlp.npz khớp SHA-256 của model v2. Gắn Output exp-quang-mlp Version 4.")
    return matches[0]  # Duplicate files with this same hash contain identical bytes.


def build_policy_classes(model_path, learned_cls, upgraded_cls, baseline_cls):
    """Wrap all controllers with unique output names and inference diagnostics."""
    classes = {}
    for key in POLICY_KEYS:
        is_mlp = key.startswith("mlp_")
        upgraded = key.endswith("upgraded")
        base = learned_cls if is_mlp else (upgraded_cls if upgraded else baseline_cls)

        def make_class(key=key, base=base, is_mlp=is_mlp, upgraded=upgraded):
            class AuditedPolicy(base):
                name = key
                last_instance = None

                def __init__(self, building_meta_data, action_spec):
                    if is_mlp:
                        super().__init__(building_meta_data, action_spec, model_path=model_path,
                                         use_upgraded_plant=upgraded)
                    else:
                        super().__init__(building_meta_data, action_spec)
                    self.action_calls = 0
                    type(self).last_instance = self

                def get_action(self, obs):
                    action = super().get_action(obs)
                    continuous = np.asarray(action["continuous_action"])
                    discrete = np.asarray(action["discrete_action"])
                    if (not np.isfinite(continuous).all() or np.any(np.abs(continuous) > 1)
                            or not np.isin(discrete, [0, 1]).all()):
                        raise ValueError(f"Invalid action from {key}")
                    self.action_calls += 1
                    return action
            return AuditedPolicy
        classes[key] = make_class()
    return classes


def summarize_results(rows, pairs, steps):
    """Never label partial or smoke runs as a ten-scenario holdout result."""
    expected = {(b, w, p) for b, w in pairs for p in POLICY_KEYS}
    actual = {(r["building"], r["weather"], r["policy"]) for r in rows}
    if actual != expected or len(rows) != len(expected):
        raise ValueError("Missing or duplicate scenario/policy results")
    frame = pd.DataFrame(rows)
    if not (frame["total_steps"] == steps).all() or not np.isfinite(frame["score"]).all():
        raise ValueError("Incomplete episode or nonfinite score")
    if (frame["fallback_steps"] > 0).any():
        raise ValueError("MLP fallback occurred; inspect logs before accepting this evaluation")
    wide = frame.pivot(index=["building", "weather"], columns="policy", values="score")
    for candidate, reference, label in (
        ("pid_upgraded", "pid_original", "plant_effect_with_pid"),
        ("mlp_original", "pid_original", "mlp_effect_original_plant"),
        ("mlp_upgraded", "pid_upgraded", "mlp_effect_upgraded_plant"),
        ("mlp_upgraded", "mlp_original", "plant_effect_with_mlp"),
        ("mlp_upgraded", "pid_original", "combined_effect"),
    ):
        wide[label] = wide[candidate] - wide[reference]  # Negative means improvement.
    full_holdout = steps == 8640 and set(pairs) == set(HOLDOUT_PAIRS)
    report = {
        "status": "complete_holdout_10" if full_holdout else "smoke_or_subset_only",
        "scenario_count": len(pairs), "steps_per_episode": steps,
        "metric": "mean_scenarios(abs(total_reward / actual_steps)); lower is better",
        "mean_score": {p: float(wide[p].mean()) for p in POLICY_KEYS},
        "mean_effects_candidate_minus_reference": {
            c: float(wide[c].mean()) for c in wide.columns if c not in POLICY_KEYS
        },
        "mlp_upgraded_wins_vs_upgraded_pid": int((wide["mlp_upgraded"] < wide["pid_upgraded"]).sum()),
        "note": "Development validation used for model selection; not an independent final test. "
                "Plant is a bundle of sensor-band, worst-zone and pump changes. "
                "This experiment does not isolate zone-v1 versus zone-v2 features.",
    }
    return frame, wide.reset_index(), report


def run_ablation(comp_dir, model_path, output_dir, policy_classes, *, policy_source_sha256,
                 steps=8640, pairs=HOLDOUT_PAIRS, seed=42, evaluator=None,
                 policy_keys=POLICY_KEYS, summarizer=None, extra_manifest=None):
    """Run or resume only with identical model, code, configs, data and environment."""
    comp_dir, model_path, output_dir = map(lambda p: Path(p).resolve(), (comp_dir, model_path, output_dir))
    pairs = tuple(tuple(p) for p in pairs)
    if not 1 <= steps <= 8640 or not pairs or len(set(pairs)) != len(pairs) or not set(pairs) <= set(HOLDOUT_PAIRS):
        raise ValueError("Use 1..8640 steps and unique official holdout pairs")
    if len(set(policy_keys)) != len(policy_keys) or set(policy_classes) != set(policy_keys):
        raise ValueError("All configured policies are required without duplicates")
    if evaluator is None:
        from smart_buildings.evaluate import evaluate_policy_for_config
        evaluator = evaluate_policy_for_config
    output_dir.mkdir(parents=True, exist_ok=True)
    source_root = comp_dir / "smart_buildings"
    files = set(source_root.rglob("*.py")) | set((source_root / "weather").rglob("*.csv"))
    for building, weather in pairs:
        scenario = source_root / "training_scenarios" / building / weather
        if not (scenario / "config.gin").is_file():
            raise FileNotFoundError(scenario / "config.gin")
        files.update(p for p in scenario.iterdir() if p.is_file())
    source_hashes = {str(p.relative_to(comp_dir)): sha256_file(p) for p in sorted(files)}
    manifest = {
        "schema_version": 1, "model_sha256": sha256_file(model_path),
        "policy_source_sha256": policy_source_sha256,
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "source_hashes": source_hashes, "pairs": [list(p) for p in pairs],
        "policies": list(policy_keys), "steps": steps, "python_numpy_seed": seed,
        "scenario_seeds": "Unchanged Gin convection seeds and occupancy constructor defaults; preserved source hashes",
        "python": platform.python_version(),
        "packages": {p: importlib.metadata.version(p) for p in (
            "numpy", "numba", "pandas", "scipy", "gymnasium", "gin-config", "protobuf", "holidays")},
    }
    if extra_manifest is not None:
        # Normalize tuples to JSON lists before comparison on a resumed run.
        manifest["experiment"] = json.loads(json.dumps(extra_manifest, allow_nan=False))
    manifest_path = output_dir / "manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("Manifest khác lần chạy trước. Dùng OUTPUT_DIR mới để tránh trộn thí nghiệm.")
    elif any(output_dir.iterdir()):
        raise ValueError("Output đã có dữ liệu nhưng thiếu manifest. Dùng thư mục mới.")
    else:
        write_json(manifest_path, manifest)
    manifest_sha = sha256_file(manifest_path)
    rows = []
    previous_cwd = Path.cwd()
    try:
        os.chdir(comp_dir)  # Official Gin paths are relative to competition root.
        for building, weather in pairs:
            for key in policy_keys:
                policy_cls = policy_classes[key]
                result_dir = output_dir / building / weather
                receipt_path = result_dir / key / "evaluation_receipt.json"
                summary_path = result_dir / key / "summary.json"
                if receipt_path.exists():
                    receipt = json.loads(receipt_path.read_text())
                    if receipt["manifest_sha256"] != manifest_sha or receipt["summary_sha256"] != sha256_file(summary_path):
                        raise ValueError(f"Invalid cached result: {receipt_path}")
                    row = receipt["row"]
                    if (row["building"], row["weather"], row["policy"], row["total_steps"]) != (building, weather, key, steps):
                        raise ValueError(f"Mismatched receipt: {receipt_path}")
                    print(f"RESUME {building}/{weather} {key}: {row['score']:.6f}", flush=True)
                else:
                    random.seed(seed)
                    np.random.seed(seed)
                    started = time.perf_counter()
                    print(f"RUN {building}/{weather} {key} ({steps} steps)", flush=True)
                    summary = evaluator(result_dir, source_root / "training_scenarios" / building / weather,
                                        key, policy_cls, steps)
                    if summary["total_steps"] != steps or not np.isfinite(summary["total_reward"]):
                        raise ValueError(f"Incomplete/nonfinite episode: {building}/{weather}/{key}")
                    instance = policy_cls.last_instance
                    row = {"building": building, "weather": weather, "policy": key,
                           "total_steps": summary["total_steps"], "total_reward": summary["total_reward"],
                           "score": abs(float(summary["total_reward"]) / summary["total_steps"]),
                           "elapsed_seconds": time.perf_counter() - started,
                           "fallback_steps": int(getattr(instance, "fallback_steps", 0)),
                           "prediction_steps": int(getattr(instance, "prediction_steps", 0)),
                           "action_calls": int(instance.action_calls)}
                    if row["fallback_steps"] or row["action_calls"] != steps or (key.startswith("mlp_") and row["prediction_steps"] != steps):
                        raise ValueError(f"Inference diagnostics failed: {row}")
                    for field in ("avg_occupancy", "total_normalized_productivity_regret",
                                  "total_normalized_energy_cost", "total_normalized_carbon_emission",
                                  "productivity_weight", "energy_weight", "carbon_weight"):
                        if field in summary:
                            row[field] = summary[field]
                    write_json(receipt_path, {"manifest_sha256": manifest_sha,
                               "summary_sha256": sha256_file(summary_path), "row": row})
                rows.append(row)
                pd.DataFrame(rows).to_csv(output_dir / "progress.csv", index=False)
    finally:
        os.chdir(previous_cwd)
    frame, comparison, report = (summarizer or summarize_results)(rows, pairs, steps)
    frame.to_csv(output_dir / "per_scenario.csv", index=False)
    comparison.to_csv(output_dir / "paired_comparison.csv", index=False)
    write_json(output_dir / "ablation_report.json", report)
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    import argparse
    from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy
    from smart_buildings.learning import zone_mlp

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--competition-root", type=Path, default=Path.cwd())
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=8640)
    parser.add_argument("--smoke", action="store_true", help="Two extreme scenarios; not full holdout")
    args = parser.parse_args()
    model_path = find_frozen_model(args.model.parent, explicit=args.model)
    zone_mlp.MLPNumpyModel.load(model_path)
    policies = build_policy_classes(model_path, zone_mlp.LearnedZoneMLPPolicy,
                                    zone_mlp._get_upgraded_teacher_class(), PIDWaterResetPolicy)
    run_ablation(args.competition_root, model_path, args.output, policies,
                 policy_source_sha256=sha256_file(zone_mlp.__file__), steps=args.steps,
                 pairs=(HOLDOUT_PAIRS[2], HOLDOUT_PAIRS[8]) if args.smoke else HOLDOUT_PAIRS)


if __name__ == "__main__":
    main()
