"""Budgeted reward search: full 30-day episodes, progressively more train scenarios.

The failed temperature-lead hypotheses are excluded. Candidates vary six plant
parameters around the frozen champion; no test-building data enters selection.
Notebook18 receipts may seed an episode cache only with identical simulator,
policy, Python/package versions, parameters, seed and horizon.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import hashlib
import importlib.metadata
import inspect
import json
import multiprocessing
from pathlib import Path
import platform

import numpy as np

from smart_buildings.learning.adaptive_plant_policy import AdaptivePlantConfig, AdaptivePlantPolicy
from smart_buildings.learning.efficient_adaptive_policy import EfficiencyConfig, EfficientAdaptivePolicy
from smart_buildings.learning import efficiency_experiment as experiment

CHAMPION_SHA = "a4b5ef33f5b47b46d17a6f600cb80337f65184960e97aeab285d361957607038"
SEARCH_SPECS = (
    ("comfort_margin_k", .15, 1.0),
    ("preheat_blend", .4, 1.0),
    ("kp_cool", .1, .45),
    ("ki", .002, .04),
    ("reheat_full_k", 1.3, 3.0),
    ("water_effort_weight", .5, 1.2),
)
PACKAGES = ("numpy", "scipy", "numba", "pandas", "gin-config", "gymnasium")


def json_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def candidate_configs(base, count=8, seed=20261205):
    """Latin-hypercube coverage with fixed pressure reset and zero temperature lead."""
    if not isinstance(count, int) or not 2 <= count <= 32:
        raise ValueError("Use 2..32 new parameter candidates")
    efficiency = asdict(EfficiencyConfig(lead_steps=0.))
    configs = {"champion": {"plant": base.to_dict(), "efficiency": None},
               "pressure_reset": {"plant": base.to_dict(), "efficiency": efficiency}}
    rng = np.random.default_rng(seed)
    columns = [(rng.permutation(count) + rng.random(count)) / count for _ in SEARCH_SPECS]
    for i in range(count):
        changes = {name: float(lo + (hi - lo) * columns[j][i])
                   for j, (name, lo, hi) in enumerate(SEARCH_SPECS)}
        configs[f"trial_{i + 1:02d}"] = {"plant": replace(base, **changes).to_dict(),
                                         "efficiency": dict(efficiency)}
    return configs


def environment_identity(root, panel):
    root = Path(root).resolve()
    package = root / "smart_buildings"
    files = {p for p in package.rglob("*.py") if not p.is_relative_to(package / "learning")}
    files.update((package / "weather").rglob("*.csv"))
    for b, w in panel:
        folder = package / "training_scenarios" / b / w
        if not (folder / "config.gin").is_file():
            raise FileNotFoundError(folder)
        files.update(p for p in folder.iterdir() if p.is_file())
    return {"python": platform.python_version(),
            "packages": {name: importlib.metadata.version(name) for name in PACKAGES},
            "files": {str(p.relative_to(root)): experiment.digest(p) for p in sorted(files)},
            "runtime_sources": {"adaptive_plant_policy.py": experiment.digest(inspect.getfile(AdaptivePlantPolicy)),
                                "efficient_adaptive_policy.py": experiment.digest(inspect.getfile(EfficientAdaptivePolicy))},
            "runner_sha256": experiment.digest(inspect.getfile(experiment._worker))}


def find_evidence(input_root, explicit=None):
    if explicit is not None:
        root = Path(explicit)
        if not (root / "efficiency-full/screen/report.json").is_file():
            raise ValueError("EVIDENCE_ROOT must contain efficiency-full/screen/report.json")
        return root
    matches = [p.parents[2] for p in Path(input_root).rglob("report.json")
               if p.parent.name == "screen" and p.parent.parent.name == "efficiency-full"]
    if len(matches) != 1:
        raise ValueError("Attach exactly one full notebook18 Output or set EVIDENCE_ROOT")
    return matches[0]


def load_evidence(root, base):
    """Read data only; never execute code supplied by an attached Output."""
    root = Path(root)
    screen = root / "efficiency-full/screen"
    manifest_path = screen / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if (manifest.get("steps") != 8640 or manifest.get("seed") != 42
        or set(map(tuple, manifest.get("panel", []))) != set(experiment.TRAIN_PANEL)
        or manifest.get("configs") != experiment.candidates(base)):
        raise ValueError("Notebook18 requires the original full train5 configuration")
    runtime = root / "efficiency_runtime"
    if experiment.digest(runtime / "champion.json") != CHAMPION_SHA:
        raise ValueError("Wrong frozen champion in notebook18 Output")
    expected = {"adaptive_plant_policy.py": inspect.getfile(AdaptivePlantPolicy),
                "efficient_adaptive_policy.py": inspect.getfile(EfficientAdaptivePolicy),
                "efficiency_experiment.py": inspect.getfile(experiment._worker)}
    for name, current in expected.items():
        if experiment.digest(runtime / "smart_buildings/learning" / name) != experiment.digest(current):
            raise ValueError(f"Notebook18 {name} differs from packaged evaluator")
    if (manifest.get("runtime_sources") != {k: experiment.digest(v) for k, v in expected.items() if k != "efficiency_experiment.py"}
        or manifest.get("runner_sha256") != experiment.digest(expected["efficiency_experiment.py"])):
        raise ValueError("Notebook18 runtime manifest does not match archived source")
    manifest_sha = experiment.digest(manifest_path)
    rows = json.loads((screen / "results.json").read_text())
    report = experiment.summarize(rows, experiment.TRAIN_PANEL, tuple(manifest["configs"]), 8640)
    if report != json.loads((screen / "report.json").read_text()):
        raise ValueError("Notebook18 report does not match its episodes")
    for row in rows:
        path = screen / f"{row['building']}__{row['weather']}__{row['policy']}.json"
        receipt = json.loads(path.read_text())
        if (receipt.get("manifest_sha256") != manifest_sha or receipt.get("result") != row
            or receipt.get("result_sha256") != json_sha(row) or row.get("seed") != 42
            or not np.isclose(row["score"], sum(row[k] for k in ("comfort_loss", "energy_loss", "carbon_loss")), rtol=1e-6, atol=1e-9)):
            raise ValueError("Corrupt/inconsistent notebook18 episode receipt")
    previous_environment = {key: manifest[key] for key in
                            ("python", "packages", "files", "runtime_sources", "runner_sha256")}
    return {"environment": previous_environment, "rows": rows, "configs": manifest["configs"],
            "manifest_sha256": manifest_sha, "report_sha256": experiment.digest(screen / "report.json")}


class EpisodeCache:
    def __init__(self, folder, identity):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.identity = identity
        self.hits = 0
        self.executed = 0

    def key(self, b, w, cfg, steps, seed):
        return json_sha({"environment": self.identity, "building": b, "weather": w,
                         "config": cfg, "steps": steps, "seed": seed})

    def read(self, b, w, cfg, steps, seed):
        key = self.key(b, w, cfg, steps, seed)
        path = self.folder / (key + ".json")
        if not path.exists():
            return None
        receipt = json.loads(path.read_text())
        row = receipt["result"]
        if (receipt.get("cache_key") != key or receipt.get("result_sha256") != json_sha(row)
            or (row.get("building"), row.get("weather"), row.get("steps"), row.get("seed")) != (b, w, steps, seed)
            or not np.isfinite(row["score"]) or row["score"] < 0):
            raise ValueError("Episode cache is corrupt")
        self.hits += 1
        return row

    def write(self, row, cfg, origin):
        key = self.key(row["building"], row["weather"], cfg, row["steps"], row["seed"])
        experiment.atomic_json(self.folder / (key + ".json"),
                               {"cache_key": key, "result": row, "result_sha256": json_sha(row), "origin": origin})


def evaluate_cached(root, pool, cache, panel, configs, steps, seed):
    rows, pending = [], {}
    for name, cfg in configs.items():
        for b, w in panel:
            row = cache.read(b, w, cfg, steps, seed)
            if row is not None:
                rows.append({**row, "policy": name})
            else:
                job = (str(root), b, w, name, cfg, steps, seed)
                pending[pool.submit(experiment._worker, job)] = (name, cfg)
    for future in as_completed(pending):
        name, cfg = pending[future]
        row = future.result()
        cache.write(row, cfg, {"kind": "executed", "evaluator_sha256": cache.identity["runner_sha256"]})
        cache.executed += 1
        rows.append({**row, "policy": name})
        print("SEARCH", name, row["building"], row["weather"], f"score={row['score']:.8f}",
              f"new_episodes={cache.executed}", flush=True)
    experiment.summarize(rows, panel, tuple(configs), steps)
    return sorted(rows, key=lambda r: (r["building"], r["weather"], r["policy"]))


def rank_candidates(rows, configs):
    scores = {name: [r["score"] for r in rows if r["policy"] == name] for name in configs if name != "champion"}
    return sorted(scores, key=lambda name: (float(np.mean(scores[name]) + .15 * np.max(scores[name])), name))


def run_search(root, output, base, *, evidence_root=None, mode="full", trials=8,
               search_seed=20261205, seed=42, workers=4):
    if mode not in ("smoke", "full") or workers < 1:
        raise ValueError("Invalid mode/worker count")
    root, output = Path(root).resolve(), Path(output).resolve()
    configs = candidate_configs(base, count=2 if mode == "smoke" else trials, seed=search_seed)
    panel = experiment.TRAIN_PANEL if mode == "full" else experiment.TRAIN_PANEL[:1]
    hard_panel = panel[:2]
    steps = 8640 if mode == "full" else 288
    environment = environment_identity(root, panel)
    evidence = load_evidence(evidence_root, base) if evidence_root is not None else None
    reused = bool(mode == "full" and seed == 42 and evidence is not None and evidence["environment"] == environment)
    identity = {"schema": "full-reward-search-v1", "mode": mode, "steps": steps, "seed": seed,
                "configs": configs, "panel": list(map(list, panel)), "hard_panel": list(map(list, hard_panel)),
                "environment": environment, "search_source_sha256": experiment.digest(__file__),
                "evidence_manifest_sha256": evidence["manifest_sha256"] if evidence else None,
                "evidence_reused": reused, "promotion_count": 3}
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "search_manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != identity:
            raise ValueError("Search source/config/environment changed; use a new output directory")
    elif any(output.iterdir()):
        raise ValueError("Nonempty search directory without manifest")
    else:
        experiment.atomic_json(manifest_path, identity)
    cache = EpisodeCache(output / "episodes", environment)
    if reused:
        for row in evidence["rows"]:
            if row["policy"] not in ("champion", "pressure_reset"):
                continue
            cache.write(row, evidence["configs"][row["policy"]],
                        {"kind": "notebook18", "manifest_sha256": evidence["manifest_sha256"],
                         "report_sha256": evidence["report_sha256"]})
        print("Reused 10 verified notebook18 champion/pressure episodes", flush=True)
    elif evidence is not None:
        print("Notebook18 verified but environment/seed/horizon differs: recomputing baselines; no mixed cache", flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        stage1 = evaluate_cached(root, pool, cache, hard_panel, configs, steps, seed)
        ranking = rank_candidates(stage1, configs)
        experiment.atomic_json(output / "stage1.json", {"ranking": ranking, "rows": stage1,
                               "note": "Full horizon on fewer train pairs; not the final selection metric"})
        promoted = ranking[:3]
        keys = list(dict.fromkeys(("champion", "pressure_reset", *promoted)))
        finalists = {k: configs[k] for k in keys}
        experiment.atomic_json(output / "promoted_configs.json", finalists)
        stage2 = evaluate_cached(root, pool, cache, panel, finalists, steps, seed)
    report = experiment.summarize(stage2, panel, tuple(finalists), steps)
    eligible = [k for k, value in report["comparisons"].items() if value["passes_gate"]]
    selected = min(eligible, key=lambda k: report["comparisons"][k]["mean_score"]) if eligible else None
    report.update(schema="full-reward-search-v1", selected=selected, new_episodes=cache.executed,
                  cache_hits=cache.hits, evidence_reused=reused, search_trials=len(configs) - 2,
                  promoted=promoted, note="Train selection only; validation10 and Kaggle Public remain separate")
    experiment.atomic_json(output / "train_results.json", stage2)
    experiment.atomic_json(output / "search_report.json", report)
    if selected is not None:
        experiment.atomic_json(output / "chosen_candidate.json", {"selected": selected, "candidate": configs[selected],
                               "search_manifest_sha256": experiment.digest(manifest_path)})
    return report
