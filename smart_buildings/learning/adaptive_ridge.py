"""Adaptive Plant + Ridge Zone hybrid controller and 10-holdout evaluator.

Loads the frozen Adaptive Plant teacher (`teacher/adaptive_plant_policy.py` and
`teacher/best_config.json`) produced by `14_collect_adaptive_rollouts` and
overrides per-zone `(damper, reheat)` actions with a trained `RidgeModel`
(`zone-v1` or `zone-v2`). Runs pure-NumPy with `Internet: Off` on Kaggle.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import importlib.util
import json
import multiprocessing
import os
from pathlib import Path
import random
import sys
from typing import Any, Callable, Mapping, Sequence

import numpy as np

try:
    from smart_buildings.learning.zone_baseline import RidgeModel, ZoneFeatureEncoder
except ModuleNotFoundError:  # pragma: no cover - standalone Kaggle snapshot fallback
    from zone_baseline import RidgeModel, ZoneFeatureEncoder  # type: ignore[no-redef]

FROZEN_TEACHER_CONFIG_SHA256 = (
    "a4b5ef33f5b47b46d17a6f600cb80337f65184960e97aeab285d361957607038"
)
FROZEN_TEACHER_POLICY_SHA256 = (
    "1b243673f716b37349b70fc7e34cb866c4e21f31284236d689ef7eca28644cb7"
)

HOLDOUT_10_SCENARIOS: tuple[tuple[str, str], ...] = (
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

SMOKE_2_SCENARIOS: tuple[tuple[str, str], ...] = (
    ("building_train_7", "fairbanks_7"),
    ("building_train_8", "phoenix_4"),
)


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def find_teacher_dir(input_root: str | Path, explicit: str | Path | None = None) -> Path:
    """Locate directory containing `adaptive_plant_policy.py` and `best_config.json`."""
    if explicit is not None:
        p = Path(explicit)
        candidate = p / "teacher" if (p / "teacher" / "best_config.json").is_file() else p
        if (candidate / "best_config.json").is_file() and (
            candidate / "adaptive_plant_policy.py"
        ).is_file():
            return candidate.resolve()
        raise FileNotFoundError(f"Missing teacher artifacts under {p}")

    root = Path(input_root)
    matches = sorted({
        cfg.parent.resolve()
        for cfg in root.rglob("best_config.json")
        if (cfg.parent / "adaptive_plant_policy.py").is_file()
    })
    if not matches:
        raise FileNotFoundError(
            f"Could not find adaptive_plant_policy.py + best_config.json under {root}"
        )
    # Prefer frozen champion hashes when multiple copies exist across attached inputs.
    frozen = [
        m for m in matches
        if sha256_file(m / "best_config.json") == FROZEN_TEACHER_CONFIG_SHA256
        and sha256_file(m / "adaptive_plant_policy.py") == FROZEN_TEACHER_POLICY_SHA256
    ]
    if frozen:
        return frozen[0]
    if len(matches) == 1:
        return matches[0]
    raise ValueError(
        f"Found multiple teacher directories: {[str(m) for m in matches]}. Set TEACHER_DIR explicitly."
    )


def load_adaptive_teacher(
    teacher_dir: str | Path,
    *,
    expected_config_sha256: str | None = FROZEN_TEACHER_CONFIG_SHA256,
    expected_policy_sha256: str | None = FROZEN_TEACHER_POLICY_SHA256,
) -> dict[str, Any]:
    """Load `AdaptivePlantPolicy` module and `AdaptivePlantConfig` from `teacher_dir`."""
    folder = find_teacher_dir(teacher_dir, explicit=teacher_dir)
    cfg_path = folder / "best_config.json"
    pol_path = folder / "adaptive_plant_policy.py"
    cfg_sha = sha256_file(cfg_path)
    pol_sha = sha256_file(pol_path)
    if expected_config_sha256 and cfg_sha != expected_config_sha256:
        raise ValueError(
            f"Teacher config SHA-256 mismatch: expected {expected_config_sha256}, got {cfg_sha}"
        )
    if expected_policy_sha256 and pol_sha != expected_policy_sha256:
        raise ValueError(
            f"Teacher policy SHA-256 mismatch: expected {expected_policy_sha256}, got {pol_sha}"
        )

    mod_name = f"adaptive_plant_teacher_{pol_sha[:12]}"
    spec = importlib.util.spec_from_file_location(mod_name, pol_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load module spec from {pol_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)

    cfg_dict = json.loads(cfg_path.read_text(encoding="utf-8"))
    config = module.AdaptivePlantConfig(**cfg_dict)
    return {
        "teacher_dir": folder,
        "module": module,
        "config": config,
        "config_dict": cfg_dict,
        "config_sha256": cfg_sha,
        "policy_sha256": pol_sha,
    }


def build_adaptive_ridge_policy_class(
    teacher: Mapping[str, Any],
    *,
    model_path: str | Path | None = None,
    expected_model_sha256: str | None = None,
    policy_name: str = "adaptive_ridge",
) -> type:
    """Create a Policy class combining AdaptivePlantPolicy (Plant) + RidgeModel (Zone)."""
    base_cls = teacher["module"].AdaptivePlantPolicy
    teacher_config = teacher["config"]

    loaded_model: RidgeModel | None = None
    resolved_model_path: Path | None = None
    model_sha: str | None = None
    if model_path is not None:
        resolved_model_path = Path(model_path).resolve()
        model_sha = sha256_file(resolved_model_path)
        if expected_model_sha256 and model_sha != expected_model_sha256:
            raise ValueError(
                f"Model SHA-256 mismatch for {resolved_model_path}: "
                f"expected {expected_model_sha256}, got {model_sha}"
            )
        loaded_model = RidgeModel.load(resolved_model_path)

    class AdaptiveRidgePolicy(base_cls):  # type: ignore[valid-type, misc]
        name = policy_name
        last_instance = None

        def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any = None) -> None:
            super().__init__(building_meta_data, action_spec, config=teacher_config)
            self._action_spec = action_spec
            self.model = loaded_model
            self.model_path = resolved_model_path
            self.model_sha256 = model_sha
            self.encoder = (
                ZoneFeatureEncoder(building_meta_data, feature_version=loaded_model.feature_version)
                if loaded_model is not None
                else None
            )
            self.prediction_steps = 0
            self.fallback_steps = 0
            self.action_calls = 0
            type(self).last_instance = self

        def reset(self) -> None:
            super().reset()
            if getattr(self, "encoder", None) is not None:
                self.encoder.reset()
            self.prediction_steps = 0
            self.fallback_steps = 0
            self.action_calls = 0

        def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
            arr = np.asarray(obs, dtype=np.float32)
            baseline = super().get_action(arr)
            self.action_calls += 1
            continuous = np.asarray(baseline["continuous_action"], dtype=np.float32).copy()
            discrete = np.asarray(baseline["discrete_action"], dtype=np.int32).copy()

            if self.model is not None and self.encoder is not None:
                try:
                    features = self.encoder.transform_step(arr)
                    pred = self.model.predict(features)
                    continuous[self.encoder.action_indices] = pred.astype(np.float32)
                    self.prediction_steps += 1
                except (ValueError, FloatingPointError):
                    self.fallback_steps += 1

            if self._action_spec is not None:
                try:
                    cont_spec = self._action_spec["continuous_action"]
                    disc_spec = self._action_spec["discrete_action"]
                    continuous = np.clip(continuous, cont_spec.low, cont_spec.high).astype(np.float32)
                    discrete = np.clip(discrete, disc_spec.low, disc_spec.high).astype(np.int32)
                except (KeyError, TypeError, AttributeError):
                    pass

            return {"continuous_action": continuous, "discrete_action": discrete}

    return AdaptiveRidgePolicy


def _extract_metrics(summary: Mapping[str, Any], steps: int) -> dict[str, float]:
    total_reward = float(summary["total_reward"])
    if not np.isfinite(total_reward):
        raise ValueError("Nonfinite simulator total_reward")
    comfort = abs(float(summary.get("total_normalized_productivity_regret", 0.0))) / steps
    energy = float(summary.get("total_normalized_energy_cost", 0.0)) / steps
    carbon = float(summary.get("total_normalized_carbon_emission", 0.0)) / steps
    return {
        "total_reward": total_reward,
        "mean_reward": total_reward / steps,
        "score": abs(total_reward / steps),
        "comfort_regret": comfort,
        "energy_cost": energy,
        "carbon_emission": carbon,
    }


_FORK_EVAL_CTX: dict[str, Any] = {}


def _run_single_episode(
    *,
    comp_path: Path,
    out_path: Path,
    label: str,
    building: str,
    weather: str,
    steps: int,
    seed: int,
    policy_cls: type,
    feat_ver: str,
    regime_mode: str,
    model_sha: str,
    teacher_config_sha: str,
    receipt_path: Path,
    evaluator: Callable[..., Mapping[str, Any]],
) -> dict[str, Any]:
    scenario_dir = comp_path / "smart_buildings/training_scenarios" / building / weather
    if not (scenario_dir / "config.gin").is_file():
        raise FileNotFoundError(f"Missing scenario config.gin at {scenario_dir}")

    random.seed(seed)
    np.random.seed(seed)
    ep_dir = out_path / "episodes" / label / building / weather
    summary = evaluator(ep_dir, scenario_dir, label, policy_cls, steps)
    if int(summary["total_steps"]) != steps:
        raise ValueError(
            f"Incomplete episode {building}/{weather}: {summary['total_steps']} != {steps}"
        )
    inst = policy_cls.last_instance
    metrics = _extract_metrics(summary, steps)
    row = {
        "policy": label,
        "feature_version": feat_ver,
        "regime_mode": regime_mode,
        "building": building,
        "weather": weather,
        "steps": steps,
        "seed": seed,
        **metrics,
        "prediction_steps": int(inst.prediction_steps) if inst else 0,
        "fallback_steps": int(inst.fallback_steps) if inst else 0,
        "model_sha256": model_sha,
        "teacher_config_sha256": teacher_config_sha,
        "from_receipt": False,
    }
    tmp = receipt_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
    tmp.replace(receipt_path)
    print(
        f"[DONE ] {label:20s} | {building}/{weather} | "
        f"score={row['score']:.5f} (C={row['comfort_regret']:.4f} "
        f"E={row['energy_cost']:.4f} Cb={row['carbon_emission']:.4f} fb={row['fallback_steps']})",
        flush=True,
    )
    return row


def _fork_worker_run(task: tuple[str, str, str, str]) -> tuple[str, str, str, dict[str, Any]]:
    label, building, weather, receipt_path_str = task
    ctx = _FORK_EVAL_CTX
    meta = ctx["policy_meta"][label]
    row = _run_single_episode(
        comp_path=ctx["comp_path"],
        out_path=ctx["out_path"],
        label=label,
        building=building,
        weather=weather,
        steps=ctx["steps"],
        seed=ctx["seed"],
        policy_cls=ctx["policy_classes"][label],
        feat_ver=meta["feature_version"],
        regime_mode=meta["regime_mode"],
        model_sha=meta["model_sha256"],
        teacher_config_sha=ctx["teacher_config_sha"],
        receipt_path=Path(receipt_path_str),
        evaluator=ctx["evaluator"],
    )
    return label, building, weather, row


def run_adaptive_ridge_evaluation(
    *,
    comp_dir: str | Path,
    teacher: Mapping[str, Any],
    candidates: Mapping[str, str | Path | None],
    output_dir: str | Path,
    scenarios: Sequence[Sequence[str]] = HOLDOUT_10_SCENARIOS,
    steps: int = 8640,
    seed: int = 42,
    resume: bool = True,
    num_workers: int = 1,
    evaluator: Callable[..., Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate one or more Adaptive + Ridge policies on holdout scenarios with receipts."""
    if not candidates:
        raise ValueError("No candidates provided for adaptive ridge evaluation")
    if int(num_workers) < 1:
        raise ValueError(f"num_workers must be >= 1, got {num_workers!r}")
    comp_path = Path(comp_dir).resolve()
    out_path = Path(output_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    pairs: list[tuple[str, str]] = []
    for entry in scenarios:
        b, w = str(entry[0]), str(entry[1])
        if b not in {"building_train_7", "building_train_8"}:
            raise ValueError(f"Holdout evaluation forbids building {b!r}")
        pairs.append((b, w))

    use_default_eval = evaluator is None
    if evaluator is None:
        from smart_buildings.evaluate import evaluate_policy_for_config
        evaluator = evaluate_policy_for_config

    policy_classes: dict[str, type] = {}
    policy_meta: dict[str, dict[str, Any]] = {}
    results_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    pending_tasks: list[tuple[str, str, str, str]] = []

    cwd = Path.cwd()
    try:
        os.chdir(comp_path)
        for label, raw_model_path in candidates.items():
            model_sha = sha256_file(raw_model_path) if raw_model_path is not None else "teacher_only"
            policy_cls = build_adaptive_ridge_policy_class(
                teacher, model_path=raw_model_path, policy_name=label
            )
            policy_classes[label] = policy_cls
            if raw_model_path is not None:
                loaded_info = RidgeModel.load(raw_model_path)
                feat_ver = loaded_info.feature_version
                regime_mode = getattr(loaded_info, "regime_mode", "none")
                alpha_val: float | None = float(loaded_info.alpha)
            else:
                feat_ver = "adaptive_teacher"
                regime_mode = "none"
                alpha_val = None
            policy_meta[label] = {
                "model_path": str(Path(raw_model_path).resolve()) if raw_model_path else None,
                "model_sha256": model_sha,
                "feature_version": feat_ver,
                "regime_mode": regime_mode,
                "alpha": alpha_val,
            }
            receipt_dir = out_path / "receipts" / f"{label}_{model_sha[:12]}"
            receipt_dir.mkdir(parents=True, exist_ok=True)

            for building, weather in pairs:
                receipt_path = receipt_dir / f"{building}__{weather}__s{steps}__seed{seed}.json"
                if resume and receipt_path.is_file():
                    cached = json.loads(receipt_path.read_text(encoding="utf-8"))
                    if (
                        cached.get("model_sha256") == model_sha
                        and cached.get("teacher_config_sha256") == teacher["config_sha256"]
                        and cached.get("steps") == steps
                        and cached.get("seed") == seed
                    ):
                        row = dict(cached)
                        row["policy"] = label
                        row.setdefault("regime_mode", regime_mode)
                        row["from_receipt"] = True
                        results_by_key[(label, building, weather)] = row
                        print(f"[CACHE] {label:20s} | {building}/{weather} | score={row['score']:.5f}", flush=True)
                        continue
                pending_tasks.append((label, building, weather, str(receipt_path)))

        can_fork = (
            int(num_workers) > 1
            and len(pending_tasks) > 1
            and use_default_eval
            and "fork" in multiprocessing.get_all_start_methods()
        )
        if can_fork:
            workers = min(int(num_workers), len(pending_tasks), os.cpu_count() or int(num_workers))
            print(
                f"Running {len(pending_tasks)} uncached episodes in parallel across {workers} CPU workers (fork)...",
                flush=True,
            )
            _FORK_EVAL_CTX.clear()
            _FORK_EVAL_CTX.update(
                {
                    "comp_path": comp_path,
                    "out_path": out_path,
                    "steps": steps,
                    "seed": seed,
                    "policy_classes": policy_classes,
                    "policy_meta": policy_meta,
                    "teacher_config_sha": teacher["config_sha256"],
                    "evaluator": evaluator,
                }
            )
            try:
                mp_ctx = multiprocessing.get_context("fork")
                with ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as pool:
                    futures = [pool.submit(_fork_worker_run, t) for t in pending_tasks]
                    for fut in as_completed(futures):
                        lbl, bld, wth, row = fut.result()
                        results_by_key[(lbl, bld, wth)] = row
            finally:
                _FORK_EVAL_CTX.clear()
        else:
            if int(num_workers) > 1 and len(pending_tasks) > 1 and use_default_eval:
                print(
                    "Note: fork start method unavailable on this OS; running sequentially.",
                    flush=True,
                )
            for label, building, weather, receipt_path_str in pending_tasks:
                meta = policy_meta[label]
                row = _run_single_episode(
                    comp_path=comp_path,
                    out_path=out_path,
                    label=label,
                    building=building,
                    weather=weather,
                    steps=steps,
                    seed=seed,
                    policy_cls=policy_classes[label],
                    feat_ver=meta["feature_version"],
                    regime_mode=meta["regime_mode"],
                    model_sha=meta["model_sha256"],
                    teacher_config_sha=teacher["config_sha256"],
                    receipt_path=Path(receipt_path_str),
                    evaluator=evaluator,
                )
                results_by_key[(label, building, weather)] = row
    finally:
        os.chdir(cwd)

    rows: list[dict[str, Any]] = [
        results_by_key[(label, building, weather)]
        for label in candidates
        for building, weather in pairs
    ]

    summaries: list[dict[str, Any]] = []
    for label in candidates:
        sub = [r for r in rows if r["policy"] == label]
        summaries.append({
            "policy": label,
            "feature_version": policy_meta[label]["feature_version"],
            "regime_mode": policy_meta[label]["regime_mode"],
            "alpha": policy_meta[label]["alpha"],
            "num_scenarios": len(sub),
            "mean_score": float(np.mean([r["score"] for r in sub])),
            "mean_comfort_regret": float(np.mean([r["comfort_regret"] for r in sub])),
            "mean_energy_cost": float(np.mean([r["energy_cost"] for r in sub])),
            "mean_carbon_emission": float(np.mean([r["carbon_emission"] for r in sub])),
            "total_fallback_steps": int(sum(r["fallback_steps"] for r in sub)),
            "model_sha256": policy_meta[label]["model_sha256"],
        })
    summaries.sort(key=lambda item: item["mean_score"])

    res_cols = [
        "policy", "feature_version", "regime_mode", "building", "weather", "steps", "seed",
        "score", "mean_reward", "total_reward", "comfort_regret", "energy_cost",
        "carbon_emission", "prediction_steps", "fallback_steps", "model_sha256",
        "teacher_config_sha256", "from_receipt",
    ]
    with (out_path / "evaluation_results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=res_cols)
        w.writeheader()
        w.writerows(rows)

    sum_cols = list(summaries[0].keys())
    with (out_path / "evaluation_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sum_cols)
        w.writeheader()
        w.writerows(summaries)

    report = {
        "schema_version": 1,
        "status": "full_holdout_10" if (steps == 8640 and len(pairs) == 10) else "smoke_only",
        "steps_per_episode": steps,
        "seed": seed,
        "num_workers": int(num_workers),
        "teacher_config_sha256": teacher["config_sha256"],
        "teacher_policy_sha256": teacher["policy_sha256"],
        "policies": policy_meta,
        "summaries": summaries,
    }
    (out_path / "evaluation_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report
