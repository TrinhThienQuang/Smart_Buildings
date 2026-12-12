"""Closed-loop 10-scenario validation for AdaptivePlantPolicy (default + optimized)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy
from smart_buildings.learning.adaptive_plant_policy import AdaptivePlantConfig, AdaptivePlantPolicy
from smart_buildings.learning.mlp_ablation import HOLDOUT_PAIRS, run_ablation, sha256_file

V5_RIDGE_SHA256 = "ed7584e04ac015b4e4ed8192cecd0cffa38dc1010821c51253e3ca5693b0a458"


def find_optional_v5_ridge(input_root: Path, expected_sha256: str = V5_RIDGE_SHA256) -> Path | None:
    if not input_root.exists():
        return None
    for path in sorted(input_root.rglob("zone_ridge.npz")):
        if path.is_file() and sha256_file(path) == expected_sha256:
            return path
    return None


def _wrap_audited(policy_key: str, base_cls: type[Any], *init_args: Any, **init_kwargs: Any) -> type[Any]:
    class AuditedPolicy(base_cls):
        name = policy_key
        last_instance = None

        def __init__(self, building_meta_data, action_spec):
            super().__init__(building_meta_data, action_spec, *init_args, **init_kwargs)
            self.action_calls = 0
            self.prediction_steps = getattr(self, "prediction_steps", 0)
            self.fallback_steps = getattr(self, "fallback_steps", 0)
            type(self).last_instance = self

        def get_action(self, obs):
            action = super().get_action(obs)
            self.action_calls += 1
            return action

    return AuditedPolicy


def build_policies(
    optimized_config: AdaptivePlantConfig | dict[str, Any] | str | Path,
    *,
    ridge_path: Path | None = None,
    reference_cls: type[Any] | None = None,
) -> dict[str, type[Any]]:
    opt_cfg = (
        AdaptivePlantConfig.from_json(optimized_config)
        if isinstance(optimized_config, (str, Path))
        else (AdaptivePlantConfig(**optimized_config) if isinstance(optimized_config, dict) else optimized_config)
    )
    default_cfg = AdaptivePlantConfig()

    policies: dict[str, type[Any]] = {
        "pid_water": _wrap_audited("pid_water", PIDWaterResetPolicy),
        "adaptive_default": _wrap_audited("adaptive_default", AdaptivePlantPolicy, default_cfg),
        "adaptive_optimized": _wrap_audited("adaptive_optimized", AdaptivePlantPolicy, opt_cfg),
    }

    if ridge_path is not None and reference_cls is not None:
        policies["ridge_reference"] = _wrap_audited(
            "ridge_reference", reference_cls, model_path=str(ridge_path)
        )

    return policies


def summarize(rows: list[dict[str, Any]], pairs: tuple[tuple[str, str], ...], steps: int):
    policy_keys = sorted({r["policy"] for r in rows})
    expected = {(b, w, p) for b, w in pairs for p in policy_keys}
    if len(rows) != len(expected) or {(r["building"], r["weather"], r["policy"]) for r in rows} != expected:
        raise ValueError("Missing or duplicate results")

    frame = pd.DataFrame(rows)
    if not (frame.total_steps == steps).all() or not np.isfinite(frame.score).all():
        raise ValueError("Incomplete episode or nonfinite score")

    wide = frame.pivot(index=["building", "weather"], columns="policy", values="score")
    ref_key = "ridge_reference" if "ridge_reference" in wide.columns else "pid_water"
    reference = wide[ref_key]
    full = steps == 8640 and set(pairs) == set(HOLDOUT_PAIRS)

    comparisons: dict[str, Any] = {}
    for key in policy_keys:
        if key == ref_key:
            continue
        delta = wide[key] - reference
        wide[f"{key}_delta_vs_{ref_key}"] = delta
        relative = delta / reference.where(reference > 1e-12)
        worst_rel = None if relative.isna().any() else float(relative.max())
        improvement = 1.0 - float(wide[key].mean() / reference.mean()) if reference.mean() > 1e-12 else None
        loo_worst = float(max((delta.sum() - d) / (len(delta) - 1) for d in delta)) if len(delta) > 1 else None
        comparisons[key] = {
            "reference": ref_key,
            "mean_delta": float(delta.mean()),
            "relative_improvement": improvement,
            "wins": int((delta < 0).sum()),
            "worst_relative_regression": worst_rel,
            "worst_leave_one_out_mean_delta": loo_worst,
            "passes_development_gate": bool(
                full
                and improvement is not None
                and improvement >= 0.05
                and (delta < 0).sum() >= 7
                and worst_rel is not None
                and worst_rel <= 0.10
                and loo_worst is not None
                and loo_worst < 0.0
            ),
        }

    report = {
        "status": "complete_holdout_10" if full else "smoke_or_subset_only",
        "reference_policy": ref_key,
        "mean_score": {k: float(wide[k].mean()) for k in policy_keys},
        "scenario_count": len(pairs),
        "steps_per_episode": steps,
        "comparisons": comparisons,
        "metric": "mean(abs(total_reward / actual_steps)); lower is better",
        "gate": "At least 5% mean improvement, 7/10 wins, <=10% worst relative regression, and improvement in all leave-one-scenario-out means.",
    }
    return frame, wide.reset_index(), report


def run(
    comp_dir: Path,
    config_path: Path,
    output_dir: Path,
    *,
    policy_source_sha256: str,
    steps: int = 8640,
    pairs: tuple[tuple[str, str], ...] = HOLDOUT_PAIRS,
    ridge_path: Path | None = None,
    reference_cls: type[Any] | None = None,
):
    policies = build_policies(config_path, ridge_path=ridge_path, reference_cls=reference_cls)
    return run_ablation(
        comp_dir,
        config_path,
        output_dir,
        policies,
        policy_source_sha256=policy_source_sha256,
        steps=steps,
        pairs=pairs,
        policy_keys=tuple(policies),
        summarizer=summarize,
        extra_manifest={
            "config_json_sha256": sha256_file(config_path),
            "ridge_included": ridge_path is not None and reference_cls is not None,
            "gate_version": "mean5-wins7-worst10-loo-v1",
        },
    )
