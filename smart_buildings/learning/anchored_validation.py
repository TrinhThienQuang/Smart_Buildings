"""Predeclared comparison on 10 scenarios: frozen Ridge, bounded MLP, pump-only."""
from __future__ import annotations

import numpy as np
import pandas as pd

from smart_buildings.learning.anchored_mlp import AnchoredZoneMLPPolicy, load_bundle
from smart_buildings.learning.mlp_ablation import HOLDOUT_PAIRS, run_ablation

SETTINGS = {"ridge_reference": (0., False), "mlp_alpha025": (.25, False),
            "mlp_alpha050": (.5, False), "mlp_alpha100": (1., False),
            "ridge_pumpfix": (0., True)}


def build_policies(bundle, reference_cls=None):
    classes = {}
    for key, (alpha, pump) in SETTINGS.items():
        def make(key=key, alpha=alpha, pump=pump):
            class Policy(AnchoredZoneMLPPolicy):
                name = key
                last_instance = None

                def __init__(self, building_meta_data, action_spec):
                    super().__init__(building_meta_data, action_spec, bundle, alpha=alpha, pump_fix=pump)
                    self.reference = (reference_cls(building_meta_data, action_spec,
                                      model_path=str(bundle / "zone_ridge.npz"))
                                      if key == "ridge_reference" and reference_cls is not None else None)
                    type(self).last_instance = self

                def get_action(self, obs):
                    action = super().get_action(obs)
                    if self.reference is not None:
                        expected = self.reference.get_action(obs)
                        for field in action:
                            np.testing.assert_array_equal(action[field], expected[field],
                                                          err_msg="Ridge reference differs from V5 plant")
                    return action
            return Policy
        classes[key] = make()
    return classes


def summarize(rows, pairs, steps):
    expected = {(b, w, p) for b, w in pairs for p in SETTINGS}
    if len(rows) != len(expected) or {(r["building"], r["weather"], r["policy"]) for r in rows} != expected:
        raise ValueError("Missing or duplicate results")
    frame = pd.DataFrame(rows)
    if (not (frame.total_steps == steps).all() or not (frame.action_calls == steps).all()
            or not (frame.prediction_steps == steps).all() or (frame.fallback_steps != 0).any()
            or not np.isfinite(frame.score).all()):
        raise ValueError("Incomplete episode or failed inference")
    wide = frame.pivot(index=["building", "weather"], columns="policy", values="score")
    reference = wide.ridge_reference
    full = steps == 8640 and set(pairs) == set(HOLDOUT_PAIRS)
    candidates = {}
    for key in SETTINGS:
        if key == "ridge_reference":
            continue
        delta = wide[key] - reference
        wide[key + "_delta"] = delta
        # A zero-loss reference (common in unoccupied smoke windows) has no
        # meaningful relative improvement. Never label an equal zero as +100%.
        relative = delta / reference.where(reference > 1e-12)
        worst_relative = None if relative.isna().any() else float(relative.max())
        improvement = (1 - float(wide[key].mean() / reference.mean())
                       if reference.mean() > 1e-12 else None)
        # Require that improvement is not carried by one lucky scenario.
        loo_worst = float(max((delta.sum() - d) / (len(delta) - 1) for d in delta)) if len(delta) > 1 else None
        candidates[key] = {"mean_delta": float(delta.mean()), "relative_improvement": improvement,
                           "wins": int((delta < 0).sum()), "worst_relative_regression": worst_relative,
                           "worst_leave_one_out_mean_delta": loo_worst,
                           "passes_development_gate": bool(full and improvement is not None and improvement >= .05
                               and (delta < 0).sum() >= 7 and worst_relative is not None
                               and worst_relative <= .10 and loo_worst < 0)}
    report = {"status": "complete_holdout_10" if full else "smoke_or_subset_only",
              "mean_score": {k: float(wide[k].mean()) for k in SETTINGS},
              "scenario_count": len(pairs), "steps_per_episode": steps, "comparisons": candidates,
              "metric": "mean(abs(total_reward / actual_steps)); lower is better",
              "gate": "At least 5% mean improvement, 7/10 wins, <=10% worst relative regression, "
                      "and improvement in all leave-one-scenario-out means. Defined before results.",
              "warning": "Gate is a development heuristic, not statistical proof or a Public LB guarantee. "
                         "Validation <0.05 does not mean Public <0.05. No automatic submission or refit."}
    return frame, wide.reset_index(), report


def run(comp_dir, bundle, output, *, policy_source_sha256, steps=8640, pairs=HOLDOUT_PAIRS, reference_cls=None):
    config = load_bundle(bundle)
    return run_ablation(comp_dir, bundle / "zone_mlp_residual.npz", output,
                        build_policies(bundle, reference_cls), policy_source_sha256=policy_source_sha256,
                        steps=steps, pairs=pairs, policy_keys=tuple(SETTINGS), summarizer=summarize,
                        extra_manifest={"bundle": config, "settings": SETTINGS,
                                        "reference_parity_check": reference_cls is not None,
                                        "gate_version": "mean5-wins7-worst10-loo-v1"})
