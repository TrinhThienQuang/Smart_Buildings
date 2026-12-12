"""Bounded MLP correction to a frozen Ridge controller; NumPy-only inference."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy
from smart_buildings.learning.zone_baseline import RidgeModel, ZoneFeatureEncoder
from smart_buildings.learning.zone_mlp import MLPNumpyModel, ZoneMLPFeatureEncoder, apply_heating_only_pump_fix

RIDGE_SHA256 = "ed7584e04ac015b4e4ed8192cecd0cffa38dc1010821c51253e3ca5693b0a458"
BUNDLE_SCHEMA = "ridge-anchored-mlp-v1"


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def find_ridge(root):
    matches = [p for p in sorted(Path(root).rglob("zone_ridge.npz")) if sha256_file(p) == RIDGE_SHA256]
    if not matches:
        raise ValueError("Attach Ridge v2 - 20 scenerios output containing the pinned V5 anchor; "
                         "do not substitute the newer refit model. Expected SHA-256=" + RIDGE_SHA256)
    return matches[0]


def load_bundle(root):
    root = Path(root)
    config = json.loads((root / "anchor_config.json").read_text())
    if config.get("schema") != BUNDLE_SCHEMA or config.get("ridge_sha256") != RIDGE_SHA256:
        raise ValueError("Wrong anchor bundle schema or Ridge version")
    for key, name in (("ridge_sha256", "zone_ridge.npz"), ("mlp_sha256", "zone_mlp_residual.npz")):
        if sha256_file(root / name) != config[key]:
            raise ValueError(f"Bundle hash mismatch: {name}")
    limit = float(config["residual_limit"])
    if not np.isfinite(limit) or not 0 < limit <= 0.5:
        raise ValueError("Invalid residual limit")
    if config.get("feature_version") != "zone-v2":
        raise ValueError("Residual MLP requires causal zone-v2 features")
    if (config.get("sensor_band") is not True or config.get("worst_zone") is not True
            or config.get("pump_fix") is not False):
        raise ValueError("Bundle must describe the fixed sensor-band/worst-zone plant without pump fix")
    return config


def find_bundle(root):
    candidates = sorted(p.parent for p in Path(root).rglob("anchor_config.json"))
    if len(candidates) != 1:
        raise ValueError(f"Attach exactly one notebook09 output; found {len(candidates)} bundles")
    load_bundle(candidates[0])
    return candidates[0]


class ReferencePlant(PIDWaterResetPolicy):
    """Same sensor-band/worst-zone flags as Ridge submit V5; no pump patch."""
    USE_SENSOR_BAND = True
    USE_WORST_ZONE = True


class AnchoredZoneMLPPolicy:
    """Zone action = clip(Ridge + alpha * limit * MLP, -1, 1).

    Alpha=0 preserves Ridge exactly. The correction is limited in normalized
    action units (0.15 corresponds to 7.5 percentage points of valve opening).
    All policies use the same AHU/water controller unless pump_fix is explicit.
    """
    def __init__(self, building_meta_data, action_spec, bundle, *, alpha=0.25, pump_fix=False):
        if not np.isfinite(alpha) or not 0 <= alpha <= 1:
            raise ValueError("alpha must be in [0, 1]")
        self.config = load_bundle(bundle)
        self.alpha, self.pump_fix = float(alpha), bool(pump_fix)
        self.metadata, self.action_spec = building_meta_data, action_spec
        self.teacher = ReferencePlant(building_meta_data, action_spec)
        self.encoder = ZoneFeatureEncoder(building_meta_data)
        self.ridge = RidgeModel.load(Path(bundle) / "zone_ridge.npz")
        self.mlp_encoder = ZoneMLPFeatureEncoder(building_meta_data, "zone-v2")
        self.mlp = MLPNumpyModel.load(Path(bundle) / "zone_mlp_residual.npz") if alpha else None
        if self.mlp is not None and self.mlp.feature_version != "zone-v2":
            raise ValueError("Wrong MLP feature version")
        np.testing.assert_array_equal(self.encoder.action_indices, self.mlp_encoder.action_indices)
        self.prediction_steps = self.fallback_steps = self.action_calls = 0

    def get_action(self, obs):
        # Match StandaloneRidgePolicy V5's float32 observation boundary.
        obs = np.asarray(obs, dtype=np.float32)
        action = self.teacher.get_action(obs)
        ridge = self.ridge.predict(self.encoder.transform(obs[None, :])[0])
        if self.alpha:
            correction = self.mlp.predict(self.mlp_encoder.transform_step(obs))
            ridge = np.clip(ridge + self.alpha * self.config["residual_limit"] * correction, -1., 1.)
        continuous = np.asarray(action["continuous_action"], dtype=np.float32).copy()
        continuous[self.encoder.action_indices] = ridge.astype(np.float32)
        action = {"continuous_action": continuous,
                  "discrete_action": np.asarray(action["discrete_action"], dtype=np.int32).copy()}
        if self.pump_fix:
            action = apply_heating_only_pump_fix(self.metadata, action)
        if self.action_spec is not None:
            for key in action:
                spec = self.action_spec[key]
                action[key] = np.clip(action[key], spec.low, spec.high).astype(action[key].dtype)
        if (not np.isfinite(action["continuous_action"]).all()
                or np.any(np.abs(action["continuous_action"]) > 1)
                or not np.isin(action["discrete_action"], [0, 1]).all()):
            raise ValueError("Nonfinite/invalid action; no silent fallback during validation")
        self.action_calls += 1
        self.prediction_steps += 1
        return action
