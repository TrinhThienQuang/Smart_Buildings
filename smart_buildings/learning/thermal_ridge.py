"""Gen-3 Thermal Load teacher collector, Residual-Load Ridge (V5-B), Zone Ridge (V5-A), and 10-holdout evaluator.

Builds on the frozen Gen-3 teacher `FastThermalLoadPolicy` (`0.01269` Public LB /
`0.009628` CV10, Trinh Thien Quang) with two pure-NumPy (`Internet: Off`,
`allow_pickle=False`) Ridge architectures:

1. **V5-A (`ThermalZoneRidgePolicy`)**: Direct Zone Distillation on top of
   `FastThermalLoadPolicy`'s Plant & online RLS, replacing per-zone
   `(damper, reheat)` with a Regime-Conditioned `RidgeModel` while updating
   `self.history[-1][0]["continuous_action"]` so online RLS remains causally
   synced with the actually executed zone commands.
2. **V5-B (`ResidualThermalLoadPolicy`)**: Physics-Informed Residual-Load Ridge
   predicting the bounded free-response thermal residual `r_free` left over by
   `FastThermalLoadPolicy`'s slow 3-parameter RLS (which is blind to
   `num_occupants`, `hod_sin/cos`, `dow_sin/cos`, and ambient envelope loss):
       `r_free(t) = (1 + b * g) * (T_actual(t + 2) - pred_t2(t))`
   Adding `residual_scale * clip(r_hat, -max_delta_k, +max_delta_k)` to `free`
   before `_allocate()` preserves bit-for-bit parity with `FastThermalLoadPolicy`
   at `residual_scale == 0.0` and guarantees bounded Lipschitz OOD safety.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import gc
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import random
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

try:
    from smart_buildings.learning.rollout_dataset import (
        TRAIN_BUILDINGS,
        find_collection,
        load_collection,
        temporal_indices,
    )
    from smart_buildings.learning.thermal_teacher import (
        THERMAL_TEACHER_CONFIG,
        AdaptivePlantConfig,
        FastThermalLoadPolicy,
    )
    from smart_buildings.learning.zone_baseline import (
        FEATURE_SCHEMAS,
        FEATURE_VERSION,
        REGIME_NUM_EXPERTS,
        VALID_REGIME_MODES,
        VALID_WEIGHT_MODES,
        RidgeModel,
        ZoneFeatureEncoder,
        compute_reward_weights,
    )
except ModuleNotFoundError:  # pragma: no cover - standalone Kaggle snapshot fallback
    from rollout_dataset import (  # type: ignore[no-redef]
        TRAIN_BUILDINGS,
        find_collection,
        load_collection,
        temporal_indices,
    )
    from thermal_teacher import (  # type: ignore[no-redef]
        THERMAL_TEACHER_CONFIG,
        AdaptivePlantConfig,
        FastThermalLoadPolicy,
    )
    from zone_baseline import (  # type: ignore[no-redef]
        FEATURE_SCHEMAS,
        FEATURE_VERSION,
        REGIME_NUM_EXPERTS,
        VALID_REGIME_MODES,
        VALID_WEIGHT_MODES,
        RidgeModel,
        ZoneFeatureEncoder,
        compute_reward_weights,
    )

THERMAL_TEACHER_POLICY_KEY = "thermal_teacher"
RESIDUAL_MODEL_KIND = "thermal_residual_ridge"
ZONE_MODEL_KIND = "zone_ridge"
RESIDUAL_TARGET_FIELD = "free_temp_residual_k"
RESIDUAL_CLIP_TARGET_K = 2.0
DEFAULT_MIN_MODEL_UPDATES = 12

TRAIN_20_SCENARIOS: tuple[tuple[str, str], ...] = (
    ("building_train_1", "atlanta_2"),
    ("building_train_1", "denver_7"),
    ("building_train_1", "fairbanks_1"),
    ("building_train_1", "phoenix_5"),
    ("building_train_1", "singapore_8"),
    ("building_train_2", "atlanta_3"),
    ("building_train_2", "denver_8"),
    ("building_train_2", "fairbanks_2"),
    ("building_train_2", "phoenix_6"),
    ("building_train_2", "singapore_1"),
    ("building_train_4", "atlanta_5"),
    ("building_train_4", "denver_2"),
    ("building_train_4", "fairbanks_4"),
    ("building_train_4", "phoenix_8"),
    ("building_train_4", "singapore_3"),
    ("building_train_5", "atlanta_6"),
    ("building_train_5", "denver_3"),
    ("building_train_5", "fairbanks_5"),
    ("building_train_5", "phoenix_1"),
    ("building_train_5", "singapore_4"),
)

TRAIN_SMOKE_2_SCENARIOS: tuple[tuple[str, str], ...] = (
    ("building_train_1", "fairbanks_1"),
    ("building_train_5", "phoenix_1"),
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

HOLDOUT_SMOKE_2_SCENARIOS: tuple[tuple[str, str], ...] = (
    ("building_train_7", "fairbanks_7"),
    ("building_train_8", "phoenix_4"),
)

DEFAULT_V5_TRAIN_SPECS: tuple[dict[str, Any], ...] = (
    {
        "name": "v5a_zone_4way",
        "kind": "zone",
        "feature_version": "zone-v1",
        "regime_mode": "comfort_hc",
        "alpha": 50000.0,
        "weight_mode": "none",
    },
    {
        "name": "v5b_res_4way_s050_d050",
        "kind": "residual",
        "feature_version": "zone-v1",
        "regime_mode": "comfort_hc",
        "alpha": 100000.0,
        "max_delta_k": 0.50,
        "residual_scale": 0.50,
        "min_model_updates": DEFAULT_MIN_MODEL_UPDATES,
        "weight_mode": "none",
    },
    {
        "name": "v5b_res_4way_s075_d075",
        "kind": "residual",
        "feature_version": "zone-v1",
        "regime_mode": "comfort_hc",
        "alpha": 100000.0,
        "max_delta_k": 0.75,
        "residual_scale": 0.75,
        "min_model_updates": DEFAULT_MIN_MODEL_UPDATES,
        "weight_mode": "none",
    },
    {
        "name": "v5b_res_4way_s100_d075",
        "kind": "residual",
        "feature_version": "zone-v1",
        "regime_mode": "comfort_hc",
        "alpha": 50000.0,
        "max_delta_k": 0.75,
        "residual_scale": 1.00,
        "min_model_updates": DEFAULT_MIN_MODEL_UPDATES,
        "weight_mode": "none",
    },
    {
        "name": "v5b_res_4way_v2lin_s050",
        "kind": "residual",
        "feature_version": "zone-v2-linear",
        "regime_mode": "comfort_hc",
        "alpha": 100000.0,
        "max_delta_k": 0.50,
        "residual_scale": 0.50,
        "min_model_updates": DEFAULT_MIN_MODEL_UPDATES,
        "weight_mode": "none",
    },
    {
        "name": "v5b_res_global_s075",
        "kind": "residual",
        "feature_version": "zone-v1",
        "regime_mode": "none",
        "alpha": 100000.0,
        "max_delta_k": 0.75,
        "residual_scale": 0.75,
        "min_model_updates": DEFAULT_MIN_MODEL_UPDATES,
        "weight_mode": "none",
    },
)


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_config_json(config: AdaptivePlantConfig | Mapping[str, Any] | None = None) -> str:
    cfg = resolve_thermal_teacher_config(config)
    return json.dumps(cfg.to_dict(), sort_keys=True, indent=2) + "\n"


def canonical_config_sha256(config: AdaptivePlantConfig | Mapping[str, Any] | None = None) -> str:
    return hashlib.sha256(canonical_config_json(config).encode("utf-8")).hexdigest()


def resolve_thermal_teacher_config(
    config: AdaptivePlantConfig | Mapping[str, Any] | str | Path | None = None,
) -> AdaptivePlantConfig:
    if config is None:
        return AdaptivePlantConfig(**THERMAL_TEACHER_CONFIG)
    if isinstance(config, AdaptivePlantConfig):
        return config
    if isinstance(config, (str, Path)):
        return AdaptivePlantConfig.from_json(config)
    return AdaptivePlantConfig(**dict(config))


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Unsupported JSON type: {type(value).__name__}")


def detect_model_kind(path: str | Path) -> str:
    """Inspect a saved NPZ artifact (`allow_pickle=False`) and return its model kind."""
    with np.load(path, allow_pickle=False) as data:
        if "model_kind" in data.files:
            kind = str(data["model_kind"])
            if kind in {RESIDUAL_MODEL_KIND, ZONE_MODEL_KIND}:
                return kind
            raise ValueError(f"Unknown model_kind in {path}: {kind!r}")
        if "target_fields" in data.files:
            return ZONE_MODEL_KIND
    raise ValueError(f"Could not determine Ridge model kind from {path}")


class InstrumentedThermalTeacher(FastThermalLoadPolicy):
    """Bit-for-bit identical wrapper around `FastThermalLoadPolicy` recording 2-step residuals."""

    name = THERMAL_TEACHER_POLICY_KEY

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any,
        config: AdaptivePlantConfig | Mapping[str, Any] | str | Path | None = None,
        variant: str = "load_v2",
    ) -> None:
        cfg = resolve_thermal_teacher_config(config)
        super().__init__(dict(building_meta_data), action_spec, config=cfg, variant=variant)
        self.policy_zone_ids = tuple(z["vav_id"] for z in self.zones)
        self.encoder_zone_ids = tuple(sorted(building_meta_data["zone_action_indices"]))
        policy_pos = {vav_id: idx for idx, vav_id in enumerate(self.policy_zone_ids)}
        missing = [v for v in self.encoder_zone_ids if v not in policy_pos]
        if missing:
            raise ValueError(f"Thermal teacher missing zone mappings for {missing}")
        self._encoder_to_policy = np.array(
            [policy_pos[vav_id] for vav_id in self.encoder_zone_ids], dtype=int
        )
        self._init_trace_buffers()

    def _init_trace_buffers(self) -> None:
        self._trace_temp_k: list[np.ndarray] = []
        self._trace_pred_t2_k: list[np.ndarray] = []
        self._trace_one_plus_bg: list[np.ndarray] = []
        self._trace_model_updates: list[int] = []
        self._step_pred: np.ndarray | None = None
        self._step_one_plus_bg: np.ndarray | None = None

    def reset(self) -> None:
        super().reset()
        self._init_trace_buffers()

    def _allocate(self, ctrl, inds, now, free, lower, upper, tw, oat):
        result = super()._allocate(ctrl, inds, now, free, lower, upper, tw, oat)
        if self._step_pred is not None and self._step_one_plus_bg is not None:
            if result is None:
                self._step_pred[inds] = free
                self._step_one_plus_bg[inds] = 1.0
            else:
                _setpoint, pressure, _recirc, damper, _valve, pred = result
                b = self.theta[inds, 1] / 1000.0
                maximum = 2.0 * np.sqrt(pressure / 2000.0)
                flow = damper * maximum
                g = 1206.0 * flow
                self._step_pred[inds] = pred
                self._step_one_plus_bg[inds] = 1.0 + b * g
        return result

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        n = len(self.zones)
        self._step_pred = np.full(n, np.nan, dtype=np.float64)
        self._step_one_plus_bg = np.ones(n, dtype=np.float64)
        action = super().get_action(obs)
        obs_arr = np.asarray(obs, dtype=np.float64)
        temp_k = obs_arr[self.t_indices] * self._zone_std + self._zone_mean
        if np.isnan(self._step_pred).any():
            nan_mask = np.isnan(self._step_pred)
            self._step_pred[nan_mask] = self.diagnostic["free"][nan_mask]
        self._trace_temp_k.append(temp_k.copy())
        self._trace_pred_t2_k.append(self._step_pred.copy())
        self._trace_one_plus_bg.append(self._step_one_plus_bg.copy())
        self._trace_model_updates.append(int(self.model_updates))
        self._step_pred = None
        self._step_one_plus_bg = None
        return action

    def compute_thermal_residuals(
        self,
        *,
        min_model_updates: int = DEFAULT_MIN_MODEL_UPDATES,
        clip_target_k: float = RESIDUAL_CLIP_TARGET_K,
    ) -> dict[str, np.ndarray]:
        """Compute 2-step free-space residuals aligned to `ZoneFeatureEncoder.zones`."""
        n_enc = len(self.encoder_zone_ids)
        steps = len(self._trace_temp_k)
        if steps == 0:
            empty_f = np.empty((0, n_enc), dtype=np.float32)
            return {
                "zone_ids": np.array(self.encoder_zone_ids),
                "r_free_target": empty_f,
                "valid_mask": np.empty((0,), dtype=bool),
                "temp_k": empty_f.copy(),
                "pred_t2_k": empty_f.copy(),
                "one_plus_bg": empty_f.copy(),
                "model_updates": np.empty((0,), dtype=np.int32),
                "min_model_updates": np.array(int(min_model_updates), dtype=np.int32),
                "clip_target_k": np.array(float(clip_target_k), dtype=np.float32),
            }

        perm = self._encoder_to_policy
        temp_k = np.asarray(self._trace_temp_k, dtype=np.float64)[:, perm]
        pred_t2_k = np.asarray(self._trace_pred_t2_k, dtype=np.float64)[:, perm]
        one_plus_bg = np.asarray(self._trace_one_plus_bg, dtype=np.float64)[:, perm]
        model_updates = np.asarray(self._trace_model_updates, dtype=np.int32)

        r_free_target = np.zeros((steps, n_enc), dtype=np.float32)
        valid_mask = np.zeros(steps, dtype=bool)
        if steps > 2:
            raw_r = one_plus_bg[:-2] * (temp_k[2:] - pred_t2_k[:-2])
            finite_rows = np.isfinite(raw_r).all(axis=1)
            safe_raw = np.where(np.isfinite(raw_r), raw_r, 0.0)
            r_free_target[:-2] = np.clip(safe_raw, -clip_target_k, clip_target_k).astype(
                np.float32
            )
            valid_mask[:-2] = (model_updates[:-2] >= int(min_model_updates)) & finite_rows

        return {
            "zone_ids": np.array(self.encoder_zone_ids),
            "r_free_target": r_free_target,
            "valid_mask": valid_mask,
            "temp_k": temp_k.astype(np.float32),
            "pred_t2_k": pred_t2_k.astype(np.float32),
            "one_plus_bg": one_plus_bg.astype(np.float32),
            "model_updates": model_updates,
            "min_model_updates": np.array(int(min_model_updates), dtype=np.int32),
            "clip_target_k": np.array(float(clip_target_k), dtype=np.float32),
        }


class ResidualLoadRidgeModel:
    """1-output Regime-Conditioned Ridge predicting bounded free-response thermal residual `r_free`."""

    model_kind = RESIDUAL_MODEL_KIND

    @classmethod
    def fit(
        cls,
        x: np.ndarray,
        y: np.ndarray,
        *,
        alpha: float = 100000.0,
        feature_version: str | None = None,
        sample_weight: np.ndarray | None = None,
        regime_mode: str = "comfort_hc",
        regime_threshold: float | None = None,
        max_delta_k: float = 0.75,
        residual_scale: float = 1.0,
        min_model_updates: int = DEFAULT_MIN_MODEL_UPDATES,
    ) -> "ResidualLoadRidgeModel":
        x_arr = np.asarray(x, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        if y_arr.ndim == 1:
            y_arr = y_arr[:, None]
        if x_arr.ndim != 2 or len(x_arr) == 0 or y_arr.shape != (len(x_arr), 1):
            raise ValueError("Invalid residual Ridge fit array shapes")
        resolved_version, feature_names = RidgeModel._resolve_schema(
            x_arr.shape[1], feature_version
        )
        if not np.isfinite(x_arr).all() or not np.isfinite(y_arr).all():
            raise ValueError("Nonfinite values in residual Ridge fit arrays")
        alpha_f = float(alpha)
        max_delta_f = float(max_delta_k)
        scale_f = float(residual_scale)
        min_upd = int(min_model_updates)
        if not np.isfinite(alpha_f) or alpha_f <= 0:
            raise ValueError(f"Invalid alpha: {alpha!r}")
        if not np.isfinite(max_delta_f) or max_delta_f <= 0:
            raise ValueError(f"Invalid max_delta_k: {max_delta_k!r}")
        if not np.isfinite(scale_f) or scale_f < 0:
            raise ValueError(f"Invalid residual_scale: {residual_scale!r}")
        if min_upd < 0:
            raise ValueError(f"Invalid min_model_updates: {min_model_updates!r}")
        if regime_mode not in VALID_REGIME_MODES:
            raise ValueError(f"Unsupported regime_mode: {regime_mode!r}")

        w = None
        if sample_weight is not None:
            w = np.asarray(sample_weight, dtype=np.float64)
            if w.shape != (len(x_arr),) or not np.isfinite(w).all() or np.any(w <= 0):
                raise ValueError("Invalid sample_weight array")

        model = cls()
        model.feature_version = resolved_version
        model.feature_names = feature_names
        model.alpha = alpha_f
        model.regime_mode = regime_mode
        model.max_delta_k = max_delta_f
        model.residual_scale = scale_f
        model.min_model_updates = min_upd
        model.x_mean, model.x_scale, model.y_mean, model.coef = RidgeModel._fit_single(
            x_arr, y_arr, alpha_f, w
        )

        if regime_mode == "none":
            model.regime_threshold = None
            model.regime_x_mean = None
            model.regime_x_scale = None
            model.regime_y_mean = None
            model.regime_coef = None
            model.regime_counts = (len(x_arr),)
        else:
            thr = (
                RidgeModel._default_regime_threshold(x_arr, feature_names, regime_mode)
                if regime_threshold is None
                else float(regime_threshold)
            )
            if not np.isfinite(thr):
                raise ValueError("Invalid regime_threshold")
            model.regime_threshold = thr
            n_experts = REGIME_NUM_EXPERTS[regime_mode]
            regime_ids = RidgeModel._regime_ids(x_arr, feature_names, regime_mode, thr)
            r_xm, r_xs, r_ym, r_c, counts = [], [], [], [], []
            min_rows = max(x_arr.shape[1], 2)
            for r_id in range(n_experts):
                m = regime_ids == r_id
                cnt = int(m.sum())
                counts.append(cnt)
                if cnt < min_rows:
                    r_xm.append(model.x_mean.copy())
                    r_xs.append(model.x_scale.copy())
                    r_ym.append(model.y_mean.copy())
                    r_c.append(model.coef.copy())
                else:
                    sub_w = None if w is None else w[m]
                    xm, xs, ym, c = RidgeModel._fit_single(x_arr[m], y_arr[m], alpha_f, sub_w)
                    r_xm.append(xm)
                    r_xs.append(xs)
                    r_ym.append(ym)
                    r_c.append(c)
            model.regime_x_mean = np.stack(r_xm, axis=0)
            model.regime_x_scale = np.stack(r_xs, axis=0)
            model.regime_y_mean = np.stack(r_ym, axis=0)
            model.regime_coef = np.stack(r_c, axis=0)
            model.regime_counts = tuple(counts)
        return model

    def clone_with_inference_params(
        self,
        *,
        max_delta_k: float | None = None,
        residual_scale: float | None = None,
        min_model_updates: int | None = None,
    ) -> "ResidualLoadRidgeModel":
        clone = ResidualLoadRidgeModel()
        clone.feature_version = self.feature_version
        clone.feature_names = self.feature_names
        clone.alpha = float(self.alpha)
        clone.regime_mode = self.regime_mode
        clone.max_delta_k = float(self.max_delta_k if max_delta_k is None else max_delta_k)
        clone.residual_scale = float(
            self.residual_scale if residual_scale is None else residual_scale
        )
        clone.min_model_updates = int(
            self.min_model_updates if min_model_updates is None else min_model_updates
        )
        if not np.isfinite(clone.max_delta_k) or clone.max_delta_k <= 0:
            raise ValueError(f"Invalid max_delta_k: {clone.max_delta_k!r}")
        if not np.isfinite(clone.residual_scale) or clone.residual_scale < 0:
            raise ValueError(f"Invalid residual_scale: {clone.residual_scale!r}")
        if clone.min_model_updates < 0:
            raise ValueError(f"Invalid min_model_updates: {clone.min_model_updates!r}")
        clone.x_mean = self.x_mean.copy()
        clone.x_scale = self.x_scale.copy()
        clone.y_mean = self.y_mean.copy()
        clone.coef = self.coef.copy()
        clone.regime_threshold = self.regime_threshold
        clone.regime_x_mean = None if self.regime_x_mean is None else self.regime_x_mean.copy()
        clone.regime_x_scale = None if self.regime_x_scale is None else self.regime_x_scale.copy()
        clone.regime_y_mean = None if self.regime_y_mean is None else self.regime_y_mean.copy()
        clone.regime_coef = None if self.regime_coef is None else self.regime_coef.copy()
        clone.regime_counts = tuple(self.regime_counts)
        return clone

    def predict_raw(self, x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64)
        if x_arr.ndim != 2 or x_arr.shape[1] != len(self.feature_names) or not np.isfinite(x_arr).all():
            raise ValueError("Invalid residual prediction features")
        if self.regime_mode == "none":
            pred = (x_arr - self.x_mean) / self.x_scale @ self.coef + self.y_mean
        else:
            regime_ids = RidgeModel._regime_ids(
                x_arr, self.feature_names, self.regime_mode, self.regime_threshold
            )
            pred = np.empty((len(x_arr), 1), dtype=np.float64)
            for r_id in range(len(self.regime_coef)):
                mask = regime_ids == r_id
                if np.any(mask):
                    pred[mask] = (
                        (x_arr[mask] - self.regime_x_mean[r_id]) / self.regime_x_scale[r_id]
                        @ self.regime_coef[r_id]
                        + self.regime_y_mean[r_id]
                    )
        if not np.isfinite(pred).all():
            raise ValueError("Nonfinite residual model prediction")
        return pred[:, 0]

    def predict(self, x: np.ndarray) -> np.ndarray:
        raw = self.predict_raw(x)
        return np.clip(raw, -self.max_delta_k, self.max_delta_k)

    def save(self, path: str | Path) -> None:
        payload: dict[str, Any] = {
            "model_kind": np.array(RESIDUAL_MODEL_KIND),
            "feature_version": np.array(self.feature_version),
            "feature_names": np.array(self.feature_names),
            "target_field": np.array(RESIDUAL_TARGET_FIELD),
            "x_mean": self.x_mean,
            "x_scale": self.x_scale,
            "y_mean": self.y_mean,
            "coef": self.coef,
            "alpha": np.array(self.alpha, dtype=np.float64),
            "max_delta_k": np.array(self.max_delta_k, dtype=np.float64),
            "residual_scale": np.array(self.residual_scale, dtype=np.float64),
            "min_model_updates": np.array(self.min_model_updates, dtype=np.int32),
            "regime_mode": np.array(self.regime_mode),
        }
        if self.regime_mode != "none":
            payload.update(
                {
                    "regime_threshold": np.array(float(self.regime_threshold), dtype=np.float64),
                    "regime_x_mean": self.regime_x_mean,
                    "regime_x_scale": self.regime_x_scale,
                    "regime_y_mean": self.regime_y_mean,
                    "regime_coef": self.regime_coef,
                }
            )
        np.savez_compressed(path, **payload)

    @classmethod
    def load(cls, path: str | Path) -> "ResidualLoadRidgeModel":
        with np.load(path, allow_pickle=False) as data:
            if "model_kind" not in data.files or str(data["model_kind"]) != RESIDUAL_MODEL_KIND:
                raise ValueError(f"Not a {RESIDUAL_MODEL_KIND} artifact: {path}")
            ver = str(data["feature_version"])
            if ver not in FEATURE_SCHEMAS:
                raise ValueError(f"Unknown residual model feature_version: {ver!r}")
            expected_names = FEATURE_SCHEMAS[ver]
            if (
                data["feature_names"].tolist() != list(expected_names)
                or str(data["target_field"]) != RESIDUAL_TARGET_FIELD
            ):
                raise ValueError("Residual model feature/target schema mismatch")
            n_feat = len(expected_names)
            model = cls()
            model.feature_version = ver
            model.feature_names = expected_names
            shapes = {
                "x_mean": (n_feat,),
                "x_scale": (n_feat,),
                "y_mean": (1,),
                "coef": (n_feat, 1),
                "alpha": (),
                "max_delta_k": (),
                "residual_scale": (),
                "min_model_updates": (),
            }
            for key, shape in shapes.items():
                value = data[key]
                if value.shape != shape or value.dtype.kind not in "fiu" or not np.isfinite(value).all():
                    raise ValueError(f"Invalid residual model parameter: {key}")
                if key == "min_model_updates":
                    setattr(model, key, int(value))
                elif shape == ():
                    setattr(model, key, float(value))
                else:
                    setattr(model, key, value.astype(np.float64).copy())
            mode = str(data["regime_mode"]) if "regime_mode" in data.files else "none"
            if mode not in VALID_REGIME_MODES:
                raise ValueError(f"Invalid regime_mode in residual model: {mode!r}")
            model.regime_mode = mode
            if mode == "none":
                model.regime_threshold = None
                model.regime_x_mean = None
                model.regime_x_scale = None
                model.regime_y_mean = None
                model.regime_coef = None
            else:
                n_experts = REGIME_NUM_EXPERTS[mode]
                r_shapes = {
                    "regime_threshold": (),
                    "regime_x_mean": (n_experts, n_feat),
                    "regime_x_scale": (n_experts, n_feat),
                    "regime_y_mean": (n_experts, 1),
                    "regime_coef": (n_experts, n_feat, 1),
                }
                for key, shape in r_shapes.items():
                    if key not in data.files:
                        raise ValueError(f"Missing residual regime parameter: {key}")
                    value = data[key]
                    if value.shape != shape or value.dtype.kind not in "fiu" or not np.isfinite(value).all():
                        raise ValueError(f"Invalid residual regime parameter: {key}")
                    setattr(model, key, float(value) if shape == () else value.astype(np.float64).copy())
                if np.any(model.regime_x_scale <= 0):
                    raise ValueError("Invalid residual regime scale")
            model.regime_counts = ()
        if (
            np.any(model.x_scale <= 0)
            or model.alpha <= 0
            or model.max_delta_k <= 0
            or model.residual_scale < 0
            or model.min_model_updates < 0
        ):
            raise ValueError("Invalid residual model bounds/scale/alpha")
        return model


def build_thermal_teacher_policy_class(
    *,
    teacher_config: AdaptivePlantConfig | Mapping[str, Any] | str | Path | None = None,
    policy_name: str = THERMAL_TEACHER_POLICY_KEY,
) -> type:
    """Build a pure `FastThermalLoadPolicy` class using the frozen Gen-3 config."""
    cfg = resolve_thermal_teacher_config(teacher_config)

    class FrozenThermalTeacherPolicy(FastThermalLoadPolicy):
        name = policy_name
        last_instance = None

        def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any = None) -> None:
            super().__init__(dict(building_meta_data), action_spec, config=cfg)
            self.prediction_steps = 0
            self.fallback_steps = 0
            self.action_calls = 0
            type(self).last_instance = self

        def reset(self) -> None:
            super().reset()
            self.prediction_steps = 0
            self.fallback_steps = 0
            self.action_calls = 0

        def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
            self.action_calls += 1
            return super().get_action(obs)

    return FrozenThermalTeacherPolicy


def build_thermal_zone_ridge_policy_class(
    *,
    model_path: str | Path,
    expected_model_sha256: str | None = None,
    teacher_config: AdaptivePlantConfig | Mapping[str, Any] | str | Path | None = None,
    policy_name: str = "thermal_zone_ridge",
) -> type:
    """V5-A: `FastThermalLoadPolicy` Plant + Regime `RidgeModel` Zone with causal history sync."""
    cfg = resolve_thermal_teacher_config(teacher_config)
    resolved_model_path = Path(model_path).resolve()
    model_sha = sha256_file(resolved_model_path)
    if expected_model_sha256 and model_sha != expected_model_sha256:
        raise ValueError(
            f"Model SHA-256 mismatch for {resolved_model_path}: "
            f"expected {expected_model_sha256}, got {model_sha}"
        )
    loaded_model = RidgeModel.load(resolved_model_path)

    class ThermalZoneRidgePolicy(FastThermalLoadPolicy):
        name = policy_name
        last_instance = None

        def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any = None) -> None:
            super().__init__(dict(building_meta_data), action_spec, config=cfg)
            self._action_spec = action_spec
            self.model = loaded_model
            self.model_path = resolved_model_path
            self.model_sha256 = model_sha
            self.encoder = ZoneFeatureEncoder(
                building_meta_data, feature_version=loaded_model.feature_version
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
                    continuous = np.clip(continuous, cont_spec.low, cont_spec.high).astype(
                        np.float32
                    )
                    discrete = np.clip(discrete, disc_spec.low, disc_spec.high).astype(np.int32)
                except (KeyError, TypeError, AttributeError):
                    pass

            # Critical causal sync: RLS must observe the actually executed zone commands.
            if self.history:
                self.history[-1][0]["continuous_action"] = continuous.copy()
                self.history[-1][0]["discrete_action"] = discrete.copy()

            return {"continuous_action": continuous, "discrete_action": discrete}

    return ThermalZoneRidgePolicy


def build_residual_thermal_load_policy_class(
    *,
    model_path: str | Path,
    expected_model_sha256: str | None = None,
    teacher_config: AdaptivePlantConfig | Mapping[str, Any] | str | Path | None = None,
    residual_scale_override: float | None = None,
    max_delta_k_override: float | None = None,
    policy_name: str = "thermal_residual_ridge",
) -> type:
    """V5-B: Physics-Informed Residual-Load Ridge injecting bounded `r_hat` into `free` before `_allocate`."""
    cfg = resolve_thermal_teacher_config(teacher_config)
    resolved_model_path = Path(model_path).resolve()
    model_sha = sha256_file(resolved_model_path)
    if expected_model_sha256 and model_sha != expected_model_sha256:
        raise ValueError(
            f"Model SHA-256 mismatch for {resolved_model_path}: "
            f"expected {expected_model_sha256}, got {model_sha}"
        )
    loaded_model = ResidualLoadRidgeModel.load(resolved_model_path)
    eff_scale = (
        float(loaded_model.residual_scale)
        if residual_scale_override is None
        else float(residual_scale_override)
    )
    eff_max_delta = (
        float(loaded_model.max_delta_k)
        if max_delta_k_override is None
        else float(max_delta_k_override)
    )
    if not np.isfinite(eff_scale) or eff_scale < 0:
        raise ValueError(f"Invalid residual_scale: {eff_scale!r}")
    if not np.isfinite(eff_max_delta) or eff_max_delta <= 0:
        raise ValueError(f"Invalid max_delta_k: {eff_max_delta!r}")

    class ResidualThermalLoadPolicy(FastThermalLoadPolicy):
        name = policy_name
        last_instance = None

        def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any = None) -> None:
            super().__init__(dict(building_meta_data), action_spec, config=cfg)
            self._action_spec = action_spec
            self.model = loaded_model
            self.model_path = resolved_model_path
            self.model_sha256 = model_sha
            self.residual_scale = eff_scale
            self.max_delta_k = eff_max_delta
            self.min_model_updates = int(loaded_model.min_model_updates)
            self.encoder = ZoneFeatureEncoder(
                building_meta_data, feature_version=loaded_model.feature_version
            )
            enc_pos = {vav_id: idx for idx, vav_id in enumerate(self.encoder.zones)}
            self._policy_to_encoder = np.array(
                [enc_pos.get(z["vav_id"], -1) for z in self.zones], dtype=int
            )
            self._mapped_mask = self._policy_to_encoder >= 0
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
            obs_f64 = np.asarray(obs, dtype=float)
            if not np.isfinite(obs_f64).all():
                raise ValueError("Nonfinite observation")
            self.action_calls += 1
            temperature = obs_f64[self.t_indices] * self._zone_std + self._zone_mean
            now, free = self._update(temperature)

            free_for_alloc = free
            try:
                features = self.encoder.transform_step(obs_f64)
                if self.residual_scale != 0.0 and self.model_updates >= self.min_model_updates:
                    r_hat_enc = self.model.predict(features)
                    if self.max_delta_k < self.model.max_delta_k:
                        r_hat_enc = np.clip(r_hat_enc, -self.max_delta_k, self.max_delta_k)
                    r_hat = np.zeros(len(self.zones), dtype=np.float64)
                    if np.any(self._mapped_mask):
                        r_hat[self._mapped_mask] = r_hat_enc[
                            self._policy_to_encoder[self._mapped_mask]
                        ]
                    free_for_alloc = np.clip(
                        free + self.residual_scale * r_hat,
                        temperature - 10.0,
                        temperature + 10.0,
                    )
                    self.prediction_steps += 1
            except (ValueError, FloatingPointError):
                self.fallback_steps += 1
                free_for_alloc = free

            sl, sh, comfort, soon = self._effective_schedule_band(obs_f64)
            bands = []
            for zone in self.zones:
                lo, hi = self._zone_sensor_band(obs_f64, zone, sl, sh)
                if not comfort and soon:
                    lo, hi = max(lo, sl), min(hi, sh)
                margin = 0.25 if comfort or soon else 0.1
                bands.append((lo + margin, hi - margin))
            bands_arr = np.asarray(bands)

            a = np.full(self.n_continuous, -1.0, np.float32)
            d = np.zeros(self.n_discrete, np.int32)
            for j in self.recirculation_indices:
                a[j] = 1.0
            tw = float(obs_f64[self.tw_idx]) if self.tw_idx is not None else 310.0
            need_water = False
            for ctrl, inds in zip(self.ahu_controllers, self.groups):
                if not len(inds):
                    continue
                result = self._allocate(
                    ctrl,
                    inds,
                    now[inds],
                    free_for_alloc[inds],
                    bands_arr[inds, 0],
                    bands_arr[inds, 1],
                    tw,
                    float(obs_f64[ctrl["oat_idx"]]),
                )
                if result is None:
                    continue
                setpoint, pressure, recirc, damper, valve, _pred = result
                d[ctrl["run_discrete_idx"]] = 1
                a[ctrl["temp_idx"]] = (setpoint - 295.0) / 10.0
                a[ctrl["pressure_idx"]] = pressure / 1000.0 - 1.0
                a[ctrl["recirc_idx"]] = 2.0 * recirc - 1.0
                a[[z["damper_idx"] for z in ctrl["zones"]]] = 2.0 * damper - 1.0
                a[[z["reheat_idx"] for z in ctrl["zones"]]] = 2.0 * valve - 1.0
                need_water |= bool(np.max(valve, initial=0) > 1e-6)
            if self.water_temp_idx is not None:
                a[self.water_temp_idx] = -1.0
            if self.water_pressure_idx is not None:
                a[self.water_pressure_idx] = 1.0 if need_water else -1.0
            d[self.water_discrete_idx] = int(need_water)
            action = {"continuous_action": np.clip(a, -1.0, 1.0), "discrete_action": d}
            self.history.append(({k: v.copy() for k, v in action.items()}, obs_f64.copy()))
            self.diagnostic = {
                "now": now,
                "free": free,
                "free_corrected": free_for_alloc,
                "theta": self.theta.copy(),
            }
            return action

    return ResidualThermalLoadPolicy


def build_thermal_submission_policy_class(
    *,
    model_path: str | Path | None = None,
    expected_model_sha256: str | None = None,
    teacher_config: AdaptivePlantConfig | Mapping[str, Any] | str | Path | None = None,
    policy_name: str = "thermal_ridge_submission",
) -> type:
    """Auto-dispatch pure teacher, V5-A (`zone_ridge`), or V5-B (`thermal_residual_ridge`)."""
    if model_path is None:
        return build_thermal_teacher_policy_class(
            teacher_config=teacher_config, policy_name=policy_name
        )
    kind = detect_model_kind(model_path)
    if kind == RESIDUAL_MODEL_KIND:
        return build_residual_thermal_load_policy_class(
            model_path=model_path,
            expected_model_sha256=expected_model_sha256,
            teacher_config=teacher_config,
            policy_name=policy_name,
        )
    return build_thermal_zone_ridge_policy_class(
        model_path=model_path,
        expected_model_sha256=expected_model_sha256,
        teacher_config=teacher_config,
        policy_name=policy_name,
    )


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


def _save_rollout_files(
    records: Sequence[Mapping[str, Any]],
    policy_dir: Path,
    metadata: Mapping[str, Any],
) -> None:
    """Save rollout.npz + rollout_metadata.json matching `rollout_dataset.py` schema."""
    building = metadata["building_metadata"]
    count = len(records)
    arrays: dict[str, np.ndarray] = {}
    columns = (
        ("observations", "observation", len(building["observation_field_names"]), None),
        ("continuous_actions", "continuous_action", building["n_continuous_action"], np.float32),
        ("discrete_actions", "discrete_action", building["n_discrete_action"], np.int32),
    )
    for name, field, width, dtype in columns:
        values = (
            np.asarray([record[field] for record in records])
            if count
            else np.empty((0, width), dtype=dtype or np.float32)
        )
        if values.shape != (count, width) or not np.isfinite(values).all():
            raise ValueError(f"Invalid {name}: expected finite shape {(count, width)}")
        if name == "continuous_actions" and ((values < -1.0) | (values > 1.0)).any():
            raise ValueError("Continuous rollout commands must be in [-1, 1]")
        if name == "discrete_actions" and not np.isin(values, [0, 1]).all():
            raise ValueError("Discrete rollout commands must be 0 or 1")
        arrays[name] = values.astype(dtype) if dtype is not None else values

    arrays["rewards"] = np.asarray([r["reward"] for r in records], dtype=np.float64)
    if arrays["rewards"].shape != (count,) or not np.isfinite(arrays["rewards"]).all():
        raise ValueError("Rollout rewards must be finite scalars")
    arrays["step"] = np.arange(count, dtype=np.int64)
    arrays["terminated"] = np.asarray([r["terminated"] for r in records], dtype=bool)
    arrays["truncated"] = np.asarray([r["truncated"] for r in records], dtype=bool)

    manifest = dict(metadata)
    manifest.update(
        {
            "num_steps": count,
            "arrays": {
                name: {"shape": list(arr.shape), "dtype": str(arr.dtype)}
                for name, arr in arrays.items()
            },
        }
    )
    manifest_json = json.dumps(manifest, indent=2, default=_json_default, allow_nan=False)
    policy_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(policy_dir / "rollout.npz", **arrays)
    (policy_dir / "rollout_metadata.json").write_text(manifest_json + "\n", encoding="utf-8")


def _is_valid_collected_episode(
    policy_dir: Path,
    *,
    expected_steps: int,
    expected_config_sha256: str,
) -> dict[str, Any] | None:
    required = (
        "rollout.npz",
        "rollout_metadata.json",
        "summary.json",
        "timeseries.csv",
        "thermal_residuals.npz",
    )
    if not all((policy_dir / name).is_file() for name in required):
        return None
    try:
        meta = json.loads((policy_dir / "rollout_metadata.json").read_text(encoding="utf-8"))
        summary = json.loads((policy_dir / "summary.json").read_text(encoding="utf-8"))
        if (
            meta.get("num_steps") != expected_steps
            or summary.get("total_steps") != expected_steps
            or meta.get("policy_key") != THERMAL_TEACHER_POLICY_KEY
        ):
            return None
        if meta.get("teacher_config_sha256") != expected_config_sha256:
            return None
        with np.load(policy_dir / "thermal_residuals.npz", allow_pickle=False) as res:
            valid_mask = res["valid_mask"]
            r_free = res["r_free_target"]
            if len(valid_mask) != expected_steps or r_free.shape[0] != expected_steps:
                return None
            valid_steps = int(valid_mask.sum())
            res_mae = float(np.mean(np.abs(r_free[valid_mask]))) if valid_steps else 0.0
            res_rmse = float(np.sqrt(np.mean(np.square(r_free[valid_mask])))) if valid_steps else 0.0
        metrics = _extract_metrics(summary, expected_steps)
        return {
            **metrics,
            "valid_residual_steps": valid_steps,
            "residual_mae_k": res_mae,
            "residual_rmse_k": res_rmse,
            "from_cache": True,
        }
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return None


def _default_collect_episode(
    *,
    comp_path: Path,
    out_path: Path,
    building: str,
    weather: str,
    steps: int,
    seed: int,
    teacher_config: AdaptivePlantConfig,
    teacher_config_sha: str,
    min_model_updates: int,
    clip_target_k: float,
) -> dict[str, Any]:
    """Run one training episode using ONLY official competition `smart_buildings.evaluate` APIs."""
    from smart_buildings import evaluate as eval_mod

    scenario_dir = comp_path / "smart_buildings/training_scenarios" / building / weather
    gin_config_path = scenario_dir / "config.gin"
    if not gin_config_path.is_file():
        raise FileNotFoundError(f"Missing scenario config.gin at {scenario_dir}")

    random.seed(seed)
    np.random.seed(seed)

    env = eval_mod.load_hybrid_environment(gin_config_path)
    tracker = eval_mod.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0

    building_meta_data = eval_mod.create_building_meta_data(env, scenario_dir)
    action_spec = env.action_spec()
    policy = InstrumentedThermalTeacher(
        building_meta_data, action_spec, config=teacher_config
    )

    tracker.reset()
    obs = tracker.last_obs
    rollout_records: list[dict[str, Any]] = []
    step_times: list[float] = []

    for _ in range(steps):
        observation = np.asarray(obs).copy()
        raw_action = policy.get_action(obs)
        action = eval_mod.validate_action(raw_action, action_spec)
        continuous_action = action["continuous_action"].copy()
        discrete_action = action["discrete_action"].copy()

        t0 = time.time()
        obs, reward, terminated, truncated, _ = tracker.step(action)
        step_times.append(time.time() - t0)
        rollout_records.append(
            {
                "observation": observation,
                "continuous_action": continuous_action,
                "discrete_action": discrete_action,
                "reward": float(reward),
                "terminated": bool(terminated),
                "truncated": bool(truncated),
            }
        )
        if terminated or truncated:
            break

    if len(rollout_records) != steps:
        raise ValueError(
            f"Incomplete collected episode {building}/{weather}: {len(rollout_records)} != {steps}"
        )

    scenario_results_dir = out_path / building / weather
    policy_dir = scenario_results_dir / THERMAL_TEACHER_POLICY_KEY
    policy_dir.mkdir(parents=True, exist_ok=True)

    metadata_keys = (
        "observation_field_names",
        "n_discrete_action",
        "n_continuous_action",
        "temp_indices",
        "pressure_indices",
        "water_indices",
        "recirculation_indices",
        "zone_action_indices",
        "zone_temp_indices",
        "ahu_zone_assignments",
        "observation_normalization_metadata",
        "action_normalization_metadata",
    )
    action_fields: dict[str, list[dict[str, str]]] = {
        "continuous_actions": [],
        "discrete_actions": [],
    }
    for device, field in env._device_action_tuples:
        key = "discrete_actions" if "run_command" in field else "continuous_actions"
        action_fields[key].append({"device": str(device), "setpoint": str(field)})

    eval_sha = sha256_file(eval_mod.__file__)
    gin_sha = sha256_file(gin_config_path)
    metadata = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "building": building,
        "weather": weather,
        "episode_id": f"{building}/{weather}/{THERMAL_TEACHER_POLICY_KEY}",
        "policy_key": THERMAL_TEACHER_POLICY_KEY,
        "policy_name": THERMAL_TEACHER_POLICY_KEY,
        "requested_steps": steps,
        "stopped_by_step_limit": not (
            rollout_records[-1]["terminated"] or rollout_records[-1]["truncated"]
        ),
        "alignment": "observations[t] -> sent actions[t] -> rewards[t]",
        "action_semantics": "Validated normalized commands, before simulator actuator floors",
        "teacher_config_sha256": teacher_config_sha,
        "building_metadata": {key: building_meta_data[key] for key in metadata_keys},
        "action_fields": action_fields,
        "source": {
            "evaluate_sha256": eval_sha,
            "config_gin_sha256": gin_sha,
        },
    }
    _save_rollout_files(rollout_records, policy_dir, metadata)

    residuals = policy.compute_thermal_residuals(
        min_model_updates=min_model_updates, clip_target_k=clip_target_k
    )
    np.savez_compressed(policy_dir / "thermal_residuals.npz", **residuals)

    summary = eval_mod.save_data(tracker, scenario_results_dir, THERMAL_TEACHER_POLICY_KEY)
    summary.update(
        {
            "seconds_per_step": float(np.mean(step_times)) if step_times else 0.0,
            "n_discrete_action": building_meta_data["n_discrete_action"],
            "n_continuous_action": building_meta_data["n_continuous_action"],
            "num_zone_temp_features": len(building_meta_data["zone_temp_indices"]),
            "num_ahus": len(building_meta_data["ahu_zone_assignments"]),
            "teacher_config_sha256": teacher_config_sha,
        }
    )
    (policy_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    metrics = _extract_metrics(summary, steps)
    valid_mask = residuals["valid_mask"]
    r_free = residuals["r_free_target"]
    valid_steps = int(valid_mask.sum())
    res_mae = float(np.mean(np.abs(r_free[valid_mask]))) if valid_steps else 0.0
    res_rmse = float(np.sqrt(np.mean(np.square(r_free[valid_mask])))) if valid_steps else 0.0
    row = {
        "building": building,
        "weather": weather,
        "steps": steps,
        "seed": seed,
        **metrics,
        "valid_residual_steps": valid_steps,
        "residual_mae_k": res_mae,
        "residual_rmse_k": res_rmse,
        "from_cache": False,
    }
    print(
        f"[COLLECT] {building}/{weather:12s} | score={row['score']:.5f} "
        f"(C={row['comfort_regret']:.4f} E={row['energy_cost']:.4f} Cb={row['carbon_emission']:.4f}) | "
        f"r_free MAE={res_mae:.4f}K RMSE={res_rmse:.4f}K ({valid_steps}/{steps})",
        flush=True,
    )
    return row


_FORK_COLLECT_CTX: dict[str, Any] = {}


def _fork_collect_worker(task: tuple[str, str]) -> tuple[str, str, dict[str, Any]]:
    building, weather = task
    ctx = _FORK_COLLECT_CTX
    row = ctx["episode_runner"](
        comp_path=ctx["comp_path"],
        out_path=ctx["out_path"],
        building=building,
        weather=weather,
        steps=ctx["steps"],
        seed=ctx["seed"],
        teacher_config=ctx["teacher_config"],
        teacher_config_sha=ctx["teacher_config_sha"],
        min_model_updates=ctx["min_model_updates"],
        clip_target_k=ctx["clip_target_k"],
    )
    return building, weather, row


def collect_thermal_rollouts(
    *,
    comp_dir: str | Path,
    output_dir: str | Path,
    scenarios: Sequence[Sequence[str]] = TRAIN_20_SCENARIOS,
    steps: int = 8640,
    seed: int = 42,
    resume: bool = True,
    num_workers: int = 1,
    teacher_config: AdaptivePlantConfig | Mapping[str, Any] | str | Path | None = None,
    teacher_source_text: str | None = None,
    min_model_updates: int = DEFAULT_MIN_MODEL_UPDATES,
    clip_target_k: float = RESIDUAL_CLIP_TARGET_K,
    episode_runner: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Collect Gen-3 `FastThermalLoadPolicy` train rollouts + 2-step thermal residuals (zero holdout leakage)."""
    if int(num_workers) < 1:
        raise ValueError(f"num_workers must be >= 1, got {num_workers!r}")
    comp_path = Path(comp_dir).resolve()
    out_path = Path(output_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for entry in scenarios:
        building, weather = str(entry[0]), str(entry[1])
        if building not in TRAIN_BUILDINGS:
            raise ValueError(
                f"Training rollout collection forbids non-train building {building!r}. "
                f"Allowed: {sorted(TRAIN_BUILDINGS)}"
            )
        pair = (building, weather)
        if pair in seen:
            raise ValueError(f"Duplicate training scenario: {pair}")
        seen.add(pair)
        pairs.append(pair)

    cfg = resolve_thermal_teacher_config(teacher_config)
    cfg_json = canonical_config_json(cfg)
    cfg_sha = hashlib.sha256(cfg_json.encode("utf-8")).hexdigest()

    teacher_dir = out_path / "teacher"
    teacher_dir.mkdir(parents=True, exist_ok=True)
    (teacher_dir / "best_config.json").write_text(cfg_json, encoding="utf-8")
    if teacher_source_text is not None:
        (teacher_dir / "thermal_load_policy.py").write_text(
            teacher_source_text, encoding="utf-8", newline="\n"
        )
    else:
        local_teacher = Path(__file__).with_name("thermal_teacher.py")
        if local_teacher.is_file():
            (teacher_dir / "thermal_load_policy.py").write_text(
                local_teacher.read_text(encoding="utf-8"), encoding="utf-8", newline="\n"
            )

    use_default_runner = episode_runner is None
    runner = _default_collect_episode if episode_runner is None else episode_runner

    rows_by_pair: dict[tuple[str, str], dict[str, Any]] = {}
    pending: list[tuple[str, str]] = []

    for building, weather in pairs:
        policy_dir = out_path / building / weather / THERMAL_TEACHER_POLICY_KEY
        if resume:
            cached = _is_valid_collected_episode(
                policy_dir, expected_steps=steps, expected_config_sha256=cfg_sha
            )
            if cached is not None:
                row = {"building": building, "weather": weather, "steps": steps, "seed": seed, **cached}
                rows_by_pair[(building, weather)] = row
                print(
                    f"[CACHE  ] {building}/{weather:12s} | score={row['score']:.5f} | "
                    f"r_free MAE={row['residual_mae_k']:.4f}K",
                    flush=True,
                )
                continue
        pending.append((building, weather))

    cwd = Path.cwd()
    try:
        if use_default_runner:
            os.chdir(comp_path)
        can_fork = (
            int(num_workers) > 1
            and len(pending) > 1
            and use_default_runner
            and "fork" in multiprocessing.get_all_start_methods()
        )
        if can_fork:
            workers = min(int(num_workers), len(pending), os.cpu_count() or int(num_workers))
            print(
                f"Collecting {len(pending)} thermal rollout episodes in parallel across {workers} CPU workers (fork)...",
                flush=True,
            )
            _FORK_COLLECT_CTX.clear()
            _FORK_COLLECT_CTX.update(
                {
                    "comp_path": comp_path,
                    "out_path": out_path,
                    "steps": steps,
                    "seed": seed,
                    "teacher_config": cfg,
                    "teacher_config_sha": cfg_sha,
                    "min_model_updates": min_model_updates,
                    "clip_target_k": clip_target_k,
                    "episode_runner": runner,
                }
            )
            try:
                mp_ctx = multiprocessing.get_context("fork")
                with ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as pool:
                    futures = [pool.submit(_fork_collect_worker, task) for task in pending]
                    for fut in as_completed(futures):
                        b, w, row = fut.result()
                        rows_by_pair[(b, w)] = row
            finally:
                _FORK_COLLECT_CTX.clear()
        else:
            if int(num_workers) > 1 and len(pending) > 1 and use_default_runner:
                print(
                    "Note: fork start method unavailable on this OS; collecting sequentially.",
                    flush=True,
                )
            for building, weather in pending:
                row = runner(
                    comp_path=comp_path,
                    out_path=out_path,
                    building=building,
                    weather=weather,
                    steps=steps,
                    seed=seed,
                    teacher_config=cfg,
                    teacher_config_sha=cfg_sha,
                    min_model_updates=min_model_updates,
                    clip_target_k=clip_target_k,
                )
                rows_by_pair[(building, weather)] = row
    finally:
        os.chdir(cwd)

    rows = [rows_by_pair[pair] for pair in pairs]
    cols = [
        "building",
        "weather",
        "steps",
        "seed",
        "score",
        "mean_reward",
        "total_reward",
        "comfort_regret",
        "energy_cost",
        "carbon_emission",
        "valid_residual_steps",
        "residual_mae_k",
        "residual_rmse_k",
        "from_cache",
    ]
    with (out_path / "collection_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)

    report = {
        "policy_key": THERMAL_TEACHER_POLICY_KEY,
        "teacher_config_sha256": cfg_sha,
        "num_scenarios": len(rows),
        "steps": steps,
        "seed": seed,
        "mean_score": float(np.mean([r["score"] for r in rows])) if rows else 0.0,
        "mean_comfort_regret": float(np.mean([r["comfort_regret"] for r in rows])) if rows else 0.0,
        "mean_energy_cost": float(np.mean([r["energy_cost"] for r in rows])) if rows else 0.0,
        "mean_carbon_emission": float(np.mean([r["carbon_emission"] for r in rows])) if rows else 0.0,
        "mean_residual_mae_k": float(np.mean([r["residual_mae_k"] for r in rows])) if rows else 0.0,
        "mean_residual_rmse_k": float(np.mean([r["residual_rmse_k"] for r in rows])) if rows else 0.0,
        "episodes": rows,
    }
    (out_path / "collection_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def _load_episode_residuals(
    dataset_root: Path,
    episode: Mapping[str, Any],
    encoder: ZoneFeatureEncoder,
) -> tuple[np.ndarray, np.ndarray]:
    rel = episode["entry"]["relative_directory"]
    res_path = dataset_root / rel / "thermal_residuals.npz"
    if not res_path.is_file():
        raise FileNotFoundError(f"Missing thermal_residuals.npz at {res_path}")
    steps = len(episode["rewards"])
    n_zones = len(encoder.zones)
    with np.load(res_path, allow_pickle=False) as data:
        zone_ids = tuple(str(z) for z in data["zone_ids"].tolist())
        if zone_ids != tuple(encoder.zones):
            raise ValueError(
                f"Residual zone_ids mismatch in {res_path}: "
                f"expected {encoder.zones[:4]}..., got {zone_ids[:4]}..."
            )
        r_free = data["r_free_target"].astype(np.float32, copy=True)
        valid_mask = data["valid_mask"].astype(bool, copy=True)
    if r_free.shape != (steps, n_zones) or not np.isfinite(r_free).all():
        raise ValueError(f"Invalid r_free_target array in {res_path}: shape={r_free.shape}")
    if valid_mask.shape != (steps,):
        raise ValueError(f"Invalid valid_mask array in {res_path}: shape={valid_mask.shape}")
    return r_free, valid_mask


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    err = yp - yt
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(np.square(err))))
    ss_res = float(np.sum(np.square(err)))
    ss_tot = float(np.sum(np.square(yt - yt.mean())))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    zero_mae = float(np.mean(np.abs(yt)))
    zero_rmse = float(np.sqrt(np.mean(np.square(yt))))
    return {
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "zero_baseline_mae": zero_mae,
        "zero_baseline_rmse": zero_rmse,
        "mae_reduction_pct": (1.0 - mae / zero_mae) * 100.0 if zero_mae > 1e-12 else 0.0,
    }


def train_thermal_ridge_suite(
    *,
    dataset_root: str | Path,
    output_dir: str | Path,
    specs: Sequence[Mapping[str, Any]] = DEFAULT_V5_TRAIN_SPECS,
    expected_steps: int = 8640,
    train_fraction: float = 0.8,
    purge_steps: int = 288,
    stride: int = 1,
) -> dict[str, Any]:
    """Train a batch of Gen-3 V5-A (`zone`) and V5-B (`residual`) Ridge models with strict temporal purge."""
    if not specs:
        raise ValueError("No training specs provided")
    root = Path(dataset_root).resolve()
    out_path = Path(output_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    manifest, episodes = load_collection(
        root, expected_steps=expected_steps, expected_policy=THERMAL_TEACHER_POLICY_KEY
    )
    print(
        f"Loaded {len(episodes)} Gen-3 thermal teacher episodes from {root} "
        f"(steps={expected_steps}, purge={purge_steps}, stride={stride})",
        flush=True,
    )

    # Group specs by (kind, feature_version) so 8.5M-row matrices are materialized only once per group.
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    seen_names: set[str] = set()
    for raw_spec in specs:
        spec = dict(raw_spec)
        name = str(spec["name"])
        if name in seen_names:
            raise ValueError(f"Duplicate training spec name: {name!r}")
        seen_names.add(name)
        kind = str(spec.get("kind", "residual"))
        if kind not in {"residual", "zone"}:
            raise ValueError(f"Unsupported spec kind {kind!r}; expected 'residual' or 'zone'")
        feat_ver = str(spec.get("feature_version", FEATURE_VERSION))
        if feat_ver not in FEATURE_SCHEMAS:
            raise ValueError(f"Unsupported feature_version: {feat_ver!r}")
        grouped.setdefault((kind, feat_ver), []).append(spec)

    results: list[dict[str, Any]] = []
    model_paths: dict[str, Path] = {}

    for (kind, feat_ver), group_specs in grouped.items():
        print(
            f"\nBuilding matrices for kind={kind}, feature_version={feat_ver} "
            f"({len(group_specs)} candidates)...",
            flush=True,
        )
        x_fit_parts: list[np.ndarray] = []
        y_fit_parts: list[np.ndarray] = []
        r_fit_parts: list[np.ndarray] = []
        x_val_parts: list[np.ndarray] = []
        y_val_parts: list[np.ndarray] = []

        for ep in episodes:
            enc = ZoneFeatureEncoder(ep["metadata"]["building_metadata"], feature_version=feat_ver)
            feats = enc.transform(ep["observations"]).astype(np.float32, copy=False)
            n_zones = len(enc.zones)
            fit_idx, val_idx = temporal_indices(
                len(ep["rewards"]),
                train_fraction=train_fraction,
                purge_steps=purge_steps,
                stride=stride,
            )
            if kind == "residual":
                targets_full, valid_mask = _load_episode_residuals(root, ep, enc)
                fit_idx = fit_idx[valid_mask[fit_idx]]
                val_idx = val_idx[valid_mask[val_idx]]
                if len(fit_idx) == 0 or len(val_idx) == 0:
                    raise ValueError(
                        f"No valid thermal residual steps in {ep['entry']['building']}/{ep['entry']['weather']}"
                    )
                y_fit_ep = targets_full[fit_idx].reshape(-1, 1)
                y_val_ep = targets_full[val_idx].reshape(-1, 1)
            else:
                zone_actions = ep["continuous_actions"][:, enc.action_indices].astype(
                    np.float32, copy=False
                )
                y_fit_ep = zone_actions[fit_idx].reshape(-1, 2)
                y_val_ep = zone_actions[val_idx].reshape(-1, 2)

            x_fit_parts.append(feats[fit_idx].reshape(-1, feats.shape[-1]))
            y_fit_parts.append(y_fit_ep)
            r_fit_parts.append(np.repeat(ep["rewards"][fit_idx].astype(np.float64), n_zones))
            x_val_parts.append(feats[val_idx].reshape(-1, feats.shape[-1]))
            y_val_parts.append(y_val_ep)

        x_fit = np.concatenate(x_fit_parts, axis=0)
        y_fit = np.concatenate(y_fit_parts, axis=0)
        r_fit = np.concatenate(r_fit_parts, axis=0)
        x_val = np.concatenate(x_val_parts, axis=0)
        y_val = np.concatenate(y_val_parts, axis=0)
        del x_fit_parts, y_fit_parts, r_fit_parts, x_val_parts, y_val_parts
        gc.collect()

        # Cache identical solved residual linear systems across (scale, max_delta_k) sweeps.
        solved_cache: dict[tuple[Any, ...], ResidualLoadRidgeModel] = {}

        for spec in group_specs:
            name = str(spec["name"])
            alpha = float(spec.get("alpha", 100000.0))
            regime_mode = str(spec.get("regime_mode", "comfort_hc"))
            regime_threshold = spec.get("regime_threshold")
            weight_mode = str(spec.get("weight_mode", "none"))
            weight_strength = float(spec.get("weight_strength", 3.0))
            weight_min = float(spec.get("weight_min", 0.05))
            sample_weight = (
                None
                if weight_mode == "none"
                else compute_reward_weights(
                    r_fit, mode=weight_mode, strength=weight_strength, min_weight=weight_min
                )
            )

            run_dir = out_path / name
            run_dir.mkdir(parents=True, exist_ok=True)

            if kind == "residual":
                max_delta_k = float(spec.get("max_delta_k", 0.75))
                residual_scale = float(spec.get("residual_scale", 1.0))
                min_upd = int(spec.get("min_model_updates", DEFAULT_MIN_MODEL_UPDATES))
                cache_key = (
                    regime_mode,
                    regime_threshold,
                    alpha,
                    weight_mode,
                    weight_strength,
                    weight_min,
                )
                base_model = solved_cache.get(cache_key)
                if base_model is None:
                    base_model = ResidualLoadRidgeModel.fit(
                        x_fit,
                        y_fit,
                        alpha=alpha,
                        feature_version=feat_ver,
                        sample_weight=sample_weight,
                        regime_mode=regime_mode,
                        regime_threshold=regime_threshold,
                        max_delta_k=max_delta_k,
                        residual_scale=residual_scale,
                        min_model_updates=min_upd,
                    )
                    solved_cache[cache_key] = base_model
                    model = base_model
                else:
                    model = base_model.clone_with_inference_params(
                        max_delta_k=max_delta_k,
                        residual_scale=residual_scale,
                        min_model_updates=min_upd,
                    )
                artifact_path = run_dir / "thermal_residual_ridge.npz"
                model.save(artifact_path)
                val_pred_raw = model.predict_raw(x_val)
                val_pred_clipped = model.predict(x_val)
                val_raw_metrics = _regression_metrics(y_val[:, 0], val_pred_raw)
                val_clip_metrics = _regression_metrics(y_val[:, 0], val_pred_clipped)
                val_scaled_metrics = _regression_metrics(
                    y_val[:, 0], residual_scale * val_pred_clipped
                )
                model_sha = sha256_file(artifact_path)
                row = {
                    "name": name,
                    "kind": RESIDUAL_MODEL_KIND,
                    "feature_version": feat_ver,
                    "regime_mode": regime_mode,
                    "regime_threshold": model.regime_threshold,
                    "regime_counts": list(model.regime_counts),
                    "alpha": alpha,
                    "max_delta_k": max_delta_k,
                    "residual_scale": residual_scale,
                    "min_model_updates": min_upd,
                    "weight_mode": weight_mode,
                    "fit_rows": int(len(x_fit)),
                    "val_rows": int(len(x_val)),
                    "val_mae": val_clip_metrics["mae"],
                    "val_rmse": val_clip_metrics["rmse"],
                    "val_r2": val_clip_metrics["r2"],
                    "val_raw_mae": val_raw_metrics["mae"],
                    "val_scaled_mae": val_scaled_metrics["mae"],
                    "val_zero_baseline_mae": val_clip_metrics["zero_baseline_mae"],
                    "val_mae_reduction_pct": val_clip_metrics["mae_reduction_pct"],
                    "model_path": str(artifact_path),
                    "model_sha256": model_sha,
                }
                print(
                    f"[TRAIN ] {name:24s} (V5-B residual | {feat_ver:14s} | {regime_mode:10s} | "
                    f"a={alpha:g} s={residual_scale:.2f} d={max_delta_k:.2f}) | "
                    f"Val MAE={row['val_mae']:.4f}K vs zero={row['val_zero_baseline_mae']:.4f}K "
                    f"({row['val_mae_reduction_pct']:+.2f}%) R2={row['val_r2']:.4f} | sha={model_sha[:10]}",
                    flush=True,
                )
            else:
                model_z = RidgeModel.fit(
                    x_fit,
                    y_fit,
                    alpha=alpha,
                    feature_version=feat_ver,
                    sample_weight=sample_weight,
                    regime_mode=regime_mode,
                    regime_threshold=regime_threshold,
                )
                artifact_path = run_dir / "zone_ridge.npz"
                model_z.save(artifact_path)
                val_pred = model_z.predict(x_val)
                err = val_pred - y_val.astype(np.float64)
                val_mae = float(np.mean(np.abs(err)))
                val_rmse = float(np.sqrt(np.mean(np.square(err))))
                damper_mae = float(np.mean(np.abs(err[:, 0])))
                reheat_mae = float(np.mean(np.abs(err[:, 1])))
                model_sha = sha256_file(artifact_path)
                row = {
                    "name": name,
                    "kind": ZONE_MODEL_KIND,
                    "feature_version": feat_ver,
                    "regime_mode": regime_mode,
                    "regime_threshold": model_z.regime_threshold,
                    "regime_counts": list(model_z.regime_counts),
                    "alpha": alpha,
                    "max_delta_k": None,
                    "residual_scale": None,
                    "min_model_updates": None,
                    "weight_mode": weight_mode,
                    "fit_rows": int(len(x_fit)),
                    "val_rows": int(len(x_val)),
                    "val_mae": val_mae,
                    "val_rmse": val_rmse,
                    "val_damper_mae": damper_mae,
                    "val_reheat_mae": reheat_mae,
                    "model_path": str(artifact_path),
                    "model_sha256": model_sha,
                }
                print(
                    f"[TRAIN ] {name:24s} (V5-A zone     | {feat_ver:14s} | {regime_mode:10s} | "
                    f"a={alpha:g}) | Val MAE={val_mae:.5f} (D={damper_mae:.5f} R={reheat_mae:.5f}) "
                    f"| sha={model_sha[:10]}",
                    flush=True,
                )

            (run_dir / "metrics.json").write_text(
                json.dumps(row, indent=2) + "\n", encoding="utf-8"
            )
            results.append(row)
            model_paths[name] = artifact_path

        del x_fit, y_fit, r_fit, x_val, y_val, solved_cache
        gc.collect()

    summary_payload = {
        "dataset_root": str(root),
        "dataset_manifest": manifest,
        "train_fraction": train_fraction,
        "purge_steps": purge_steps,
        "stride": stride,
        "models": results,
    }
    (out_path / "training_summary.json").write_text(
        json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "summary": summary_payload,
        "models": results,
        "model_paths": model_paths,
    }


_FORK_EVAL_CTX: dict[str, Any] = {}


def _run_single_eval_episode(
    *,
    comp_path: Path,
    out_path: Path,
    label: str,
    building: str,
    weather: str,
    steps: int,
    seed: int,
    policy_cls: type,
    meta: Mapping[str, Any],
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
    inst = getattr(policy_cls, "last_instance", None)
    metrics = _extract_metrics(summary, steps)
    row = {
        "policy": label,
        "model_kind": meta["model_kind"],
        "feature_version": meta["feature_version"],
        "regime_mode": meta["regime_mode"],
        "building": building,
        "weather": weather,
        "steps": steps,
        "seed": seed,
        **metrics,
        "prediction_steps": int(inst.prediction_steps) if inst else 0,
        "fallback_steps": int(inst.fallback_steps) if inst else 0,
        "model_sha256": meta["model_sha256"],
        "teacher_config_sha256": teacher_config_sha,
        "from_receipt": False,
    }
    tmp = receipt_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
    tmp.replace(receipt_path)
    print(
        f"[EVAL  ] {label:24s} | {building}/{weather:12s} | "
        f"score={row['score']:.5f} (C={row['comfort_regret']:.4f} "
        f"E={row['energy_cost']:.4f} Cb={row['carbon_emission']:.4f} fb={row['fallback_steps']})",
        flush=True,
    )
    return row


def _fork_eval_worker(task: tuple[str, str, str, str]) -> tuple[str, str, str, dict[str, Any]]:
    label, building, weather, receipt_path_str = task
    ctx = _FORK_EVAL_CTX
    row = _run_single_eval_episode(
        comp_path=ctx["comp_path"],
        out_path=ctx["out_path"],
        label=label,
        building=building,
        weather=weather,
        steps=ctx["steps"],
        seed=ctx["seed"],
        policy_cls=ctx["policy_classes"][label],
        meta=ctx["policy_meta"][label],
        teacher_config_sha=ctx["teacher_config_sha"],
        receipt_path=Path(receipt_path_str),
        evaluator=ctx["evaluator"],
    )
    return label, building, weather, row


def run_thermal_ridge_evaluation(
    *,
    comp_dir: str | Path,
    candidates: Mapping[str, str | Path | None],
    output_dir: str | Path,
    scenarios: Sequence[Sequence[str]] = HOLDOUT_10_SCENARIOS,
    steps: int = 8640,
    seed: int = 42,
    resume: bool = True,
    num_workers: int = 1,
    teacher_config: AdaptivePlantConfig | Mapping[str, Any] | str | Path | None = None,
    evaluator: Callable[..., Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate Gen-3 thermal teacher, V5-A, and V5-B policies on 10 unseen holdout scenarios."""
    if not candidates:
        raise ValueError("No candidates provided for Gen-3 thermal ridge evaluation")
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

    cfg = resolve_thermal_teacher_config(teacher_config)
    teacher_config_sha = canonical_config_sha256(cfg)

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
            if raw_model_path is None:
                model_sha = "thermal_teacher_only"
                policy_cls = build_thermal_teacher_policy_class(
                    teacher_config=cfg, policy_name=label
                )
                meta = {
                    "model_path": None,
                    "model_sha256": model_sha,
                    "model_kind": THERMAL_TEACHER_POLICY_KEY,
                    "feature_version": THERMAL_TEACHER_POLICY_KEY,
                    "regime_mode": "none",
                    "alpha": None,
                    "max_delta_k": None,
                    "residual_scale": None,
                }
            else:
                resolved = Path(raw_model_path).resolve()
                model_sha = sha256_file(resolved)
                kind = detect_model_kind(resolved)
                if kind == RESIDUAL_MODEL_KIND:
                    info_r = ResidualLoadRidgeModel.load(resolved)
                    policy_cls = build_residual_thermal_load_policy_class(
                        model_path=resolved, teacher_config=cfg, policy_name=label
                    )
                    meta = {
                        "model_path": str(resolved),
                        "model_sha256": model_sha,
                        "model_kind": RESIDUAL_MODEL_KIND,
                        "feature_version": info_r.feature_version,
                        "regime_mode": info_r.regime_mode,
                        "alpha": float(info_r.alpha),
                        "max_delta_k": float(info_r.max_delta_k),
                        "residual_scale": float(info_r.residual_scale),
                    }
                else:
                    info_z = RidgeModel.load(resolved)
                    policy_cls = build_thermal_zone_ridge_policy_class(
                        model_path=resolved, teacher_config=cfg, policy_name=label
                    )
                    meta = {
                        "model_path": str(resolved),
                        "model_sha256": model_sha,
                        "model_kind": ZONE_MODEL_KIND,
                        "feature_version": info_z.feature_version,
                        "regime_mode": getattr(info_z, "regime_mode", "none"),
                        "alpha": float(info_z.alpha),
                        "max_delta_k": None,
                        "residual_scale": None,
                    }
            policy_classes[label] = policy_cls
            policy_meta[label] = meta

            receipt_dir = out_path / "receipts" / f"{label}_{model_sha[:12]}"
            receipt_dir.mkdir(parents=True, exist_ok=True)
            for building, weather in pairs:
                receipt_path = receipt_dir / f"{building}__{weather}__s{steps}__seed{seed}.json"
                if resume and receipt_path.is_file():
                    cached = json.loads(receipt_path.read_text(encoding="utf-8"))
                    if (
                        cached.get("model_sha256") == model_sha
                        and cached.get("teacher_config_sha256") == teacher_config_sha
                        and cached.get("steps") == steps
                        and cached.get("seed") == seed
                    ):
                        row = dict(cached)
                        row["policy"] = label
                        row["from_receipt"] = True
                        results_by_key[(label, building, weather)] = row
                        print(
                            f"[CACHE ] {label:24s} | {building}/{weather:12s} | score={row['score']:.5f}",
                            flush=True,
                        )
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
                f"Evaluating {len(pending_tasks)} uncached episodes in parallel across {workers} CPU workers (fork)...",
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
                    "teacher_config_sha": teacher_config_sha,
                    "evaluator": evaluator,
                }
            )
            try:
                mp_ctx = multiprocessing.get_context("fork")
                with ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as pool:
                    futures = [pool.submit(_fork_eval_worker, t) for t in pending_tasks]
                    for fut in as_completed(futures):
                        lbl, bld, wth, row = fut.result()
                        results_by_key[(lbl, bld, wth)] = row
            finally:
                _FORK_EVAL_CTX.clear()
        else:
            if int(num_workers) > 1 and len(pending_tasks) > 1 and use_default_eval:
                print(
                    "Note: fork start method unavailable on this OS; evaluating sequentially.",
                    flush=True,
                )
            for label, building, weather, receipt_path_str in pending_tasks:
                row = _run_single_eval_episode(
                    comp_path=comp_path,
                    out_path=out_path,
                    label=label,
                    building=building,
                    weather=weather,
                    steps=steps,
                    seed=seed,
                    policy_cls=policy_classes[label],
                    meta=policy_meta[label],
                    teacher_config_sha=teacher_config_sha,
                    receipt_path=Path(receipt_path_str),
                    evaluator=evaluator,
                )
                results_by_key[(label, building, weather)] = row
    finally:
        os.chdir(cwd)

    rows = [
        results_by_key[(label, building, weather)]
        for label in candidates
        for building, weather in pairs
    ]

    teacher_scores: dict[tuple[str, str], float] = {}
    for label, meta in policy_meta.items():
        if meta["model_kind"] == THERMAL_TEACHER_POLICY_KEY:
            for building, weather in pairs:
                teacher_scores[(building, weather)] = results_by_key[(label, building, weather)][
                    "score"
                ]
            break
    teacher_mean = (
        float(np.mean(list(teacher_scores.values()))) if teacher_scores else None
    )

    summaries: list[dict[str, Any]] = []
    for label in candidates:
        sub = [r for r in rows if r["policy"] == label]
        mean_score = float(np.mean([r["score"] for r in sub]))
        meta = policy_meta[label]
        wins = (
            sum(
                1
                for r in sub
                if r["score"] < teacher_scores[(r["building"], r["weather"])]
            )
            if teacher_scores
            else None
        )
        delta_pct = (
            ((mean_score - teacher_mean) / teacher_mean) * 100.0
            if teacher_mean is not None and teacher_mean > 0
            else None
        )
        summaries.append(
            {
                "policy": label,
                "model_kind": meta["model_kind"],
                "feature_version": meta["feature_version"],
                "regime_mode": meta["regime_mode"],
                "alpha": meta["alpha"],
                "max_delta_k": meta["max_delta_k"],
                "residual_scale": meta["residual_scale"],
                "num_scenarios": len(sub),
                "mean_score": mean_score,
                "delta_vs_teacher_pct": delta_pct,
                "wins_vs_teacher": wins,
                "mean_comfort_regret": float(np.mean([r["comfort_regret"] for r in sub])),
                "mean_energy_cost": float(np.mean([r["energy_cost"] for r in sub])),
                "mean_carbon_emission": float(np.mean([r["carbon_emission"] for r in sub])),
                "total_fallback_steps": int(sum(r["fallback_steps"] for r in sub)),
                "model_sha256": meta["model_sha256"],
            }
        )
    summaries.sort(key=lambda item: item["mean_score"])

    res_cols = [
        "policy",
        "model_kind",
        "feature_version",
        "regime_mode",
        "building",
        "weather",
        "steps",
        "seed",
        "score",
        "mean_reward",
        "total_reward",
        "comfort_regret",
        "energy_cost",
        "carbon_emission",
        "prediction_steps",
        "fallback_steps",
        "model_sha256",
        "teacher_config_sha256",
        "from_receipt",
    ]
    with (out_path / "evaluation_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=res_cols)
        writer.writeheader()
        writer.writerows(rows)

    sum_cols = [
        "policy",
        "model_kind",
        "feature_version",
        "regime_mode",
        "alpha",
        "max_delta_k",
        "residual_scale",
        "num_scenarios",
        "mean_score",
        "delta_vs_teacher_pct",
        "wins_vs_teacher",
        "mean_comfort_regret",
        "mean_energy_cost",
        "mean_carbon_emission",
        "total_fallback_steps",
        "model_sha256",
    ]
    with (out_path / "evaluation_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=sum_cols)
        writer.writeheader()
        writer.writerows(summaries)

    report = {
        "teacher_config_sha256": teacher_config_sha,
        "steps": steps,
        "seed": seed,
        "scenarios": [list(p) for p in pairs],
        "policies": policy_meta,
        "summaries": summaries,
        "results": rows,
    }
    (out_path / "evaluation_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report
