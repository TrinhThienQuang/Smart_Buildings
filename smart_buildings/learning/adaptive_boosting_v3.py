"""Adaptive Boosting V3: Frozen AdaptivePlantPolicy + Pure-NumPy GBDT on 20-scenario rollouts.

Single-variable, apples-to-apples counterpart to Quang's `MLP V5` (0.02122 LB) and
Phong's `Adaptive Ridge V2` (0.02208 LB):
- Freezes the exact team champion plant (`a4b5ef33...` / `1b243673...`) with zero manual
  margin overrides.
- Trains unweighted HistGBM / LightGBM zone policies on the shared 20-scenario x 8640-step
  `exp-quang-adaptive-rollouts` dataset (buildings 1, 2, 4, 5; zero holdout leakage).
- Uses 27 physically consistent causal features (`zone-v3-phys`), including 1-step & 6-step
  temperature/weather deltas, within-AHU context, and `_physical_kelvin` conversion so OAT
  and SAT are in true physical Celsius.
- Compiles trees into flat NumPy arrays (`allow_pickle=False`) for Kaggle `Internet: Off`
  inference with zero `sklearn` / `lightgbm` / `torch` runtime imports.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import importlib.util
import json
import multiprocessing
import os
from pathlib import Path
import random
import re
import sys
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np

FROZEN_TEACHER_CONFIG_SHA256 = (
    "a4b5ef33f5b47b46d17a6f600cb80337f65184960e97aeab285d361957607038"
)
FROZEN_TEACHER_POLICY_SHA256 = (
    "1b243673f716b37349b70fc7e34cb866c4e21f31284236d689ef7eca28644cb7"
)
DISTILLATION_COLLECTION_SCHEMA = "adaptive-zone-distillation-v1"
TEACHER_POLICY_KEY = "adaptive_teacher"

TARGET_FIELDS = (
    "supply_air_damper_percentage_command",
    "reheat_valve_percentage_command",
)

FEATURE_VERSION_V3 = "zone-v3-phys"

FEATURE_NAMES_V3_PHYS = (
    "zone_temperature_c",
    "heating_setpoint_c",
    "cooling_setpoint_c",
    "below_heating_k",
    "above_cooling_k",
    "damper_position_signal",
    "reheat_position_signal",
    "airflow_setpoint",
    "outdoor_temperature_c",
    "supply_temperature_c",
    "ahu_run_signal",
    "comfort_now",
    "comfort_soon",
    "occupancy_signal",
    "hod_sin",
    "hod_cos",
    "dow_sin",
    "dow_cos",
    "signed_band_error_k",
    "temp_minus_supply_k",
    "oat_minus_zone_k",
    "ahu_max_below_k",
    "ahu_max_above_k",
    "ahu_mean_signed_err_k",
    "delta_temp_1step_k",
    "delta_temp_6step_k",
    "delta_outdoor_6step_k",
)

V3_FEATURE_SETS: dict[str, tuple[str, ...]] = {
    FEATURE_VERSION_V3: FEATURE_NAMES_V3_PHYS,
}

VALID_BOOSTING_MODES = ("direct", "cold_gated")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _eval_flat_forest(x: np.ndarray, forest: Mapping[str, Any], batch_size: int = 32768) -> np.ndarray:
    """Evaluate a compiled flat tree forest in pure NumPy (leaf self-loop traversal)."""
    n_samples = x.shape[0]
    roots = forest["roots"]
    base_score = float(forest["base_score"])
    n_trees = roots.shape[0]
    if n_trees == 0:
        return np.full(n_samples, base_score, dtype=np.float64)

    feat_idx = forest["feature_idx"]
    thresh = forest["threshold"]
    left = forest["left"]
    right = forest["right"]
    val = forest["value"]
    max_depth = int(forest["max_depth"])

    out = np.empty(n_samples, dtype=np.float64)
    for start in range(0, n_samples, batch_size):
        end = min(start + batch_size, n_samples)
        xb = x[start:end]
        nb = end - start
        nodes = np.broadcast_to(roots[None, :], (nb, n_trees)).copy()
        row_idx = np.arange(nb)[:, None]
        for _ in range(max_depth):
            go_left = xb[row_idx, feat_idx[nodes]] <= thresh[nodes]
            nodes = np.where(go_left, left[nodes], right[nodes])
        out[start:end] = base_score + val[nodes].sum(axis=1)
    return out


class CompiledZoneForestV3:
    """Pure-NumPy two-output boosted forest (`allow_pickle=False`) for V3 zone inference."""

    def __init__(
        self,
        feature_version: str,
        forests: tuple[dict[str, Any], dict[str, Any]],
        backend: str = "hist_gbm",
    ) -> None:
        if feature_version not in V3_FEATURE_SETS:
            raise ValueError(f"Unknown feature_version {feature_version!r}")
        if len(forests) != 2:
            raise ValueError("Expected 2 forests (damper, reheat)")
        self.feature_version = feature_version
        self.feature_names = V3_FEATURE_SETS[feature_version]
        self.backend = str(backend)
        self.forests = forests
        self._validate()

    def _validate(self) -> None:
        n_features = len(self.feature_names)
        for t_idx, forest in enumerate(self.forests):
            base_score = float(forest["base_score"])
            max_depth = int(forest["max_depth"])
            roots = np.asarray(forest["roots"], dtype=np.int32)
            feat = np.asarray(forest["feature_idx"], dtype=np.int32)
            thresh = np.asarray(forest["threshold"], dtype=np.float64)
            left = np.asarray(forest["left"], dtype=np.int32)
            right = np.asarray(forest["right"], dtype=np.int32)
            val = np.asarray(forest["value"], dtype=np.float64)
            n_nodes = len(val)
            if not np.isfinite(base_score) or max_depth < 0:
                raise ValueError(f"Invalid base_score/max_depth for target {t_idx}")
            if roots.ndim != 1 or any(a.ndim != 1 or len(a) != n_nodes for a in (feat, thresh, left, right, val)):
                raise ValueError(f"Invalid node array shapes for target {t_idx}")
            if n_nodes > 0:
                if len(roots) > 0 and (roots.min() < 0 or roots.max() >= n_nodes):
                    raise ValueError(f"Root index out of bounds for target {t_idx}")
                if feat.min() < 0 or feat.max() >= n_features:
                    raise ValueError(f"Feature index out of bounds for target {t_idx}")
                if left.min() < 0 or left.max() >= n_nodes or right.min() < 0 or right.max() >= n_nodes:
                    raise ValueError(f"Child index out of bounds for target {t_idx}")
                if not np.isfinite(thresh).all() or not np.isfinite(val).all():
                    raise ValueError(f"Nonfinite threshold/value for target {t_idx}")
            forest["base_score"] = base_score
            forest["max_depth"] = max_depth
            forest["roots"] = roots
            forest["feature_idx"] = feat
            forest["threshold"] = thresh
            forest["left"] = left
            forest["right"] = right
            forest["value"] = val

    def predict(self, x: np.ndarray, batch_size: int = 32768) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != len(self.feature_names) or not np.isfinite(arr).all():
            raise ValueError("Invalid feature matrix for CompiledZoneForestV3")
        preds = np.column_stack([
            _eval_flat_forest(arr, self.forests[0], batch_size=batch_size),
            _eval_flat_forest(arr, self.forests[1], batch_size=batch_size),
        ])
        if not np.isfinite(preds).all():
            raise ValueError("Nonfinite prediction from CompiledZoneForestV3")
        return np.clip(preds, -1.0, 1.0)

    def summary(self) -> dict[str, Any]:
        return {
            "model_type": "numpy_boosted_trees_v3",
            "backend": self.backend,
            "feature_version": self.feature_version,
            "n_features": len(self.feature_names),
            "targets": {
                TARGET_FIELDS[i]: {
                    "n_trees": int(len(self.forests[i]["roots"])),
                    "n_nodes": int(len(self.forests[i]["value"])),
                    "max_depth": int(self.forests[i]["max_depth"]),
                    "base_score": float(self.forests[i]["base_score"]),
                }
                for i in range(2)
            },
        }

    def save(self, path: str | Path) -> None:
        payload: dict[str, Any] = {
            "model_type": np.array("numpy_boosted_trees_v3"),
            "backend": np.array(self.backend),
            "feature_version": np.array(self.feature_version),
            "feature_names": np.array(self.feature_names),
            "target_fields": np.array(TARGET_FIELDS),
        }
        for i, forest in enumerate(self.forests):
            payload[f"t{i}_base_score"] = np.array(float(forest["base_score"]), dtype=np.float64)
            payload[f"t{i}_max_depth"] = np.array(int(forest["max_depth"]), dtype=np.int32)
            payload[f"t{i}_roots"] = np.asarray(forest["roots"], dtype=np.int32)
            payload[f"t{i}_feature_idx"] = np.asarray(forest["feature_idx"], dtype=np.int32)
            payload[f"t{i}_threshold"] = np.asarray(forest["threshold"], dtype=np.float64)
            payload[f"t{i}_left"] = np.asarray(forest["left"], dtype=np.int32)
            payload[f"t{i}_right"] = np.asarray(forest["right"], dtype=np.int32)
            payload[f"t{i}_value"] = np.asarray(forest["value"], dtype=np.float64)
        np.savez_compressed(path, **payload)

    @classmethod
    def load(cls, path: str | Path) -> "CompiledZoneForestV3":
        with np.load(path, allow_pickle=False) as data:
            if "model_type" in data and str(data["model_type"].item()) != "numpy_boosted_trees_v3":
                raise ValueError(f"Unexpected model_type in {path}: {data['model_type'].item()!r}")
            feature_version = str(data["feature_version"].item())
            expected_names = V3_FEATURE_SETS.get(feature_version)
            if expected_names is None or tuple(data["feature_names"].tolist()) != expected_names:
                raise ValueError(f"Feature schema mismatch in {path}")
            if tuple(data["target_fields"].tolist()) != TARGET_FIELDS:
                raise ValueError(f"Target schema mismatch in {path}")
            forests = []
            for i in range(2):
                forests.append({
                    "base_score": float(data[f"t{i}_base_score"].item()),
                    "max_depth": int(data[f"t{i}_max_depth"].item()),
                    "roots": np.asarray(data[f"t{i}_roots"], dtype=np.int32).copy(),
                    "feature_idx": np.asarray(data[f"t{i}_feature_idx"], dtype=np.int32).copy(),
                    "threshold": np.asarray(data[f"t{i}_threshold"], dtype=np.float64).copy(),
                    "left": np.asarray(data[f"t{i}_left"], dtype=np.int32).copy(),
                    "right": np.asarray(data[f"t{i}_right"], dtype=np.int32).copy(),
                    "value": np.asarray(data[f"t{i}_value"], dtype=np.float64).copy(),
                })
            return cls(
                feature_version=feature_version,
                forests=(forests[0], forests[1]),
                backend=str(data["backend"].item()) if "backend" in data else "hist_gbm",
            )


class PhysicalZoneFeatureEncoderV3:
    """Strictly causal 27-feature encoder (`zone-v3-phys`) with physical Kelvin/Celsius parity."""

    def __init__(self, metadata: Mapping[str, Any], feature_version: str = FEATURE_VERSION_V3) -> None:
        if feature_version not in V3_FEATURE_SETS:
            raise ValueError(f"Unknown feature_version {feature_version!r}")
        self.feature_version = feature_version
        self.feature_names = V3_FEATURE_SETS[feature_version]
        names = list(metadata["observation_field_names"])
        if len(set(names)) != len(names):
            raise ValueError("Duplicate observation field names")
        self.width = len(names)
        lookup = {name: i for i, name in enumerate(names)}
        self.zones = tuple(sorted(metadata["zone_action_indices"]))
        if not self.zones:
            raise ValueError("No zone action mapping")
        self.action_indices = np.array(
            [[metadata["zone_action_indices"][z][f] for f in TARGET_FIELDS] for z in self.zones],
            dtype=int,
        )
        flat = self.action_indices.ravel()
        if len(set(flat)) != len(flat) or flat.min() < 0 or flat.max() >= int(metadata["n_continuous_action"]):
            raise ValueError("Invalid/overlapping zone action indices")

        parents: dict[str, str] = {}
        for ahu, rooms in metadata["ahu_zone_assignments"].items():
            for room in rooms:
                zone = room.replace("room_", "VAV_")
                if zone in parents:
                    raise ValueError(f"Zone {zone} assigned to multiple AHUs")
                parents[zone] = ahu

        ahu_to_idx: dict[str, list[int]] = {}
        for z_idx, zone in enumerate(self.zones):
            if zone not in parents:
                raise ValueError(f"Zone {zone} missing from ahu_zone_assignments")
            ahu_to_idx.setdefault(parents[zone], []).append(z_idx)
        self.ahu_groups = tuple(np.asarray(idxs, dtype=int) for idxs in ahu_to_idx.values())
        self.zone_parent_ahu = tuple(parents[z] for z in self.zones)

        try:
            self.zone_columns = np.array(
                [
                    [
                        lookup[f"{z}_{field}"]
                        for field in (
                            "zone_air_temperature_sensor",
                            "zone_air_heating_temperature_setpoint_sensor",
                            "zone_air_cooling_temperature_setpoint_sensor",
                            *TARGET_FIELDS,
                            "supply_air_flowrate_setpoint",
                        )
                    ]
                    for z in self.zones
                ],
                dtype=int,
            )
            self.ahu_columns = np.array(
                [
                    [
                        lookup[f"ahs_{parents[z]}_{field}"]
                        for field in (
                            "outside_air_temperature_sensor",
                            "supply_air_temperature_sensor",
                            "supervisor_run_command",
                        )
                    ]
                    for z in self.zones
                ],
                dtype=int,
            )
            self.global_columns = [
                lookup[f]
                for f in (
                    "comfort_mode_now",
                    "comfort_mode_soon",
                    "num_occupants",
                    "hod_sin_000",
                    "hod_cos_000",
                    "dow_sin_000",
                    "dow_cos_000",
                )
            ]
        except KeyError as exc:
            raise ValueError(f"Missing sensor field in observation schema: {exc}") from exc

        self.normalizers = metadata["observation_normalization_metadata"]
        self._temp_history: deque[np.ndarray] = deque(maxlen=7)
        self._outside_history: deque[np.ndarray] = deque(maxlen=7)

    def reset(self) -> None:
        self._temp_history.clear()
        self._outside_history.clear()

    def _native(self, values: np.ndarray, field: str) -> np.ndarray:
        norm = self.normalizers.get(field)
        return values if norm is None else values * norm["sample_std"] + norm["sample_mean"]

    def _physical_kelvin(self, values: np.ndarray, field: str) -> np.ndarray:
        """Return physical Kelvin whether the simulator emitted raw Kelvin or z-scored values."""
        arr = np.asarray(values, dtype=np.float64)
        return arr if float(np.median(arr)) > 150.0 else self._native(arr, field)

    def _extract_instantaneous(
        self, obs: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if obs.ndim != 2 or obs.shape[1] != self.width or not np.isfinite(obs).all():
            raise ValueError("Invalid observation array shape or nonfinite entries")
        z = obs[:, self.zone_columns]
        a = obs[:, self.ahu_columns]
        temp = self._physical_kelvin(z[:, :, 0], "zone_air_temperature_sensor")
        low = self._physical_kelvin(z[:, :, 1], "zone_air_heating_temperature_setpoint_sensor")
        high = self._physical_kelvin(z[:, :, 2], "zone_air_cooling_temperature_setpoint_sensor")
        if np.any(high <= low):
            raise ValueError("Invalid zone temperature setpoint band (high <= low)")
        outside = self._physical_kelvin(a[:, :, 0], "outside_air_temperature_sensor")
        supply = self._physical_kelvin(a[:, :, 1], "supply_air_temperature_sensor")
        below = np.maximum(low - temp, 0.0)
        above = np.maximum(temp - high, 0.0)
        global_values = np.broadcast_to(
            obs[:, None, self.global_columns],
            (len(obs), len(self.zones), len(self.global_columns)),
        )
        base = np.concatenate(
            (
                np.stack(
                    (
                        temp - 273.15,
                        low - 273.15,
                        high - 273.15,
                        below,
                        above,
                        z[:, :, 3],
                        z[:, :, 4],
                        z[:, :, 5],
                        outside - 273.15,
                        supply - 273.15,
                        a[:, :, 2],
                    ),
                    axis=-1,
                ),
                global_values,
            ),
            axis=-1,
        )
        return base, temp, outside, supply, below, above

    def transform_episode(self, observations: np.ndarray) -> np.ndarray:
        """Encode full episode `(T, obs_dim)` -> `(T, n_zones, 27)` strictly causally."""
        obs = np.asarray(observations, dtype=np.float64)
        base, temp, outside, supply, below, above = self._extract_instantaneous(obs)
        t_len, n_zones = temp.shape

        signed_err = below - above
        ahu_max_below = np.empty((t_len, n_zones), dtype=np.float64)
        ahu_max_above = np.empty((t_len, n_zones), dtype=np.float64)
        ahu_mean_err = np.empty((t_len, n_zones), dtype=np.float64)
        for grp in self.ahu_groups:
            ahu_max_below[:, grp] = below[:, grp].max(axis=1, keepdims=True)
            ahu_max_above[:, grp] = above[:, grp].max(axis=1, keepdims=True)
            ahu_mean_err[:, grp] = signed_err[:, grp].mean(axis=1, keepdims=True)

        delta_temp_1 = np.zeros((t_len, n_zones), dtype=np.float64)
        if t_len > 1:
            delta_temp_1[1:] = np.clip(temp[1:] - temp[:-1], -5.0, 5.0)

        delta_temp_6 = np.zeros((t_len, n_zones), dtype=np.float64)
        delta_out_6 = np.zeros((t_len, n_zones), dtype=np.float64)
        for step in range(1, t_len):
            prev = max(0, step - 6)
            delta_temp_6[step] = np.clip(temp[step] - temp[prev], -10.0, 10.0)
            delta_out_6[step] = np.clip(outside[step] - outside[prev], -15.0, 15.0)

        extra = np.stack(
            (
                signed_err,
                np.clip(temp - supply, -30.0, 30.0),
                np.clip(outside - temp, -60.0, 40.0),
                ahu_max_below,
                ahu_max_above,
                ahu_mean_err,
                delta_temp_1,
                delta_temp_6,
                delta_out_6,
            ),
            axis=-1,
        )
        return np.concatenate((base, extra), axis=-1)

    def transform_step(self, obs_1d: np.ndarray) -> np.ndarray:
        """Stateful single-step encoder `(obs_dim,)` -> `(n_zones, 27)` matching `transform_episode`."""
        obs = np.asarray(obs_1d, dtype=np.float64)[None, :]
        base, temp, outside, supply, below, above = self._extract_instantaneous(obs)
        temp_row = temp[0]
        outside_row = outside[0]
        self._temp_history.append(temp_row.copy())
        self._outside_history.append(outside_row.copy())

        if len(self._temp_history) >= 2:
            delta_temp_1 = np.clip(temp_row - self._temp_history[-2], -5.0, 5.0)
        else:
            delta_temp_1 = np.zeros_like(temp_row)

        delta_temp_6 = np.clip(temp_row - self._temp_history[0], -10.0, 10.0)
        delta_out_6 = np.clip(outside_row - self._outside_history[0], -15.0, 15.0)

        signed_err = below[0] - above[0]
        ahu_max_below = np.empty_like(temp_row)
        ahu_max_above = np.empty_like(temp_row)
        ahu_mean_err = np.empty_like(temp_row)
        for grp in self.ahu_groups:
            ahu_max_below[grp] = below[0, grp].max()
            ahu_max_above[grp] = above[0, grp].max()
            ahu_mean_err[grp] = signed_err[grp].mean()

        extra = np.stack(
            (
                signed_err,
                np.clip(temp_row - supply[0], -30.0, 30.0),
                np.clip(outside_row - temp_row, -60.0, 40.0),
                ahu_max_below,
                ahu_max_above,
                ahu_mean_err,
                delta_temp_1,
                delta_temp_6,
                delta_out_6,
            ),
            axis=-1,
        )
        return np.concatenate((base[0], extra), axis=-1)


def find_teacher_dir(input_root: str | Path, explicit: str | Path | None = None) -> Path:
    """Locate `teacher/` folder containing `adaptive_plant_policy.py` and `best_config.json`."""
    if explicit is not None:
        p = Path(explicit)
        candidate = p / "teacher" if (p / "teacher" / "best_config.json").is_file() else p
        if (candidate / "best_config.json").is_file() and (
            candidate / "adaptive_plant_policy.py"
        ).is_file():
            return candidate.resolve()
        raise FileNotFoundError(f"Missing frozen teacher files under {p}")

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
        f"Found multiple non-frozen teacher folders: {[str(m) for m in matches]}. Set TEACHER_DIR explicitly."
    )


def load_frozen_adaptive_teacher(
    teacher_dir: str | Path,
    *,
    expected_config_sha256: str | None = FROZEN_TEACHER_CONFIG_SHA256,
    expected_policy_sha256: str | None = FROZEN_TEACHER_POLICY_SHA256,
) -> dict[str, Any]:
    """Load and hash-verify the frozen `AdaptivePlantPolicy` champion."""
    folder = find_teacher_dir(teacher_dir, explicit=teacher_dir)
    cfg_path = folder / "best_config.json"
    pol_path = folder / "adaptive_plant_policy.py"
    cfg_bytes = cfg_path.read_bytes()
    pol_text = pol_path.read_text(encoding="utf-8")
    cfg_sha = hashlib.sha256(cfg_bytes).hexdigest()
    pol_sha = hashlib.sha256(pol_text.encode("utf-8")).hexdigest()
    if expected_config_sha256 and cfg_sha != expected_config_sha256:
        raise ValueError(
            f"Teacher config SHA-256 mismatch: expected {expected_config_sha256}, got {cfg_sha}"
        )
    if expected_policy_sha256 and pol_sha != expected_policy_sha256:
        raise ValueError(
            f"Teacher policy SHA-256 mismatch: expected {expected_policy_sha256}, got {pol_sha}"
        )

    mod_name = f"frozen_adaptive_teacher_{pol_sha[:12]}"
    spec = importlib.util.spec_from_file_location(mod_name, pol_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load module spec from {pol_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)

    cfg_dict = json.loads(cfg_bytes.decode("utf-8"))
    config = module.AdaptivePlantConfig(**cfg_dict)
    return {
        "teacher_dir": folder,
        "module": module,
        "config": config,
        "config_dict": cfg_dict,
        "config_bytes": cfg_bytes,
        "policy_source": pol_text,
        "config_sha256": cfg_sha,
        "policy_sha256": pol_sha,
    }


def save_frozen_teacher(output_dir: str | Path, teacher: Mapping[str, Any]) -> Path:
    """Copy verified frozen teacher files into `output_dir/teacher/` for standalone downstream use."""
    folder = Path(output_dir) / "teacher"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "best_config.json").write_bytes(teacher["config_bytes"])
    (folder / "adaptive_plant_policy.py").write_text(teacher["policy_source"], encoding="utf-8")
    return folder


def build_adaptive_boosting_v3_policy_class(
    teacher: Mapping[str, Any],
    *,
    model_path: str | Path | None = None,
    expected_model_sha256: str | None = None,
    boosting_mode: str = "direct",
    cold_boost_alpha: float = 1.0,
    policy_name: str = "adaptive_boosting_v3",
) -> type:
    """Create a hybrid policy: 100% Frozen `AdaptivePlantPolicy` (Plant) + Pure-NumPy GBDT (Zone)."""
    if boosting_mode not in VALID_BOOSTING_MODES:
        raise ValueError(f"Unsupported boosting_mode {boosting_mode!r}; expected {VALID_BOOSTING_MODES}")
    base_cls = teacher["module"].AdaptivePlantPolicy
    teacher_config = teacher["config"]

    loaded_model: CompiledZoneForestV3 | None = None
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
        loaded_model = CompiledZoneForestV3.load(resolved_model_path)

    cold_alpha = float(np.clip(cold_boost_alpha, 0.0, 1.0))

    class AdaptiveBoostingV3Policy(base_cls):  # type: ignore[valid-type, misc]
        name = policy_name
        last_instance = None

        def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any = None) -> None:
            super().__init__(building_meta_data, action_spec, config=teacher_config)
            self._action_spec = action_spec
            self.model = loaded_model
            self.model_path = resolved_model_path
            self.model_sha256 = model_sha
            self.boosting_mode = boosting_mode
            self.cold_boost_alpha = cold_alpha
            self.encoder = (
                PhysicalZoneFeatureEncoderV3(building_meta_data, feature_version=loaded_model.feature_version)
                if loaded_model is not None
                else None
            )
            self.action_calls = 0
            self.prediction_steps = 0
            self.tree_active_steps = 0
            self.fallback_steps = 0
            type(self).last_instance = self

        def reset(self) -> None:
            super().reset()
            if getattr(self, "encoder", None) is not None:
                self.encoder.reset()
            self.action_calls = 0
            self.prediction_steps = 0
            self.tree_active_steps = 0
            self.fallback_steps = 0

        def _zone_cold_heat_gates(self, obs_arr: np.ndarray) -> np.ndarray:
            assert self.encoder is not None
            zone_to_gate: dict[str, float] = {}
            for i, ctrl in enumerate(self.ahu_controllers):
                zones = ctrl["zones"]
                if not zones:
                    continue
                mean_t = float(np.mean([self._denormalize_zone_temp(obs_arr[z["temp_idx"]]) for z in zones]))
                oat_k = float(obs_arr[ctrl["oat_idx"]]) if ctrl.get("oat_idx") is not None else None
                if oat_k is None or not np.isfinite(oat_k):
                    gate = 0.0
                else:
                    if oat_k <= 150.0:
                        oat_norm = self.metadata["observation_normalization_metadata"].get(
                            "outside_air_temperature_sensor"
                        )
                        if oat_norm is not None:
                            oat_k = oat_k * oat_norm["sample_std"] + oat_norm["sample_mean"]
                    cold_deep = float(np.clip(((mean_t - oat_k) - 18.0) / 12.0, 0.0, 1.0))
                    u_heat = max(0.0, float(self._ahu_state[i]["u_smooth"]))
                    heat_load = float(np.clip((u_heat - 0.30) / 0.40, 0.0, 1.0))
                    gate = cold_deep * heat_load
                for z in zones:
                    zone_to_gate[z["vav_id"]] = gate
            return np.array([zone_to_gate.get(z, 0.0) for z in self.encoder.zones], dtype=np.float64)

        def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
            arr = np.asarray(obs, dtype=np.float64)
            baseline = super().get_action(arr)
            self.action_calls += 1
            continuous = np.asarray(baseline["continuous_action"], dtype=np.float32).copy()
            discrete = np.asarray(baseline["discrete_action"], dtype=np.int32).copy()

            if self.model is not None and self.encoder is not None:
                try:
                    feats = self.encoder.transform_step(arr)
                    idx = self.encoder.action_indices
                    if self.boosting_mode == "direct":
                        pred = self.model.predict(feats)
                        continuous[idx] = pred.astype(np.float32)
                        self.tree_active_steps += 1
                    elif self.boosting_mode == "cold_gated":
                        gates = self._zone_cold_heat_gates(arr)
                        blend = np.clip(self.cold_boost_alpha * gates, 0.0, 1.0)[:, None]
                        if np.any(blend > 0.0):
                            pred = self.model.predict(feats)
                            base_zone = continuous[idx].astype(np.float64)
                            continuous[idx] = np.clip(
                                (1.0 - blend) * base_zone + blend * pred, -1.0, 1.0
                            ).astype(np.float32)
                            self.tree_active_steps += 1
                    self.prediction_steps += 1
                except (ValueError, FloatingPointError):
                    self.fallback_steps += 1

            continuous = np.clip(continuous, -1.0, 1.0).astype(np.float32)
            if self._action_spec is not None:
                try:
                    cont_spec = self._action_spec["continuous_action"]
                    disc_spec = self._action_spec["discrete_action"]
                    continuous = np.clip(continuous, cont_spec.low, cont_spec.high).astype(np.float32)
                    discrete = np.clip(discrete, disc_spec.low, disc_spec.high).astype(np.int32)
                except (KeyError, TypeError, AttributeError):
                    pass

            return {"continuous_action": continuous, "discrete_action": discrete}

    return AdaptiveBoostingV3Policy


# === Training & Validation Helpers (stripped from submission notebook 20) ===

TRAIN_20_PAIRS: tuple[tuple[str, str], ...] = (
    ("building_train_1", "atlanta_2"), ("building_train_1", "denver_7"),
    ("building_train_1", "fairbanks_1"), ("building_train_1", "phoenix_5"), ("building_train_1", "singapore_8"),
    ("building_train_2", "atlanta_3"), ("building_train_2", "denver_8"),
    ("building_train_2", "fairbanks_2"), ("building_train_2", "phoenix_6"), ("building_train_2", "singapore_1"),
    ("building_train_4", "atlanta_5"), ("building_train_4", "denver_2"),
    ("building_train_4", "fairbanks_4"), ("building_train_4", "phoenix_8"), ("building_train_4", "singapore_3"),
    ("building_train_5", "atlanta_6"), ("building_train_5", "denver_3"),
    ("building_train_5", "fairbanks_5"), ("building_train_5", "phoenix_1"), ("building_train_5", "singapore_4"),
)

HOLDOUT_10_SCENARIOS: tuple[tuple[str, str], ...] = (
    ("building_train_7", "atlanta_8"), ("building_train_7", "denver_5"),
    ("building_train_7", "fairbanks_7"), ("building_train_7", "phoenix_3"), ("building_train_7", "singapore_6"),
    ("building_train_8", "atlanta_1"), ("building_train_8", "denver_6"),
    ("building_train_8", "fairbanks_8"), ("building_train_8", "phoenix_4"), ("building_train_8", "singapore_7"),
)

ALLOWED_TRAIN_BUILDINGS = frozenset({"building_train_1", "building_train_2", "building_train_4", "building_train_5"})
FORBIDDEN_TRAIN_BUILDINGS = frozenset({"building_train_7", "building_train_8"})


def find_adaptive_rollout_root(
    input_root: str | Path,
    explicit: str | Path | None = None,
    *,
    smoke: bool = False,
) -> Path:
    """Locate `exp-quang-adaptive-rollouts` root containing `distillation_collection.json`."""
    if explicit is not None:
        root = Path(explicit).resolve()
        if not (root / "distillation_collection.json").is_file():
            raise FileNotFoundError(f"Missing distillation_collection.json under {root}")
        return root
    matches = sorted({p.parent.resolve() for p in Path(input_root).rglob("distillation_collection.json")})
    if len(matches) > 1:
        wanted = "smoke_only" if smoke else "complete_train_20"
        filtered = [
            m for m in matches
            if json.loads((m / "distillation_collection.json").read_text(encoding="utf-8")).get("status") == wanted
        ]
        if filtered:
            matches = filtered
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly 1 distillation_collection.json under {input_root}; found {len(matches)}: "
            f"{[str(m) for m in matches]}. Set ROLLOUT_ROOT explicitly."
        )
    return matches[0]


def temporal_split_indices(
    steps: int,
    *,
    train_fraction: float = 0.8,
    purge_steps: int = 288,
    stride: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    if not (0.0 < train_fraction < 1.0) or purge_steps < 0 or stride < 1:
        raise ValueError("Invalid temporal split arguments")
    cut = int(steps * train_fraction)
    fit_idx = np.arange(0, max(0, cut - int(purge_steps)), int(stride))
    val_idx = np.arange(cut, steps, int(stride))
    if len(fit_idx) == 0 or len(val_idx) == 0:
        raise ValueError("Episode too short for temporal split/purge")
    return fit_idx, val_idx


def iter_adaptive_rollout_episodes(
    rollout_root: str | Path,
    *,
    smoke: bool = False,
    verify_hashes: bool = True,
) -> Iterator[dict[str, Any]]:
    """Stream validated episodes one-by-one from `exp-quang-adaptive-rollouts/output`."""
    root = Path(rollout_root).resolve()
    report_path = root / "distillation_collection.json"
    if not report_path.is_file():
        raise FileNotFoundError(f"Missing {report_path}")
    report = json.loads(report_path.read_text(encoding="utf-8"))

    expected_steps = 288 if smoke else 8640
    expected_status = "smoke_only" if smoke else "complete_train_20"
    if report.get("schema") != DISTILLATION_COLLECTION_SCHEMA:
        raise ValueError(f"Unexpected collection schema: {report.get('schema')!r}")
    if report.get("status") != expected_status or int(report.get("steps", -1)) != expected_steps:
        raise ValueError(
            f"Collection status/steps mismatch: got ({report.get('status')!r}, {report.get('steps')}), "
            f"expected ({expected_status!r}, {expected_steps})"
        )
    if (
        report.get("teacher_config_sha256") != FROZEN_TEACHER_CONFIG_SHA256
        or report.get("teacher_source_sha256") != FROZEN_TEACHER_POLICY_SHA256
    ):
        raise ValueError("Rollout teacher hashes do not match frozen AdaptivePlantPolicy champion")
    if verify_hashes and (root / "manifest.json").is_file():
        if report.get("manifest_sha256") != sha256_file(root / "manifest.json"):
            raise ValueError("Rollout manifest_sha256 mismatch")

    entries = report.get("episodes", [])
    pairs = {(e["building"], e["weather"]) for e in entries}
    leaked = [b for b, _ in pairs if b not in ALLOWED_TRAIN_BUILDINGS]
    if leaked:
        raise ValueError(f"Holdout/unknown building leakage in rollout collection: {sorted(set(leaked))}")
    if not smoke and (len(entries) != 20 or pairs != set(TRAIN_20_PAIRS)):
        raise ValueError(f"Expected exact 20 train pairs; got {len(entries)} episodes")

    for entry in entries:
        b, w = str(entry["building"]), str(entry["weather"])
        rel = str(entry["relative_directory"])
        expected_rel = f"{b}/{w}/{TEACHER_POLICY_KEY}"
        if rel != expected_rel or int(entry["steps"]) != expected_steps:
            raise ValueError(f"Invalid episode entry: {entry}")
        folder = (root / rel).resolve()
        if not folder.is_relative_to(root):
            raise ValueError(f"Unsafe episode path: {rel}")
        if verify_hashes and "files" in entry:
            for fname, expected_sha in entry["files"].items():
                if sha256_file(folder / fname) != expected_sha:
                    raise ValueError(f"Rollout file hash mismatch: {folder / fname}")
        meta = json.loads((folder / "rollout_metadata.json").read_text(encoding="utf-8"))
        if (meta.get("building"), meta.get("weather"), meta.get("policy_key")) != (b, w, TEACHER_POLICY_KEY):
            raise ValueError(f"Rollout metadata mismatch in {folder}")
        if int(meta.get("num_steps", -1)) != expected_steps:
            raise ValueError(f"Incomplete rollout in {folder}: {meta.get('num_steps')} != {expected_steps}")
        with np.load(folder / "rollout.npz", allow_pickle=False) as npz:
            obs = np.asarray(npz["observations"], dtype=np.float32)
            cont = np.asarray(npz["continuous_actions"], dtype=np.float32)
            rew = np.asarray(npz["rewards"], dtype=np.float64)
        yield {
            "building": b,
            "weather": w,
            "steps": expected_steps,
            "metadata": meta["building_metadata"],
            "observations": obs,
            "continuous_actions": cont,
            "rewards": rew,
        }


def build_v3_dataset_from_rollouts(
    rollout_root: str | Path,
    *,
    smoke: bool = False,
    train_fraction: float = 0.8,
    purge_steps: int = 288,
    stride: int = 2,
    max_zones_per_step: int | None = None,
    seed: int = 42,
    verify_hashes: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Stream 20-scenario rollouts into flat `(x_fit, y_fit, x_val, y_val)` float32 arrays."""
    x_fit_parts, y_fit_parts, x_val_parts, y_val_parts = [], [], [], []
    episode_logs: list[dict[str, Any]] = []
    effective_purge = min(purge_steps, 24) if smoke else purge_steps

    for ep_idx, ep in enumerate(iter_adaptive_rollout_episodes(rollout_root, smoke=smoke, verify_hashes=verify_hashes)):
        enc = PhysicalZoneFeatureEncoderV3(ep["metadata"], feature_version=FEATURE_VERSION_V3)
        feats = enc.transform_episode(ep["observations"]).astype(np.float32)
        targets = ep["continuous_actions"][:, enc.action_indices].astype(np.float32)
        fit_idx, val_idx = temporal_split_indices(
            len(feats), train_fraction=train_fraction, purge_steps=effective_purge, stride=stride
        )

        n_zones = feats.shape[1]
        if max_zones_per_step is not None and max_zones_per_step < n_zones:
            rng = np.random.default_rng(seed + ep_idx)
            f_zones = np.stack([rng.choice(n_zones, max_zones_per_step, replace=False) for _ in fit_idx])
            v_zones = np.stack([rng.choice(n_zones, max_zones_per_step, replace=False) for _ in val_idx])
            xf = feats[fit_idx[:, None], f_zones].reshape(-1, len(FEATURE_NAMES_V3_PHYS))
            yf = targets[fit_idx[:, None], f_zones].reshape(-1, 2)
            xv = feats[val_idx[:, None], v_zones].reshape(-1, len(FEATURE_NAMES_V3_PHYS))
            yv = targets[val_idx[:, None], v_zones].reshape(-1, 2)
        else:
            xf = feats[fit_idx].reshape(-1, len(FEATURE_NAMES_V3_PHYS))
            yf = targets[fit_idx].reshape(-1, 2)
            xv = feats[val_idx].reshape(-1, len(FEATURE_NAMES_V3_PHYS))
            yv = targets[val_idx].reshape(-1, 2)

        x_fit_parts.append(xf)
        y_fit_parts.append(yf)
        x_val_parts.append(xv)
        y_val_parts.append(yv)
        episode_logs.append({
            "building": ep["building"],
            "weather": ep["weather"],
            "n_zones": int(n_zones),
            "fit_rows": int(len(xf)),
            "val_rows": int(len(xv)),
        })
        del ep, feats, targets

    return (
        np.concatenate(x_fit_parts, axis=0),
        np.concatenate(y_fit_parts, axis=0),
        np.concatenate(x_val_parts, axis=0),
        np.concatenate(y_val_parts, axis=0),
        episode_logs,
    )


def _compile_sklearn_hgb(estimator: Any, n_features: int) -> dict[str, Any]:
    base_score = float(np.asarray(estimator._baseline_prediction, dtype=np.float64).ravel()[0])
    roots, feat_parts, thresh_parts, left_parts, right_parts, val_parts = [], [], [], [], [], []
    offset = 0
    max_depth = 0
    for iter_preds in estimator._predictors:
        nodes = iter_preds[0].nodes
        n_nodes = len(nodes)
        roots.append(offset)
        is_leaf = nodes["is_leaf"].astype(bool)
        global_ids = np.arange(n_nodes, dtype=np.int32) + offset
        feat = np.where(is_leaf, 0, nodes["feature_idx"].astype(np.int32))
        thresh = np.where(is_leaf, 0.0, nodes["num_threshold"].astype(np.float64))
        left = np.where(is_leaf, global_ids, nodes["left"].astype(np.int32) + offset)
        right = np.where(is_leaf, global_ids, nodes["right"].astype(np.int32) + offset)
        val = np.where(is_leaf, nodes["value"].astype(np.float64), 0.0)
        if "depth" in nodes.dtype.names and n_nodes > 0:
            depth = int(nodes["depth"].max())
        else:
            depths = np.zeros(n_nodes, dtype=np.int32)
            stack = [0]
            while stack:
                u = stack.pop()
                if not is_leaf[u]:
                    lc, rc = int(nodes["left"][u]), int(nodes["right"][u])
                    depths[lc] = depths[rc] = depths[u] + 1
                    stack.extend((lc, rc))
            depth = int(depths.max()) if n_nodes > 0 else 0
        max_depth = max(max_depth, depth)
        if n_nodes > 0 and (feat.min() < 0 or feat.max() >= n_features):
            raise ValueError("Compiled HGB feature_idx out of bounds")
        feat_parts.append(feat)
        thresh_parts.append(thresh)
        left_parts.append(left)
        right_parts.append(right)
        val_parts.append(val)
        offset += n_nodes
    return {
        "base_score": base_score,
        "max_depth": max_depth,
        "roots": np.asarray(roots, dtype=np.int32),
        "feature_idx": np.concatenate(feat_parts) if offset else np.empty(0, dtype=np.int32),
        "threshold": np.concatenate(thresh_parts) if offset else np.empty(0, dtype=np.float64),
        "left": np.concatenate(left_parts) if offset else np.empty(0, dtype=np.int32),
        "right": np.concatenate(right_parts) if offset else np.empty(0, dtype=np.int32),
        "value": np.concatenate(val_parts) if offset else np.empty(0, dtype=np.float64),
    }


def _compile_lightgbm(estimator: Any, n_features: int) -> dict[str, Any]:
    dump = estimator.booster_.dump_model()
    roots, feat_list, thresh_list, left_list, right_list, val_list = [], [], [], [], [], []
    max_depth = 0

    def _add(node: dict[str, Any], depth: int) -> int:
        nonlocal max_depth
        max_depth = max(max_depth, depth)
        idx = len(val_list)
        feat_list.append(0)
        thresh_list.append(0.0)
        left_list.append(idx)
        right_list.append(idx)
        val_list.append(0.0)
        if "leaf_value" in node:
            val_list[idx] = float(node["leaf_value"])
            return idx
        f_idx = int(node["split_feature"])
        if not 0 <= f_idx < n_features:
            raise ValueError(f"LightGBM split_feature out of bounds: {f_idx}")
        feat_list[idx] = f_idx
        thresh_list[idx] = float(node["threshold"])
        left_list[idx] = _add(node["left_child"], depth + 1)
        right_list[idx] = _add(node["right_child"], depth + 1)
        return idx

    for info in dump.get("tree_info", []):
        roots.append(_add(info["tree_structure"], 0))
    return {
        "base_score": 0.0,
        "max_depth": max_depth,
        "roots": np.asarray(roots, dtype=np.int32),
        "feature_idx": np.asarray(feat_list, dtype=np.int32),
        "threshold": np.asarray(thresh_list, dtype=np.float64),
        "left": np.asarray(left_list, dtype=np.int32),
        "right": np.asarray(right_list, dtype=np.int32),
        "value": np.asarray(val_list, dtype=np.float64),
    }


def feature_split_counts(forest: Mapping[str, Any], feature_names: tuple[str, ...]) -> dict[str, int]:
    n_nodes = len(forest["value"])
    if n_nodes == 0:
        return {name: 0 for name in feature_names}
    ids = np.arange(n_nodes, dtype=np.int32)
    is_internal = (forest["left"] != ids) | (forest["right"] != ids)
    counts = np.bincount(forest["feature_idx"][is_internal], minlength=len(feature_names))
    return {name: int(counts[i]) for i, name in enumerate(feature_names)}


def fit_v3_tree_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_valid: np.ndarray | None = None,
    y_valid: np.ndarray | None = None,
    *,
    backend: str = "hist_gbm",
    max_iter: int = 300,
    learning_rate: float = 0.05,
    max_leaf_nodes: int = 31,
    max_depth: int = 6,
    min_samples_leaf: int = 200,
    l2_regularization: float = 10.0,
    random_state: int = 42,
) -> tuple[CompiledZoneForestV3, dict[str, Any]]:
    """Train unweighted GBDT (`hist_gbm` or `lightgbm`) on 20-scenario data & compile to pure NumPy."""
    fnames = FEATURE_NAMES_V3_PHYS
    x_arr = np.asarray(x_train, dtype=np.float32)
    y_arr = np.clip(np.asarray(y_train, dtype=np.float32), -1.0, 1.0)
    if x_arr.ndim != 2 or x_arr.shape[1] != len(fnames) or y_arr.shape != (len(x_arr), 2):
        raise ValueError("Invalid training arrays for fit_v3_tree_model")

    estimators, forests = [], []
    if backend == "hist_gbm":
        from sklearn.ensemble import HistGradientBoostingRegressor

        for t_idx in range(2):
            est = HistGradientBoostingRegressor(
                loss="squared_error",
                learning_rate=learning_rate,
                max_iter=max_iter,
                max_leaf_nodes=max_leaf_nodes,
                max_depth=max_depth,
                min_samples_leaf=min_samples_leaf,
                l2_regularization=l2_regularization,
                early_stopping=False,
                random_state=random_state + t_idx,
            )
            est.fit(x_arr, y_arr[:, t_idx])
            estimators.append(est)
            forests.append(_compile_sklearn_hgb(est, len(fnames)))
    elif backend == "lightgbm":
        import lightgbm as lgb

        for t_idx in range(2):
            est = lgb.LGBMRegressor(
                objective="regression",
                n_estimators=max_iter,
                learning_rate=learning_rate,
                num_leaves=max_leaf_nodes,
                max_depth=max_depth,
                min_child_samples=min_samples_leaf,
                reg_lambda=l2_regularization,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                random_state=random_state + t_idx,
                n_jobs=-1,
                verbose=-1,
            )
            est.fit(x_arr, y_arr[:, t_idx])
            estimators.append(est)
            forests.append(_compile_lightgbm(est, len(fnames)))
    else:
        raise ValueError(f"Unsupported backend {backend!r}")

    model = CompiledZoneForestV3(
        feature_version=FEATURE_VERSION_V3,
        forests=(forests[0], forests[1]),
        backend=backend,
    )
    probe = x_arr[: min(2048, len(x_arr))]
    ref = np.column_stack([np.clip(e.predict(probe), -1.0, 1.0) for e in estimators])
    comp = model.predict(probe.astype(np.float64))
    max_diff = float(np.max(np.abs(comp - ref)))
    if not np.allclose(comp, ref, rtol=1e-4, atol=1e-4):
        raise RuntimeError(f"Compiled forest diverged from {backend} (max_abs_diff={max_diff:.6g})")

    metrics: dict[str, Any] = {}
    if x_valid is not None and y_valid is not None and len(x_valid) > 0:
        yv = np.asarray(y_valid, dtype=np.float64)
        pred_v = model.predict(x_valid)
        diff = pred_v - yv
        mean_base = np.broadcast_to(y_arr.mean(axis=0, dtype=np.float64), yv.shape)
        metrics = {
            "val_mae": float(np.mean(np.abs(diff))),
            "val_mse": float(np.mean(diff ** 2)),
            "val_damper_mae": float(np.mean(np.abs(diff[:, 0]))),
            "val_reheat_mae": float(np.mean(np.abs(diff[:, 1]))),
            "train_mean_baseline_val_mae": float(np.mean(np.abs(mean_base - yv))),
        }

    info = {
        **model.summary(),
        "hyperparameters": {
            "max_iter": max_iter,
            "learning_rate": learning_rate,
            "max_leaf_nodes": max_leaf_nodes,
            "max_depth": max_depth,
            "min_samples_leaf": min_samples_leaf,
            "l2_regularization": l2_regularization,
            "weighted": False,
        },
        "compiled_max_abs_diff": max_diff,
        "imitation_metrics": metrics,
        "split_counts": {TARGET_FIELDS[i]: feature_split_counts(forests[i], fnames) for i in range(2)},
    }
    return model, info


def evaluate_v3_gates(
    candidate_scores: Mapping[str, float],
    reference_scores: Mapping[str, float],
) -> dict[str, Any]:
    """Compute both Quang's retention gate and strict improvement gate on paired holdout scenarios."""
    keys = sorted(set(candidate_scores) & set(reference_scores))
    if not keys:
        raise ValueError("No overlapping holdout scenarios")
    cand = np.array([candidate_scores[k] for k in keys], dtype=np.float64)
    ref = np.array([reference_scores[k] for k in keys], dtype=np.float64)
    deltas = cand - ref
    rel_deltas = deltas / np.maximum(ref, 1e-12)
    mean_cand, mean_ref = float(np.mean(cand)), float(np.mean(ref))
    rel_imp = (mean_ref - mean_cand) / max(mean_ref, 1e-12)
    wins = int(np.sum(cand < ref))
    worst_rel_reg = float(np.max(rel_deltas))
    loo = [float(np.mean(np.delete(deltas, i))) for i in range(len(keys))] if len(keys) > 1 else [mean_cand - mean_ref]
    worst_loo = float(max(loo))

    passes_retention = bool(mean_cand <= mean_ref * 1.05 and worst_rel_reg <= 0.10)
    passes_improvement = bool(mean_cand < mean_ref and worst_rel_reg <= 0.08 and worst_loo < 0.0)
    return {
        "scenario_count": len(keys),
        "mean_candidate": mean_cand,
        "mean_reference": mean_ref,
        "mean_delta": mean_cand - mean_ref,
        "relative_improvement": rel_imp,
        "wins": wins,
        "worst_relative_regression": worst_rel_reg,
        "worst_leave_one_out_mean_delta": worst_loo,
        "passes_retention_gate": passes_retention,
        "passes_improvement_gate": passes_improvement,
    }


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


_FORK_CTX: dict[str, Any] = {}


def _run_eval_episode(
    *,
    comp_path: Path,
    out_path: Path,
    label: str,
    building: str,
    weather: str,
    steps: int,
    seed: int,
    policy_cls: type,
    boosting_mode: str,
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
        raise ValueError(f"Incomplete episode {building}/{weather}: {summary['total_steps']} != {steps}")
    inst = policy_cls.last_instance
    metrics = _extract_metrics(summary, steps)
    row = {
        "policy": label,
        "boosting_mode": boosting_mode,
        "scenario": f"{building}/{weather}",
        "building": building,
        "weather": weather,
        "steps": steps,
        "seed": seed,
        **metrics,
        "action_calls": int(inst.action_calls) if inst else 0,
        "prediction_steps": int(inst.prediction_steps) if inst else 0,
        "tree_active_steps": int(inst.tree_active_steps) if inst else 0,
        "fallback_steps": int(inst.fallback_steps) if inst else 0,
        "model_sha256": model_sha,
        "teacher_config_sha256": teacher_config_sha,
        "from_receipt": False,
    }
    tmp = receipt_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
    tmp.replace(receipt_path)
    print(
        f"[DONE ] {label:18s} | {building}/{weather:11s} | score={row['score']:.5f} "
        f"(C={row['comfort_regret']:.4f} E={row['energy_cost']:.4f} Cb={row['carbon_emission']:.4f} "
        f"active={row['tree_active_steps']}/{steps} fb={row['fallback_steps']})",
        flush=True,
    )
    return row


def _fork_worker(task: tuple[str, str, str, str]) -> tuple[str, str, str, dict[str, Any]]:
    label, building, weather, receipt_str = task
    ctx = _FORK_CTX
    meta = ctx["policy_meta"][label]
    row = _run_eval_episode(
        comp_path=ctx["comp_path"],
        out_path=ctx["out_path"],
        label=label,
        building=building,
        weather=weather,
        steps=ctx["steps"],
        seed=ctx["seed"],
        policy_cls=ctx["policy_classes"][label],
        boosting_mode=meta["boosting_mode"],
        model_sha=meta["model_sha256"],
        teacher_config_sha=ctx["teacher_config_sha"],
        receipt_path=Path(receipt_str),
        evaluator=ctx["evaluator"],
    )
    return label, building, weather, row


def run_v3_holdout_evaluation(
    *,
    comp_dir: str | Path,
    teacher: Mapping[str, Any],
    candidates: Sequence[tuple[str, str | Path | None, str]],
    output_dir: str | Path,
    scenarios: Sequence[Sequence[str]] = HOLDOUT_10_SCENARIOS,
    steps: int = 8640,
    seed: int = 42,
    resume: bool = True,
    num_workers: int = 4,
    evaluator: Callable[..., Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate V3 candidates on holdout scenarios in parallel with atomic resume receipts."""
    comp_path = Path(comp_dir).resolve()
    out_path = Path(output_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    pairs: list[tuple[str, str]] = []
    for b, w in scenarios:
        b_s, w_s = str(b), str(w)
        if b_s not in FORBIDDEN_TRAIN_BUILDINGS:
            raise ValueError(f"Holdout evaluation expects buildings 7/8 only; got {b_s!r}")
        pairs.append((b_s, w_s))

    use_default_eval = evaluator is None
    if evaluator is None:
        from smart_buildings.evaluate import evaluate_policy_for_config
        evaluator = evaluate_policy_for_config

    policy_classes: dict[str, type] = {}
    policy_meta: dict[str, dict[str, Any]] = {}
    results_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    pending: list[tuple[str, str, str, str]] = []

    cwd = Path.cwd()
    try:
        os.chdir(comp_path)
        for label, raw_model_path, mode in candidates:
            model_sha = sha256_file(raw_model_path) if raw_model_path is not None else "teacher_only"
            policy_cls = build_adaptive_boosting_v3_policy_class(
                teacher,
                model_path=raw_model_path,
                boosting_mode=mode,
                policy_name=label,
            )
            policy_classes[label] = policy_cls
            policy_meta[label] = {
                "model_path": str(Path(raw_model_path).resolve()) if raw_model_path else None,
                "model_sha256": model_sha,
                "boosting_mode": "teacher_only" if raw_model_path is None else mode,
            }
            receipt_dir = out_path / "receipts" / f"{label}_{model_sha[:12]}"
            receipt_dir.mkdir(parents=True, exist_ok=True)
            for building, weather in pairs:
                rcpt = receipt_dir / f"{building}__{weather}__s{steps}__seed{seed}.json"
                if resume and rcpt.is_file():
                    cached = json.loads(rcpt.read_text(encoding="utf-8"))
                    if (
                        cached.get("model_sha256") == model_sha
                        and cached.get("teacher_config_sha256") == teacher["config_sha256"]
                        and cached.get("steps") == steps
                        and cached.get("seed") == seed
                        and cached.get("boosting_mode") == policy_meta[label]["boosting_mode"]
                    ):
                        row = dict(cached)
                        row["policy"] = label
                        row["from_receipt"] = True
                        results_by_key[(label, building, weather)] = row
                        print(f"[CACHE] {label:18s} | {building}/{weather:11s} | score={row['score']:.5f}", flush=True)
                        continue
                pending.append((label, building, weather, str(rcpt)))

        can_fork = (
            int(num_workers) > 1
            and len(pending) > 1
            and use_default_eval
            and "fork" in multiprocessing.get_all_start_methods()
        )
        if can_fork:
            workers = min(int(num_workers), len(pending), os.cpu_count() or int(num_workers))
            print(f"Running {len(pending)} episodes across {workers} CPU workers (fork)...", flush=True)
            _FORK_CTX.clear()
            _FORK_CTX.update({
                "comp_path": comp_path,
                "out_path": out_path,
                "steps": steps,
                "seed": seed,
                "policy_classes": policy_classes,
                "policy_meta": policy_meta,
                "teacher_config_sha": teacher["config_sha256"],
                "evaluator": evaluator,
            })
            try:
                mp_ctx = multiprocessing.get_context("fork")
                with ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as pool:
                    futs = [pool.submit(_fork_worker, t) for t in pending]
                    for fut in as_completed(futs):
                        lbl, bld, wth, row = fut.result()
                        results_by_key[(lbl, bld, wth)] = row
            finally:
                _FORK_CTX.clear()
        else:
            for lbl, bld, wth, rcpt_str in pending:
                meta = policy_meta[lbl]
                row = _run_eval_episode(
                    comp_path=comp_path,
                    out_path=out_path,
                    label=lbl,
                    building=bld,
                    weather=wth,
                    steps=steps,
                    seed=seed,
                    policy_cls=policy_classes[lbl],
                    boosting_mode=meta["boosting_mode"],
                    model_sha=meta["model_sha256"],
                    teacher_config_sha=teacher["config_sha256"],
                    receipt_path=Path(rcpt_str),
                    evaluator=evaluator,
                )
                results_by_key[(lbl, bld, wth)] = row
    finally:
        os.chdir(cwd)

    rows = [results_by_key[(label, b, w)] for label, _, _ in candidates for b, w in pairs]
    with (out_path / "holdout10_per_scenario.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    ref_label = candidates[0][0]
    ref_map = {r["scenario"]: r["score"] for r in rows if r["policy"] == ref_label}
    summaries: list[dict[str, Any]] = []
    comparisons: dict[str, Any] = {}
    for label, _, _ in candidates:
        sub = [r for r in rows if r["policy"] == label]
        summaries.append({
            "policy": label,
            "boosting_mode": policy_meta[label]["boosting_mode"],
            "mean_score": float(np.mean([r["score"] for r in sub])),
            "mean_comfort_regret": float(np.mean([r["comfort_regret"] for r in sub])),
            "mean_energy_cost": float(np.mean([r["energy_cost"] for r in sub])),
            "mean_carbon_emission": float(np.mean([r["carbon_emission"] for r in sub])),
            "mean_tree_active_steps": float(np.mean([r["tree_active_steps"] for r in sub])),
            "total_fallback_steps": int(sum(r["fallback_steps"] for r in sub)),
            "model_sha256": policy_meta[label]["model_sha256"],
        })
        if label != ref_label:
            cand_map = {r["scenario"]: r["score"] for r in sub}
            comparisons[label] = evaluate_v3_gates(cand_map, ref_map)
    summaries.sort(key=lambda item: item["mean_score"])

    with (out_path / "holdout10_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
        w.writeheader()
        w.writerows(summaries)

    report = {
        "schema_version": 1,
        "status": "complete_holdout_10" if (steps == 8640 and len(pairs) == 10) else "smoke_only",
        "steps_per_episode": steps,
        "seed": seed,
        "reference_policy": ref_label,
        "teacher_config_sha256": teacher["config_sha256"],
        "teacher_policy_sha256": teacher["policy_sha256"],
        "policies": policy_meta,
        "summaries": summaries,
        "comparisons": comparisons,
    }
    (out_path / "holdout10_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
