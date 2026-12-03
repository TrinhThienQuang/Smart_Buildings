"""Pure-NumPy Gradient Boosted Tree inference, zone-v1/v2-ahu features, and Boosting trainer.

Embedded verbatim in notebook 07 (`07_train_boosting.ipynb`) and exported as
`learned_zone_boosting_policy.py`.
Zero scikit-learn / LightGBM / simulator imports are needed during inference:
trained decision trees are compiled into flat NumPy arrays (`zone_boosting.npz`)
and evaluated with vectorized pure-NumPy traversal (no pickle, safe across
Python 3.12/3.13 and Kaggle Internet=Off).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

TARGET_FIELDS = (
    'supply_air_damper_percentage_command',
    'reheat_valve_percentage_command',
)

FEATURE_NAMES_V1 = (
    'zone_temperature_c',
    'heating_setpoint_c',
    'cooling_setpoint_c',
    'below_heating_k',
    'above_cooling_k',
    'damper_position_signal',
    'reheat_position_signal',
    'airflow_setpoint',
    'outdoor_temperature_c',
    'supply_temperature_c',
    'ahu_run_signal',
    'comfort_now',
    'comfort_soon',
    'occupancy_signal',
    'hod_sin',
    'hod_cos',
    'dow_sin',
    'dow_cos',
)

FEATURE_NAMES_V2_AHU_EXTRA = (
    'ahu_max_below_heating',
    'ahu_max_above_cooling',
    'ahu_mean_error',
)

FEATURE_SETS: dict[str, tuple[str, ...]] = {
    'zone-v1': FEATURE_NAMES_V1,
    'zone-v2-ahu': FEATURE_NAMES_V1 + FEATURE_NAMES_V2_AHU_EXTRA,
}


class ZoneBoostingFeatureEncoder:
    """Map observation/metadata to (time, zone, feature) without building/zone IDs.

    Supports:
    - ``zone-v1`` (18 features): identical schema and values to ``ZoneFeatureEncoder``
      in ``zone_baseline.py`` for a strict 1-variable ablation vs Ridge v2.
    - ``zone-v2-ahu`` (21 features): ``zone-v1`` plus 3 within-AHU context features
      (``ahu_max_below_heating``, ``ahu_max_above_cooling``, ``ahu_mean_error``)
      computed dynamically from ``ahu_zone_assignments``.
    """

    def __init__(self, metadata: dict[str, Any], feature_version: str = 'zone-v1') -> None:
        if feature_version not in FEATURE_SETS:
            raise ValueError(
                f'Unknown feature_version {feature_version!r}; expected one of {sorted(FEATURE_SETS)}'
            )
        self.feature_version = feature_version
        self.feature_names = FEATURE_SETS[feature_version]
        self.width = len(metadata['observation_field_names'])
        names = metadata['observation_field_names']
        if len(set(names)) != len(names):
            raise ValueError('Duplicate observation field names')
        lookup = {name: i for i, name in enumerate(names)}
        self.zones = tuple(sorted(metadata['zone_action_indices']))
        if not self.zones:
            raise ValueError('No zone action mapping')
        self.action_indices = np.array(
            [[metadata['zone_action_indices'][z][f] for f in TARGET_FIELDS] for z in self.zones],
            dtype=int,
        )
        flat = self.action_indices.ravel()
        if len(set(flat)) != len(flat) or flat.min() < 0 or flat.max() >= metadata['n_continuous_action']:
            raise ValueError('Invalid/overlapping zone action indices')

        parents: dict[str, str] = {}
        for ahu, rooms in metadata['ahu_zone_assignments'].items():
            for room in rooms:
                zone = room.replace('room_', 'VAV_')
                if zone in parents:
                    raise ValueError('Zone assigned to more than one AHU')
                parents[zone] = ahu

        ahu_to_zone_idx: dict[str, list[int]] = {}
        for z_idx, zone in enumerate(self.zones):
            if zone not in parents:
                raise ValueError(f'Zone {zone} missing from ahu_zone_assignments')
            ahu_to_zone_idx.setdefault(parents[zone], []).append(z_idx)
        self.ahu_groups: tuple[np.ndarray, ...] = tuple(
            np.asarray(idxs, dtype=int) for idxs in ahu_to_zone_idx.values()
        )

        try:
            self.zone_columns = np.array(
                [
                    [
                        lookup[f'{z}_{field}']
                        for field in (
                            'zone_air_temperature_sensor',
                            'zone_air_heating_temperature_setpoint_sensor',
                            'zone_air_cooling_temperature_setpoint_sensor',
                            *TARGET_FIELDS,
                            'supply_air_flowrate_setpoint',
                        )
                    ]
                    for z in self.zones
                ]
            )
            self.ahu_columns = np.array(
                [
                    [
                        lookup[f'ahs_{parents[z]}_{field}']
                        for field in (
                            'outside_air_temperature_sensor',
                            'supply_air_temperature_sensor',
                            'supervisor_run_command',
                        )
                    ]
                    for z in self.zones
                ]
            )
            self.global_columns = [
                lookup[f]
                for f in (
                    'comfort_mode_now',
                    'comfort_mode_soon',
                    'num_occupants',
                    'hod_sin_000',
                    'hod_cos_000',
                    'dow_sin_000',
                    'dow_cos_000',
                )
            ]
        except KeyError as error:
            raise ValueError(f'Missing zone/AHU/global sensor field: {error}') from error

        self.normalizers = metadata['observation_normalization_metadata']
        for field in (
            'zone_air_temperature_sensor',
            'outside_air_temperature_sensor',
            'supply_air_temperature_sensor',
        ):
            norm = self.normalizers.get(field, {})
            if (
                not np.isfinite(norm.get('sample_mean', np.nan))
                or not np.isfinite(norm.get('sample_std', np.nan))
                or norm.get('sample_std', 0) <= 0
            ):
                raise ValueError(f'Missing/invalid temperature normalizer: {field}')

    def _native(self, values: np.ndarray, field: str) -> np.ndarray:
        norm = self.normalizers.get(field)
        return values if norm is None else values * norm['sample_std'] + norm['sample_mean']

    def transform(self, observations: np.ndarray) -> np.ndarray:
        obs = np.asarray(observations, dtype=np.float64)
        if obs.ndim != 2 or obs.shape[1] != self.width or not np.isfinite(obs).all():
            raise ValueError('Invalid observation shape or nonfinite features')
        z = obs[:, self.zone_columns]
        a = obs[:, self.ahu_columns]
        temp = self._native(z[:, :, 0], 'zone_air_temperature_sensor')
        low = self._native(z[:, :, 1], 'zone_air_heating_temperature_setpoint_sensor')
        high = self._native(z[:, :, 2], 'zone_air_cooling_temperature_setpoint_sensor')
        if np.any(high <= low):
            raise ValueError('Invalid zone temperature setpoint band')
        outside = self._native(a[:, :, 0], 'outside_air_temperature_sensor')
        supply = self._native(a[:, :, 1], 'supply_air_temperature_sensor')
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
        if self.feature_version == 'zone-v1':
            return base

        # zone-v2-ahu: causal within-AHU context computed from current timestep only.
        signed_error = below - above  # >0 too cold (heating), <0 too hot (cooling)
        ahu_max_below = np.zeros_like(below)
        ahu_max_above = np.zeros_like(above)
        ahu_mean_err = np.zeros_like(signed_error)
        for group in self.ahu_groups:
            ahu_max_below[:, group] = np.max(below[:, group], axis=1, keepdims=True)
            ahu_max_above[:, group] = np.max(above[:, group], axis=1, keepdims=True)
            ahu_mean_err[:, group] = np.mean(signed_error[:, group], axis=1, keepdims=True)
        ahu_extra = np.stack((ahu_max_below, ahu_max_above, ahu_mean_err), axis=-1)
        return np.concatenate((base, ahu_extra), axis=-1)


def _eval_flat_forest(
    x: np.ndarray,
    base_score: float,
    roots: np.ndarray,
    feature_idx: np.ndarray,
    threshold: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    value: np.ndarray,
    max_depth: int,
    batch_size: int = 32768,
) -> np.ndarray:
    """Evaluate a compiled flat forest using vectorized leaf self-loop traversal.

    For leaf nodes, ``left[node] == right[node] == node`` and ``feature_idx[node] == 0``.
    Running ``max_depth`` vectorized steps moves every ``(sample, tree)`` pair to its
    exact terminal leaf without Python loops over trees or samples.
    """
    n_samples = x.shape[0]
    n_trees = roots.shape[0]
    if n_trees == 0:
        return np.full(n_samples, base_score, dtype=np.float64)

    out = np.empty(n_samples, dtype=np.float64)
    for start in range(0, n_samples, batch_size):
        end = min(start + batch_size, n_samples)
        xb = x[start:end]
        nb = end - start
        idx = np.broadcast_to(roots, (nb, n_trees)).copy()
        row_idx = np.arange(nb)[:, None]
        for _ in range(max_depth):
            f = feature_idx[idx]
            go_left = xb[row_idx, f] <= threshold[idx]
            idx = np.where(go_left, left[idx], right[idx])
        out[start:end] = base_score + value[idx].sum(axis=1)
    return out


class BoostingModel:
    """Portable pure-NumPy two-output boosted decision tree ensemble (damper, reheat)."""

    def __init__(
        self,
        feature_version: str,
        forests: tuple[dict[str, Any], dict[str, Any]],
        backend: str = 'hist_gbm',
    ) -> None:
        if feature_version not in FEATURE_SETS:
            raise ValueError(f'Unknown feature_version: {feature_version}')
        if len(forests) != 2:
            raise ValueError('BoostingModel requires exactly 2 target forests (damper, reheat)')
        self.feature_version = feature_version
        self.feature_names = FEATURE_SETS[feature_version]
        self.backend = str(backend)
        self.forests = forests
        self._validate()

    def _validate(self) -> None:
        n_features = len(self.feature_names)
        for t_idx, forest in enumerate(self.forests):
            base_score = float(forest['base_score'])
            max_depth = int(forest['max_depth'])
            roots = np.asarray(forest['roots'], dtype=np.int32)
            feat = np.asarray(forest['feature_idx'], dtype=np.int32)
            thresh = np.asarray(forest['threshold'], dtype=np.float64)
            left = np.asarray(forest['left'], dtype=np.int32)
            right = np.asarray(forest['right'], dtype=np.int32)
            val = np.asarray(forest['value'], dtype=np.float64)
            n_nodes = len(val)
            if not np.isfinite(base_score) or max_depth < 0:
                raise ValueError(f'Invalid base_score/max_depth for target {t_idx}')
            if roots.ndim != 1 or any(a.ndim != 1 or len(a) != n_nodes for a in (feat, thresh, left, right, val)):
                raise ValueError(f'Invalid node array shapes for target {t_idx}')
            if n_nodes == 0:
                if len(roots) != 0:
                    raise ValueError(f'Non-empty roots with empty node table for target {t_idx}')
            else:
                if len(roots) > 0 and (roots.min() < 0 or roots.max() >= n_nodes):
                    raise ValueError(f'Tree root index out of bounds for target {t_idx}')
                if feat.min() < 0 or feat.max() >= n_features:
                    raise ValueError(f'Feature index out of bounds for target {t_idx}')
                if left.min() < 0 or left.max() >= n_nodes or right.min() < 0 or right.max() >= n_nodes:
                    raise ValueError(f'Child node index out of bounds for target {t_idx}')
                if not np.isfinite(thresh).all() or not np.isfinite(val).all():
                    raise ValueError(f'Nonfinite threshold/value in forest for target {t_idx}')
            forest['base_score'] = base_score
            forest['max_depth'] = max_depth
            forest['roots'] = roots
            forest['feature_idx'] = feat
            forest['threshold'] = thresh
            forest['left'] = left
            forest['right'] = right
            forest['value'] = val

    def predict(self, x: np.ndarray, batch_size: int = 32768) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != len(self.feature_names) or not np.isfinite(arr).all():
            raise ValueError('Invalid prediction features')
        preds = np.empty((arr.shape[0], 2), dtype=np.float64)
        for t_idx, forest in enumerate(self.forests):
            preds[:, t_idx] = _eval_flat_forest(
                arr,
                forest['base_score'],
                forest['roots'],
                forest['feature_idx'],
                forest['threshold'],
                forest['left'],
                forest['right'],
                forest['value'],
                forest['max_depth'],
                batch_size=batch_size,
            )
        if not np.isfinite(preds).all():
            raise ValueError('Nonfinite boosting model prediction')
        return np.clip(preds, -1.0, 1.0)

    def save(self, path: str | Path) -> None:
        payload: dict[str, Any] = {
            'model_type': np.array('numpy_boosted_trees'),
            'backend': np.array(self.backend),
            'feature_version': np.array(self.feature_version),
            'feature_names': np.array(self.feature_names),
            'target_fields': np.array(TARGET_FIELDS),
        }
        for t_idx, forest in enumerate(self.forests):
            prefix = f't{t_idx}_'
            payload[prefix + 'base_score'] = np.array(forest['base_score'], dtype=np.float64)
            payload[prefix + 'max_depth'] = np.array(forest['max_depth'], dtype=np.int32)
            payload[prefix + 'roots'] = np.asarray(forest['roots'], dtype=np.int32)
            payload[prefix + 'feature_idx'] = np.asarray(forest['feature_idx'], dtype=np.int32)
            payload[prefix + 'threshold'] = np.asarray(forest['threshold'], dtype=np.float64)
            payload[prefix + 'left'] = np.asarray(forest['left'], dtype=np.int32)
            payload[prefix + 'right'] = np.asarray(forest['right'], dtype=np.int32)
            payload[prefix + 'value'] = np.asarray(forest['value'], dtype=np.float64)
        np.savez_compressed(path, **payload)

    @classmethod
    def load(cls, path: str | Path) -> BoostingModel:
        with np.load(path, allow_pickle=False) as data:
            if str(data['model_type']) != 'numpy_boosted_trees':
                raise ValueError(f'Unexpected model_type: {data["model_type"]}')
            feature_version = str(data['feature_version'])
            if feature_version not in FEATURE_SETS:
                raise ValueError(f'Unknown saved feature_version: {feature_version}')
            expected_features = list(FEATURE_SETS[feature_version])
            if (
                data['feature_names'].tolist() != expected_features
                or data['target_fields'].tolist() != list(TARGET_FIELDS)
            ):
                raise ValueError('Model feature/target schema mismatch')
            backend = str(data['backend']) if 'backend' in data else 'hist_gbm'
            forests_list = []
            for t_idx in range(2):
                prefix = f't{t_idx}_'
                forests_list.append(
                    {
                        'base_score': float(data[prefix + 'base_score']),
                        'max_depth': int(data[prefix + 'max_depth']),
                        'roots': data[prefix + 'roots'].astype(np.int32).copy(),
                        'feature_idx': data[prefix + 'feature_idx'].astype(np.int32).copy(),
                        'threshold': data[prefix + 'threshold'].astype(np.float64).copy(),
                        'left': data[prefix + 'left'].astype(np.int32).copy(),
                        'right': data[prefix + 'right'].astype(np.int32).copy(),
                        'value': data[prefix + 'value'].astype(np.float64).copy(),
                    }
                )
        return cls(
            feature_version=feature_version,
            forests=(forests_list[0], forests_list[1]),
            backend=backend,
        )

    def summary(self) -> dict[str, Any]:
        return {
            'backend': self.backend,
            'feature_version': self.feature_version,
            'n_features': len(self.feature_names),
            'targets': {
                TARGET_FIELDS[i]: {
                    'n_trees': int(len(self.forests[i]['roots'])),
                    'n_nodes': int(len(self.forests[i]['value'])),
                    'max_depth': int(self.forests[i]['max_depth']),
                    'base_score': float(self.forests[i]['base_score']),
                }
                for i in range(2)
            },
        }


class LearnedZoneBoostingPolicy:
    """Learn zone commands via boosted trees; pid_water controls AHUs, pump and switches."""

    name = 'boosting_zone'

    def __init__(
        self,
        building_meta_data: dict[str, Any],
        action_spec: Any,
        model_path: str | Path | None = None,
    ) -> None:
        from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy

        self.teacher = PIDWaterResetPolicy(building_meta_data, action_spec)
        self.model = BoostingModel.load(
            model_path or Path(__file__).with_name('zone_boosting.npz')
        )
        self.encoder = ZoneBoostingFeatureEncoder(
            building_meta_data, feature_version=self.model.feature_version
        )
        self.prediction_steps = 0
        self.fallback_steps = 0

    def get_action(self, obs: Any) -> dict[str, np.ndarray]:
        baseline = self.teacher.get_action(obs)
        try:
            features = self.encoder.transform(np.asarray(obs, dtype=np.float64)[None, :])[0]
            prediction = self.model.predict(features)
        except (ValueError, FloatingPointError):
            self.fallback_steps += 1
            return baseline
        continuous = np.asarray(baseline['continuous_action'], dtype=np.float32).copy()
        continuous[self.encoder.action_indices] = prediction.astype(np.float32)
        self.prediction_steps += 1
        return {
            'continuous_action': np.clip(continuous, -1.0, 1.0),
            'discrete_action': np.asarray(baseline['discrete_action'], dtype=np.int32).copy(),
        }


# === Training & Compilation Helpers (stripped from standalone submission notebook) ===


def _compile_sklearn_hgb_forest(estimator: Any, n_features: int) -> dict[str, Any]:
    """Compile a fitted ``HistGradientBoostingRegressor`` into flat NumPy arrays."""
    base_score = float(np.asarray(estimator._baseline_prediction, dtype=np.float64).ravel()[0])
    roots: list[int] = []
    feat_parts: list[np.ndarray] = []
    thresh_parts: list[np.ndarray] = []
    left_parts: list[np.ndarray] = []
    right_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []
    offset = 0
    max_depth = 0

    for iteration_predictors in estimator._predictors:
        predictor = iteration_predictors[0]
        nodes = predictor.nodes
        n_nodes = len(nodes)
        roots.append(offset)
        is_leaf = nodes['is_leaf'].astype(bool)

        local_ids = np.arange(n_nodes, dtype=np.int32)
        global_ids = local_ids + offset
        feat = np.where(is_leaf, 0, nodes['feature_idx'].astype(np.int32))
        thresh = np.where(is_leaf, 0.0, nodes['num_threshold'].astype(np.float64))
        left = np.where(is_leaf, global_ids, nodes['left'].astype(np.int32) + offset)
        right = np.where(is_leaf, global_ids, nodes['right'].astype(np.int32) + offset)
        val = np.where(is_leaf, nodes['value'].astype(np.float64), 0.0)

        if 'depth' in nodes.dtype.names and n_nodes > 0:
            tree_depth = int(nodes['depth'].max())
        else:
            # Compute depth via BFS if the field is absent in a future sklearn build.
            depths = np.zeros(n_nodes, dtype=np.int32)
            stack = [0]
            while stack:
                u = stack.pop()
                if not is_leaf[u]:
                    l_child = int(nodes['left'][u])
                    r_child = int(nodes['right'][u])
                    depths[l_child] = depths[u] + 1
                    depths[r_child] = depths[u] + 1
                    stack.append(l_child)
                    stack.append(r_child)
            tree_depth = int(depths.max()) if n_nodes > 0 else 0
        if tree_depth > max_depth:
            max_depth = tree_depth

        if n_nodes > 0 and (feat.min() < 0 or feat.max() >= n_features):
            raise ValueError('Compiled sklearn HGB feature index out of bounds')

        feat_parts.append(feat)
        thresh_parts.append(thresh)
        left_parts.append(left)
        right_parts.append(right)
        val_parts.append(val)
        offset += n_nodes

    if offset == 0:
        return {
            'base_score': base_score,
            'max_depth': 0,
            'roots': np.empty(0, dtype=np.int32),
            'feature_idx': np.empty(0, dtype=np.int32),
            'threshold': np.empty(0, dtype=np.float64),
            'left': np.empty(0, dtype=np.int32),
            'right': np.empty(0, dtype=np.int32),
            'value': np.empty(0, dtype=np.float64),
        }
    return {
        'base_score': base_score,
        'max_depth': max_depth,
        'roots': np.asarray(roots, dtype=np.int32),
        'feature_idx': np.concatenate(feat_parts),
        'threshold': np.concatenate(thresh_parts),
        'left': np.concatenate(left_parts),
        'right': np.concatenate(right_parts),
        'value': np.concatenate(val_parts),
    }


def _compile_lightgbm_forest(estimator: Any, n_features: int) -> dict[str, Any]:
    """Compile a fitted ``LGBMRegressor`` into flat NumPy arrays via ``dump_model()``."""
    dump = estimator.booster_.dump_model()
    tree_infos = dump.get('tree_info', [])
    roots: list[int] = []
    feat_list: list[int] = []
    thresh_list: list[float] = []
    left_list: list[int] = []
    right_list: list[int] = []
    val_list: list[float] = []
    max_depth = 0

    def _add_node(node: dict[str, Any], depth: int) -> int:
        nonlocal max_depth
        if depth > max_depth:
            max_depth = depth
        idx = len(val_list)
        feat_list.append(0)
        thresh_list.append(0.0)
        left_list.append(idx)
        right_list.append(idx)
        val_list.append(0.0)
        if 'leaf_value' in node:
            val_list[idx] = float(node['leaf_value'])
            return idx
        decision = node.get('decision_type', '<=')
        if decision != '<=':
            raise ValueError(f'Unsupported LightGBM split decision_type: {decision}')
        f_idx = int(node['split_feature'])
        if not 0 <= f_idx < n_features:
            raise ValueError(f'LightGBM split_feature out of bounds: {f_idx}')
        feat_list[idx] = f_idx
        thresh_list[idx] = float(node['threshold'])
        left_list[idx] = _add_node(node['left_child'], depth + 1)
        right_list[idx] = _add_node(node['right_child'], depth + 1)
        return idx

    for info in tree_infos:
        roots.append(_add_node(info['tree_structure'], 0))

    return {
        'base_score': 0.0,
        'max_depth': max_depth,
        'roots': np.asarray(roots, dtype=np.int32),
        'feature_idx': np.asarray(feat_list, dtype=np.int32),
        'threshold': np.asarray(thresh_list, dtype=np.float64),
        'left': np.asarray(left_list, dtype=np.int32),
        'right': np.asarray(right_list, dtype=np.int32),
        'value': np.asarray(val_list, dtype=np.float64),
    }


def _feature_split_counts(forest: dict[str, Any], feature_names: tuple[str, ...]) -> dict[str, int]:
    """Count internal split occurrences per feature for quick interpretability."""
    n_nodes = len(forest['value'])
    if n_nodes == 0:
        return {name: 0 for name in feature_names}
    ids = np.arange(n_nodes, dtype=np.int32)
    is_internal = (forest['left'] != ids) | (forest['right'] != ids)
    counts = np.bincount(forest['feature_idx'][is_internal], minlength=len(feature_names))
    return {name: int(counts[i]) for i, name in enumerate(feature_names)}


def fit_boosting_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    *,
    feature_version: str = 'zone-v1',
    backend: str = 'hist_gbm',
    max_iter: int = 200,
    learning_rate: float = 0.05,
    max_leaf_nodes: int = 31,
    max_depth: int | None = 8,
    min_samples_leaf: int = 100,
    l2_regularization: float = 1.0,
    max_bins: int = 255,
    random_state: int = 42,
    check_x: np.ndarray | None = None,
) -> tuple[BoostingModel, dict[str, Any]]:
    """Train two single-output boosted tree regressors and compile to pure NumPy."""
    if feature_version not in FEATURE_SETS:
        raise ValueError(f'Unknown feature_version: {feature_version}')
    feature_names = FEATURE_SETS[feature_version]
    x_arr = np.asarray(x_train, dtype=np.float32)
    y_arr = np.asarray(y_train, dtype=np.float32)
    if x_arr.ndim != 2 or x_arr.shape[1] != len(feature_names) or y_arr.shape != (len(x_arr), 2) or len(x_arr) == 0:
        raise ValueError('Invalid fit array shapes')
    if not np.isfinite(x_arr).all() or not np.isfinite(y_arr).all() or np.any(np.abs(y_arr) > 1.0):
        raise ValueError('Invalid fit values')

    estimators = []
    forests = []
    if backend == 'hist_gbm':
        from sklearn.ensemble import HistGradientBoostingRegressor

        for t_idx in range(2):
            est = HistGradientBoostingRegressor(
                loss='squared_error',
                learning_rate=learning_rate,
                max_iter=max_iter,
                max_leaf_nodes=max_leaf_nodes,
                max_depth=max_depth,
                min_samples_leaf=min_samples_leaf,
                l2_regularization=l2_regularization,
                max_bins=max_bins,
                early_stopping=False,
                random_state=random_state + t_idx,
            )
            est.fit(x_arr, y_arr[:, t_idx])
            estimators.append(est)
            forests.append(_compile_sklearn_hgb_forest(est, len(feature_names)))
    elif backend == 'lightgbm':
        import lightgbm as lgb

        for t_idx in range(2):
            est = lgb.LGBMRegressor(
                objective='regression',
                n_estimators=max_iter,
                learning_rate=learning_rate,
                num_leaves=max_leaf_nodes,
                max_depth=-1 if max_depth is None else max_depth,
                min_child_samples=min_samples_leaf,
                reg_lambda=l2_regularization,
                max_bin=max_bins,
                random_state=random_state + t_idx,
                n_jobs=-1,
                verbose=-1,
            )
            est.fit(x_arr, y_arr[:, t_idx])
            estimators.append(est)
            forests.append(_compile_lightgbm_forest(est, len(feature_names)))
    else:
        raise ValueError(f'Unsupported backend {backend!r}; choose "hist_gbm" or "lightgbm"')

    model = BoostingModel(
        feature_version=feature_version,
        forests=(forests[0], forests[1]),
        backend=backend,
    )

    # Verify compiled pure-NumPy traversal reproduces the exact trained regressor outputs.
    probe = x_arr[: min(2048, len(x_arr))] if check_x is None else np.asarray(check_x[: min(2048, len(check_x))], dtype=np.float32)
    ref_pred = np.column_stack([np.clip(est.predict(probe), -1.0, 1.0) for est in estimators])
    compiled_pred = model.predict(probe.astype(np.float64))
    max_abs_diff = float(np.max(np.abs(compiled_pred - ref_pred)))
    if not np.allclose(compiled_pred, ref_pred, rtol=1e-4, atol=1e-4):
        raise RuntimeError(
            f'Compiled NumPy forest diverged from {backend} predictor (max_abs_diff={max_abs_diff:.6g})'
        )

    info = {
        **model.summary(),
        'compiled_max_abs_diff': max_abs_diff,
        'split_counts': {
            TARGET_FIELDS[i]: _feature_split_counts(forests[i], feature_names) for i in range(2)
        },
    }
    return model, info
