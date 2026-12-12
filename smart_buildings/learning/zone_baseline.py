"""NumPy-only zone features/Ridge and a pid_water + learned-zone controller.

Supports `zone-v1` (18 features), `zone-v1-tanh` (20 features: bounded Lipschitz
tanh band errors), `zone-v2-linear` (23 features: thermal delta, same-AHU
context, supply-zone delta without unbounded quadratic terms), and `zone-v2`
(25 features including quadratic band errors), plus optional reward-weighted
least-squares (`sample_weight`) and Regime-Conditioned Ridge
(`none` | `heating_cooling` | `comfort` | `comfort_hc`) during training.
Embedded verbatim in notebook03/04/05/06 and exported as learned_zone_policy.py.
No simulator imports until the policy is instantiated.
"""
from pathlib import Path
import numpy as np

TARGET_FIELDS = ('supply_air_damper_percentage_command', 'reheat_valve_percentage_command')
FEATURE_VERSION = 'zone-v1'
TANH_BAND_SCALE_K = 2.0
FEATURE_NAMES_V1 = (
    'zone_temperature_c', 'heating_setpoint_c', 'cooling_setpoint_c',
    'below_heating_k', 'above_cooling_k', 'damper_position_signal',
    'reheat_position_signal', 'airflow_setpoint', 'outdoor_temperature_c',
    'supply_temperature_c', 'ahu_run_signal', 'comfort_now', 'comfort_soon',
    'occupancy_signal', 'hod_sin', 'hod_cos', 'dow_sin', 'dow_cos',
)
FEATURE_NAMES_V1_TANH = FEATURE_NAMES_V1 + (
    'below_heating_tanh',
    'above_cooling_tanh',
)
FEATURE_NAMES_V2_LINEAR = FEATURE_NAMES_V1 + (
    'zone_temp_delta_k',
    'ahu_max_below_heating_k',
    'ahu_max_above_cooling_k',
    'ahu_mean_band_error_k',
    'supply_minus_zone_k',
)
FEATURE_NAMES_V2 = FEATURE_NAMES_V1 + (
    'zone_temp_delta_k',
    'ahu_max_below_heating_k',
    'ahu_max_above_cooling_k',
    'ahu_mean_band_error_k',
    'below_heating_sq',
    'above_cooling_sq',
    'supply_minus_zone_k',
)
FEATURE_SCHEMAS = {
    'zone-v1': FEATURE_NAMES_V1,
    'zone-v1-tanh': FEATURE_NAMES_V1_TANH,
    'zone-v2-linear': FEATURE_NAMES_V2_LINEAR,
    'zone-v2': FEATURE_NAMES_V2,
}
FEATURE_NAMES = FEATURE_NAMES_V1
VALID_WEIGHT_MODES = ('none', 'exp', 'inv')
VALID_REGIME_MODES = ('none', 'heating_cooling', 'comfort', 'comfort_hc')
REGIME_NUM_EXPERTS = {
    'none': 1,
    'heating_cooling': 2,
    'comfort': 2,
    'comfort_hc': 4,
}


def compute_reward_weights(rewards, mode='none', strength=3.0, min_weight=0.05):
    """Map per-step episode rewards to positive sample weights with mean 1.0."""
    r = np.asarray(rewards, dtype=np.float64)
    if r.ndim != 1 or len(r) == 0 or not np.isfinite(r).all():
        raise ValueError('Invalid rewards array for sample weighting')
    if mode not in VALID_WEIGHT_MODES:
        raise ValueError(f'Unsupported reward weight mode: {mode!r}')
    strength, min_weight = float(strength), float(min_weight)
    if not np.isfinite(strength) or strength < 0 or not np.isfinite(min_weight) or not (0 < min_weight <= 1):
        raise ValueError('Invalid reward weight strength or min_weight')
    if mode == 'none' or strength == 0.0:
        return np.ones(len(r), dtype=np.float64)
    penalty = np.maximum(-r, 0.0)
    if mode == 'exp':
        raw = np.maximum(np.exp(-strength * penalty), min_weight)
    else:
        raw = np.maximum(1.0 / (1.0 + strength * penalty), min_weight)
    return raw / raw.mean()


class ZoneFeatureEncoder:
    """Map names/metadata to (time, zone, feature), without building/zone IDs."""
    def __init__(self, metadata, feature_version=FEATURE_VERSION):
        if feature_version not in FEATURE_SCHEMAS:
            raise ValueError(f'Unsupported feature_version: {feature_version!r}')
        self.feature_version = feature_version
        self.feature_names = FEATURE_SCHEMAS[feature_version]
        self.width = len(metadata['observation_field_names'])
        names = metadata['observation_field_names']
        if len(set(names)) != len(names):
            raise ValueError('Duplicate observation field names')
        lookup = {name: i for i, name in enumerate(names)}
        self.zones = tuple(sorted(metadata['zone_action_indices']))
        if not self.zones:
            raise ValueError('No zone action mapping')
        self.action_indices = np.array([[metadata['zone_action_indices'][z][f]
                                         for f in TARGET_FIELDS] for z in self.zones], dtype=int)
        flat = self.action_indices.ravel()
        if len(set(flat)) != len(flat) or flat.min() < 0 or flat.max() >= metadata['n_continuous_action']:
            raise ValueError('Invalid/overlapping zone action indices')
        parents = {}
        for ahu, rooms in metadata['ahu_zone_assignments'].items():
            for room in rooms:
                zone = room.replace('room_', 'VAV_')
                if zone in parents:
                    raise ValueError('Zone assigned to more than one AHU')
                parents[zone] = ahu
        try:
            self.zone_columns = np.array([[lookup[f'{z}_{field}'] for field in (
                'zone_air_temperature_sensor', 'zone_air_heating_temperature_setpoint_sensor',
                'zone_air_cooling_temperature_setpoint_sensor', *TARGET_FIELDS,
                'supply_air_flowrate_setpoint')] for z in self.zones])
            self.ahu_columns = np.array([[lookup[f'ahs_{parents[z]}_{field}'] for field in (
                'outside_air_temperature_sensor', 'supply_air_temperature_sensor',
                'supervisor_run_command')] for z in self.zones])
            self.global_columns = [lookup[f] for f in (
                'comfort_mode_now', 'comfort_mode_soon', 'num_occupants',
                'hod_sin_000', 'hod_cos_000', 'dow_sin_000', 'dow_cos_000')]
        except KeyError as error:
            raise ValueError(f'Missing zone/AHU/global sensor field: {error}') from error
        zone_pos = {z: idx for idx, z in enumerate(self.zones)}
        self.ahu_groups = tuple(
            np.array([zone_pos[z] for z in self.zones if parents[z] == ahu], dtype=int)
            for ahu in sorted({parents[z] for z in self.zones})
        )
        self.normalizers = metadata['observation_normalization_metadata']
        for field in ('zone_air_temperature_sensor', 'outside_air_temperature_sensor',
                      'supply_air_temperature_sensor'):
            norm = self.normalizers.get(field, {})
            if not np.isfinite(norm.get('sample_mean', np.nan)) or not np.isfinite(norm.get('sample_std', np.nan)) or norm.get('sample_std', 0) <= 0:
                raise ValueError(f'Missing/invalid temperature normalizer: {field}')
        self._prev_temp = None

    def reset(self):
        """Reset online episode state (previous zone temperatures for delta_T)."""
        self._prev_temp = None

    def _native(self, values, field):
        norm = self.normalizers.get(field)
        return values if norm is None else values * norm['sample_std'] + norm['sample_mean']

    def _base_arrays(self, observations):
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
        below = np.maximum(low - temp, 0.0)
        above = np.maximum(temp - high, 0.0)
        outside = self._native(a[:, :, 0], 'outside_air_temperature_sensor')
        supply = self._native(a[:, :, 1], 'supply_air_temperature_sensor')
        global_values = np.broadcast_to(obs[:, None, self.global_columns],
                                        (len(obs), len(self.zones), len(self.global_columns)))
        base = np.concatenate((np.stack((temp - 273.15, low - 273.15, high - 273.15,
            below, above, z[:, :, 3], z[:, :, 4], z[:, :, 5],
            outside - 273.15, supply - 273.15, a[:, :, 2]), axis=-1), global_values), axis=-1)
        return base, temp, below, above, supply

    def _append_v2_features(self, base, temp, below, above, supply, temp_delta):
        ahu_max_below = np.empty_like(below)
        ahu_max_above = np.empty_like(above)
        ahu_mean_err = np.empty_like(below)
        band_err = below - above
        for group in self.ahu_groups:
            ahu_max_below[:, group] = below[:, group].max(axis=1, keepdims=True)
            ahu_max_above[:, group] = above[:, group].max(axis=1, keepdims=True)
            ahu_mean_err[:, group] = band_err[:, group].mean(axis=1, keepdims=True)
        if self.feature_version == 'zone-v2-linear':
            extra = np.stack((
                temp_delta,
                ahu_max_below,
                ahu_max_above,
                ahu_mean_err,
                supply - temp,
            ), axis=-1)
        else:
            extra = np.stack((
                temp_delta,
                ahu_max_below,
                ahu_max_above,
                ahu_mean_err,
                np.square(below),
                np.square(above),
                supply - temp,
            ), axis=-1)
        return np.concatenate((base, extra), axis=-1)

    def _append_tanh_features(self, base, below, above):
        extra = np.stack((
            np.tanh(below / TANH_BAND_SCALE_K),
            np.tanh(above / TANH_BAND_SCALE_K),
        ), axis=-1)
        return np.concatenate((base, extra), axis=-1)

    def transform(self, observations):
        """Batch transform an episode sequence (T, obs_dim) -> (T, n_zones, n_features)."""
        base, temp, below, above, supply = self._base_arrays(observations)
        if self.feature_version == 'zone-v1':
            return base
        if self.feature_version == 'zone-v1-tanh':
            return self._append_tanh_features(base, below, above)
        temp_delta = np.zeros_like(temp)
        if len(temp) > 1:
            temp_delta[1:] = temp[1:] - temp[:-1]
        return self._append_v2_features(base, temp, below, above, supply, temp_delta)

    def transform_step(self, obs):
        """Stateful single-step transform (obs_dim,) -> (n_zones, n_features) for online control."""
        arr = np.asarray(obs, dtype=np.float64)
        if arr.ndim != 1:
            raise ValueError('Invalid single-step observation shape')
        base, temp, below, above, supply = self._base_arrays(arr[None, :])
        if self.feature_version == 'zone-v1':
            return base[0]
        if self.feature_version == 'zone-v1-tanh':
            return self._append_tanh_features(base, below, above)[0]
        curr_temp = temp[0]
        delta = np.zeros_like(curr_temp) if self._prev_temp is None else (curr_temp - self._prev_temp)
        out = self._append_v2_features(base, temp, below, above, supply, delta[None, :])[0]
        self._prev_temp = curr_temp.copy()
        return out


class RidgeModel:
    """Fit-only standardization, optional sample weights & regime experts, portable NPZ persistence."""
    @classmethod
    def _resolve_schema(cls, n_features, feature_version):
        if feature_version is not None:
            if feature_version not in FEATURE_SCHEMAS:
                raise ValueError(f'Unsupported feature_version: {feature_version!r}')
            names = FEATURE_SCHEMAS[feature_version]
            if n_features != len(names):
                raise ValueError(f'Expected {len(names)} features for {feature_version}, got {n_features}')
            return feature_version, names
        for ver, names in FEATURE_SCHEMAS.items():
            if n_features == len(names):
                return ver, names
        raise ValueError(f'Invalid feature count: {n_features}')

    @staticmethod
    def _fit_single(x, y, alpha, w=None):
        if w is None:
            x_mean = x.mean(axis=0)
            x_scale = x.std(axis=0)
            x_scale[x_scale < 1e-8] = 1.
            y_mean = y.mean(axis=0)
            scaled = (x - x_mean) / x_scale
            gram = scaled.T @ scaled + alpha * np.eye(x.shape[1])
            coef = np.linalg.solve(gram, scaled.T @ (y - y_mean))
        else:
            w = w / w.mean()
            x_mean = np.average(x, axis=0, weights=w)
            x_scale = np.sqrt(np.average(np.square(x - x_mean), axis=0, weights=w))
            x_scale[x_scale < 1e-8] = 1.
            y_mean = np.average(y, axis=0, weights=w)
            scaled = (x - x_mean) / x_scale
            w_scaled = scaled * w[:, None]
            gram = w_scaled.T @ scaled + alpha * np.eye(x.shape[1])
            coef = np.linalg.solve(gram, w_scaled.T @ (y - y_mean))
        return x_mean, x_scale, y_mean, coef

    @staticmethod
    def _default_regime_threshold(x, feature_names, regime_mode):
        if regime_mode == 'comfort':
            return 0.5
        # Use data-driven median OAT for heating_cooling and comfort_hc so the split
        # is affine-invariant (handles both Celsius and simulator-scaled OAT units).
        oat_col = feature_names.index('outdoor_temperature_c')
        return float(np.median(x[:, oat_col]))

    @staticmethod
    def _regime_ids(x, feature_names, regime_mode, regime_threshold):
        thr = float(regime_threshold)
        if regime_mode == 'heating_cooling':
            oat_col = feature_names.index('outdoor_temperature_c')
            return (x[:, oat_col] >= thr).astype(np.int32)
        if regime_mode == 'comfort':
            comf_col = feature_names.index('comfort_now')
            return (x[:, comf_col] >= thr).astype(np.int32)
        if regime_mode == 'comfort_hc':
            comf_col = feature_names.index('comfort_now')
            oat_col = feature_names.index('outdoor_temperature_c')
            is_comf = (x[:, comf_col] >= 0.5).astype(np.int32)
            is_warm = (x[:, oat_col] >= thr).astype(np.int32)
            return 2 * is_comf + is_warm
        raise ValueError(f'Unsupported regime_mode: {regime_mode!r}')

    @classmethod
    def fit(cls, x, y, alpha=1.0, feature_version=None, sample_weight=None,
            regime_mode='none', regime_threshold=None):
        x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
        if x.ndim != 2 or len(x) == 0:
            raise ValueError('Invalid fit array shapes')
        resolved_version, feature_names = cls._resolve_schema(x.shape[1], feature_version)
        if y.shape != (len(x), 2):
            raise ValueError('Invalid fit array shapes')
        if not np.isfinite(x).all() or not np.isfinite(y).all() or np.any(np.abs(y) > 1) or not np.isfinite(alpha) or alpha <= 0:
            raise ValueError('Invalid fit values/alpha')
        if regime_mode not in VALID_REGIME_MODES:
            raise ValueError(f'Unsupported regime_mode: {regime_mode!r}')

        w = None
        if sample_weight is not None:
            w = np.asarray(sample_weight, dtype=np.float64)
            if w.shape != (len(x),) or not np.isfinite(w).all() or np.any(w <= 0):
                raise ValueError('Invalid sample_weight array')

        model = cls()
        model.feature_version = resolved_version
        model.feature_names = feature_names
        model.alpha = float(alpha)
        model.regime_mode = regime_mode
        model.x_mean, model.x_scale, model.y_mean, model.coef = cls._fit_single(x, y, model.alpha, w)

        if regime_mode == 'none':
            model.regime_threshold = None
            model.regime_x_mean = None
            model.regime_x_scale = None
            model.regime_y_mean = None
            model.regime_coef = None
            model.regime_counts = (len(x),)
        else:
            thr = (
                cls._default_regime_threshold(x, feature_names, regime_mode)
                if regime_threshold is None
                else float(regime_threshold)
            )
            if not np.isfinite(thr):
                raise ValueError('Invalid regime_threshold')
            model.regime_threshold = thr
            n_experts = REGIME_NUM_EXPERTS[regime_mode]
            regime_ids = cls._regime_ids(x, feature_names, regime_mode, thr)
            r_xm, r_xs, r_ym, r_c, counts = [], [], [], [], []
            min_rows = max(x.shape[1], 2)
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
                    xm, xs, ym, c = cls._fit_single(x[m], y[m], model.alpha, sub_w)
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

    def predict(self, x):
        x = np.asarray(x, dtype=np.float64)
        feature_names = getattr(self, 'feature_names', FEATURE_NAMES)
        if x.ndim != 2 or x.shape[1] != len(feature_names) or not np.isfinite(x).all():
            raise ValueError('Invalid prediction features')
        mode = getattr(self, 'regime_mode', 'none')
        if mode == 'none':
            prediction = (x - self.x_mean) / self.x_scale @ self.coef + self.y_mean
        else:
            regime_ids = self._regime_ids(x, feature_names, mode, self.regime_threshold)
            prediction = np.empty((len(x), 2), dtype=np.float64)
            for r_id in range(len(self.regime_coef)):
                mask = regime_ids == r_id
                if np.any(mask):
                    prediction[mask] = (
                        (x[mask] - self.regime_x_mean[r_id]) / self.regime_x_scale[r_id]
                        @ self.regime_coef[r_id] + self.regime_y_mean[r_id]
                    )
        if not np.isfinite(prediction).all():
            raise ValueError('Nonfinite model prediction')
        return np.clip(prediction, -1., 1.)

    def save(self, path):
        ver = getattr(self, 'feature_version', FEATURE_VERSION)
        names = getattr(self, 'feature_names', FEATURE_SCHEMAS[ver])
        mode = getattr(self, 'regime_mode', 'none')
        payload = dict(
            feature_version=np.array(ver),
            feature_names=np.array(names),
            target_fields=np.array(TARGET_FIELDS),
            x_mean=self.x_mean,
            x_scale=self.x_scale,
            y_mean=self.y_mean,
            coef=self.coef,
            alpha=np.array(self.alpha),
        )
        if mode != 'none':
            payload.update(
                regime_mode=np.array(mode),
                regime_threshold=np.array(float(self.regime_threshold)),
                regime_x_mean=self.regime_x_mean,
                regime_x_scale=self.regime_x_scale,
                regime_y_mean=self.regime_y_mean,
                regime_coef=self.regime_coef,
            )
        np.savez_compressed(path, **payload)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            ver = str(data['feature_version'])
            if ver not in FEATURE_SCHEMAS:
                raise ValueError(f'Model feature/target schema mismatch: unknown version {ver!r}')
            expected_names = FEATURE_SCHEMAS[ver]
            if data['feature_names'].tolist() != list(expected_names) or data['target_fields'].tolist() != list(TARGET_FIELDS):
                raise ValueError('Model feature/target schema mismatch')
            n_feat = len(expected_names)
            shapes = {'x_mean': (n_feat,), 'x_scale': (n_feat,),
                      'y_mean': (2,), 'coef': (n_feat, 2), 'alpha': ()}
            model = cls()
            model.feature_version = ver
            model.feature_names = expected_names
            for key, shape in shapes.items():
                value = data[key]
                if value.shape != shape or value.dtype.kind not in 'fiu' or not np.isfinite(value).all():
                    raise ValueError(f'Invalid model parameter: {key}')
                setattr(model, key, value.astype(np.float64).copy())
            if 'regime_mode' in data.files:
                mode = str(data['regime_mode'])
                if mode not in VALID_REGIME_MODES:
                    raise ValueError(f'Invalid regime_mode in model: {mode!r}')
                model.regime_mode = mode
            else:
                model.regime_mode = 'none'
            if model.regime_mode == 'none':
                model.regime_threshold = None
                model.regime_x_mean = None
                model.regime_x_scale = None
                model.regime_y_mean = None
                model.regime_coef = None
            else:
                n_experts = REGIME_NUM_EXPERTS[model.regime_mode]
                r_shapes = {
                    'regime_threshold': (),
                    'regime_x_mean': (n_experts, n_feat),
                    'regime_x_scale': (n_experts, n_feat),
                    'regime_y_mean': (n_experts, 2),
                    'regime_coef': (n_experts, n_feat, 2),
                }
                for key, shape in r_shapes.items():
                    if key not in data.files:
                        raise ValueError(f'Missing regime parameter: {key}')
                    value = data[key]
                    if value.shape != shape or value.dtype.kind not in 'fiu' or not np.isfinite(value).all():
                        raise ValueError(f'Invalid model parameter: {key}')
                    setattr(model, key, float(value) if shape == () else value.astype(np.float64).copy())
                if np.any(model.regime_x_scale <= 0):
                    raise ValueError('Invalid regime model scale')
        if np.any(model.x_scale <= 0) or model.alpha <= 0:
            raise ValueError('Invalid model scale/alpha')
        return model


class LearnedZonePolicy:
    """Learn zone commands; pid_water still controls AHUs, pump and all switches."""
    name = 'ridge_zone'

    def __init__(self, building_meta_data, action_spec, model_path=None):
        from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy
        self.teacher = PIDWaterResetPolicy(building_meta_data, action_spec)
        self.model = RidgeModel.load(model_path or Path(__file__).with_name('zone_ridge.npz'))
        self.encoder = ZoneFeatureEncoder(building_meta_data, feature_version=self.model.feature_version)
        self.prediction_steps = 0
        self.fallback_steps = 0

    def reset(self):
        self.teacher.reset()
        self.encoder.reset()
        self.prediction_steps = 0
        self.fallback_steps = 0

    def get_action(self, obs):
        baseline = self.teacher.get_action(obs)
        try:
            features = self.encoder.transform_step(obs)
            prediction = self.model.predict(features)
        except (ValueError, FloatingPointError):
            self.fallback_steps += 1
            return baseline
        continuous = np.asarray(baseline['continuous_action'], dtype=np.float32).copy()
        continuous[self.encoder.action_indices] = prediction.astype(np.float32)
        self.prediction_steps += 1
        return {'continuous_action': continuous,
                'discrete_action': np.asarray(baseline['discrete_action'], dtype=np.int32).copy()}
