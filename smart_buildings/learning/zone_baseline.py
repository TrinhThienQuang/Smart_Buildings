"""NumPy-only zone features/Ridge and a pid_water + learned-zone controller.

Embedded verbatim in notebook03 and exported as learned_zone_policy.py.
No simulator imports until the policy is instantiated.
"""
from pathlib import Path
import numpy as np

TARGET_FIELDS = ('supply_air_damper_percentage_command', 'reheat_valve_percentage_command')
FEATURE_VERSION = 'zone-v1'
FEATURE_NAMES = (
    'zone_temperature_c', 'heating_setpoint_c', 'cooling_setpoint_c',
    'below_heating_k', 'above_cooling_k', 'damper_position_signal',
    'reheat_position_signal', 'airflow_setpoint', 'outdoor_temperature_c',
    'supply_temperature_c', 'ahu_run_signal', 'comfort_now', 'comfort_soon',
    'occupancy_signal', 'hod_sin', 'hod_cos', 'dow_sin', 'dow_cos',
)


class ZoneFeatureEncoder:
    """Map names/metadata to (time, zone, feature), without building/zone IDs."""
    def __init__(self, metadata):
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
        self.normalizers = metadata['observation_normalization_metadata']
        for field in ('zone_air_temperature_sensor', 'outside_air_temperature_sensor',
                      'supply_air_temperature_sensor'):
            norm = self.normalizers.get(field, {})
            if not np.isfinite(norm.get('sample_mean', np.nan)) or not np.isfinite(norm.get('sample_std', np.nan)) or norm.get('sample_std', 0) <= 0:
                raise ValueError(f'Missing/invalid temperature normalizer: {field}')

    def _native(self, values, field):
        norm = self.normalizers.get(field)
        return values if norm is None else values * norm['sample_std'] + norm['sample_mean']

    def transform(self, observations):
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
        global_values = np.broadcast_to(obs[:, None, self.global_columns],
                                        (len(obs), len(self.zones), len(self.global_columns)))
        return np.concatenate((np.stack((temp-273.15, low-273.15, high-273.15,
            np.maximum(low-temp, 0), np.maximum(temp-high, 0), z[:, :, 3], z[:, :, 4],
            z[:, :, 5], outside-273.15, supply-273.15, a[:, :, 2]), axis=-1), global_values), axis=-1)


class RidgeModel:
    """Fit-only standardization, two outputs and portable numeric persistence."""
    @classmethod
    def fit(cls, x, y, alpha=1.0):
        x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != len(FEATURE_NAMES) or y.shape != (len(x), 2) or len(x) == 0:
            raise ValueError('Invalid fit array shapes')
        if not np.isfinite(x).all() or not np.isfinite(y).all() or np.any(np.abs(y) > 1) or not np.isfinite(alpha) or alpha <= 0:
            raise ValueError('Invalid fit values/alpha')
        model = cls()
        model.x_mean = x.mean(axis=0)
        model.x_scale = x.std(axis=0)
        model.x_scale[model.x_scale < 1e-8] = 1.
        model.y_mean = y.mean(axis=0)
        model.alpha = float(alpha)
        scaled = (x - model.x_mean) / model.x_scale
        gram = scaled.T @ scaled + alpha * np.eye(x.shape[1])
        model.coef = np.linalg.solve(gram, scaled.T @ (y - model.y_mean))
        return model

    def predict(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != len(FEATURE_NAMES) or not np.isfinite(x).all():
            raise ValueError('Invalid prediction features')
        prediction = (x - self.x_mean) / self.x_scale @ self.coef + self.y_mean
        if not np.isfinite(prediction).all():
            raise ValueError('Nonfinite model prediction')
        return np.clip(prediction, -1., 1.)

    def save(self, path):
        np.savez_compressed(path, feature_version=np.array(FEATURE_VERSION),
                            feature_names=np.array(FEATURE_NAMES), target_fields=np.array(TARGET_FIELDS),
                            x_mean=self.x_mean, x_scale=self.x_scale, y_mean=self.y_mean,
                            coef=self.coef, alpha=np.array(self.alpha))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            if str(data['feature_version']) != FEATURE_VERSION or data['feature_names'].tolist() != list(FEATURE_NAMES) or data['target_fields'].tolist() != list(TARGET_FIELDS):
                raise ValueError('Model feature/target schema mismatch')
            shapes = {'x_mean': (len(FEATURE_NAMES),), 'x_scale': (len(FEATURE_NAMES),),
                      'y_mean': (2,), 'coef': (len(FEATURE_NAMES), 2), 'alpha': ()}
            model = cls()
            for key, shape in shapes.items():
                value = data[key]
                if value.shape != shape or value.dtype.kind not in 'fiu' or not np.isfinite(value).all():
                    raise ValueError(f'Invalid model parameter: {key}')
                setattr(model, key, value.astype(np.float64).copy())
        if np.any(model.x_scale <= 0) or model.alpha <= 0:
            raise ValueError('Invalid model scale/alpha')
        return model


class LearnedZonePolicy:
    """Learn zone commands; pid_water still controls AHUs, pump and all switches."""
    name = 'ridge_zone'

    def __init__(self, building_meta_data, action_spec, model_path=None):
        from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy
        self.teacher = PIDWaterResetPolicy(building_meta_data, action_spec)
        self.encoder = ZoneFeatureEncoder(building_meta_data)
        self.model = RidgeModel.load(model_path or Path(__file__).with_name('zone_ridge.npz'))
        self.prediction_steps = 0
        self.fallback_steps = 0

    def get_action(self, obs):
        baseline = self.teacher.get_action(obs)
        try:
            features = self.encoder.transform(np.asarray(obs)[None, :])[0]
            prediction = self.model.predict(features)
        except (ValueError, FloatingPointError):
            self.fallback_steps += 1
            return baseline
        continuous = np.asarray(baseline['continuous_action'], dtype=np.float32).copy()
        continuous[self.encoder.action_indices] = prediction.astype(np.float32)
        self.prediction_steps += 1
        return {'continuous_action': continuous,
                'discrete_action': np.asarray(baseline['discrete_action'], dtype=np.int32).copy()}
