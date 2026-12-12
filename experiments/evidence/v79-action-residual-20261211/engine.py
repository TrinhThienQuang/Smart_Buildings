"""Causal candidate-action features for the next delayed room-temperature report."""
from collections import deque
import numpy as np
from smart_buildings.learning.thermal_load_policy import ThermalLoadPolicy
from smart_buildings.learning.layout_recovery_policy import room_layout, room_labels

BASE_FEATURES = [
    'now_minus_reported', 'free_minus_now', 'reported_change_1', 'reported_change_6',
    'reported_change_24', 'outside_minus_reported', 'matured_next_residual',
    'previous_matured_next_residual', 'matured_residual_mean_6', 'theta_inertia',
    'theta_gain', 'theta_drift', 'previous_coil_kw', 'previous_air_kw',
    'matured_net_heat_kw', 'ahu_mean_reported_minus_own',
    'adjacent_reported_minus_own', 'adjacent_change_minus_own', 'log_room_pixels',
    'perimeter_per_pixel', 'exterior_fraction', 'log_aspect_ratio', 'relative_area',
    'exposure_weather_gap', 'aggregate_occupants_per_room', 'reported_minus_295',
    'water_minus_330',
]
ACTION_FEATURES = [
    'candidate_predicted_change', 'candidate_conductance_kw_per_k',
    'candidate_supply_gap', 'candidate_coil_kw', 'candidate_air_kw',
    'coil_change_from_previous', 'air_change_from_previous',
    'net_heat_change_from_matured', 'adjacent_candidate_coil_kw',
    'adjacent_candidate_air_kw', 'ahu_mean_candidate_coil_kw',
    'ahu_mean_candidate_air_kw', 'candidate_coil_per_relative_area',
    'candidate_air_per_relative_area', 'candidate_gain_times_net_heat',
]
FEATURES = BASE_FEATURES + ACTION_FEATURES


def public_adjacency(metadata, names):
    raster = np.asarray(metadata['zone_map'])
    labels = room_labels(raster == 0)
    order = np.array([int(name[4:]) for name in names])
    count = len(order)
    contacts = np.zeros((count+1, count+1))
    for walls, room in ((raster, labels), (raster.T, labels.T)):
        left, right = room[:, :-2], room[:, 2:]
        boundary = ((walls[:, 1:-1] == 1) & (left > 0) & (right > 0) & (left != right))
        np.add.at(contacts, (left[boundary], right[boundary]), 1)
        np.add.at(contacts, (right[boundary], left[boundary]), 1)
    matrix = contacts[np.ix_(order, order)]
    empty = matrix.sum(1) == 0
    matrix[empty, empty] = 1
    return matrix / matrix.sum(1)[:, None]


class FeatureEngine:
    def __init__(self, metadata, config):
        self.policy = ThermalLoadPolicy(metadata, None, config)
        self.names = [zone['vav_id'] for zone in self.policy.zones]
        layout = room_layout(metadata, self.names)
        if layout is None:
            raise ValueError('Public room layout unavailable')
        self.shape, self.relative_area = layout
        self.graph = public_adjacency(metadata, self.names)
        self.reported_history = deque(maxlen=25)
        self.raw_predictions = deque(maxlen=2)
        self.matured_errors = deque(maxlen=6)
        self.previous_matured_error = np.zeros(len(self.names))
        self.steps = 0
        self.context = None
        fields = self.policy._name_to_idx
        self.count_index = fields.get('num_occupants')
        norm = metadata['observation_normalization_metadata'].get('num_occupants', {})
        self.count_mean = float(norm.get('sample_mean', 0))
        self.count_std = float(norm.get('sample_std', 1))

    def group_mean(self, values):
        output = np.zeros_like(values)
        for group in self.policy.groups:
            output[group] = values[group].mean()
        return output

    def prepare(self, observation):
        p = self.policy
        obs = np.asarray(observation, dtype=float).copy()
        if not np.isfinite(obs).all():
            raise ValueError('Nonfinite participant observation')
        temperature = obs[p.t_indices] * p._zone_std + p._zone_mean
        matured = (temperature - self.raw_predictions[0]
                   if len(self.raw_predictions) == 2 else np.zeros(len(self.names)))
        previous_error = self.previous_matured_error.copy()
        self.matured_errors.append(matured.copy())
        self.previous_matured_error = matured.copy()
        now, free = p._update(temperature)
        old_coil = np.zeros(len(self.names))
        old_air = np.zeros(len(self.names))
        if p.history:
            previous_command, previous_obs = p.history[-1]
            old_g, old_supply, old_coil_w = p._physical(previous_command, previous_obs, temperature)
            old_coil = old_coil_w / 1000
            old_air = old_g * (old_supply-now) / 1000
        matured_heat = (np.zeros(len(self.names)) if p.previous_q is None else p.previous_q/1000)
        self.reported_history.append(temperature.copy())
        history = list(self.reported_history)
        changes = [temperature-history[max(0, len(history)-1-lag)] for lag in (1,6,24)]
        outdoor = np.full(len(self.names), obs[p.ahu_controllers[0]['oat_idx']])
        count = (obs[self.count_index]*self.count_std+self.count_mean
                 if self.count_index is not None else 0.)
        water = obs[p.tw_idx] if p.tw_idx is not None else 310.
        columns = [now-temperature, free-now, *changes, outdoor-temperature,
                   matured, previous_error, np.mean(self.matured_errors, axis=0),
                   p.theta[:,0], p.theta[:,1], p.theta[:,2], old_coil, old_air,
                   matured_heat, self.group_mean(temperature)-temperature,
                   self.graph@temperature-temperature,
                   self.graph@changes[0]-changes[0],
                   *self.shape.T, self.relative_area,
                   self.shape[:,2]*(outdoor-temperature),
                   np.full(len(self.names), count/len(self.names)), temperature-295.,
                   np.full(len(self.names), water-330.)]
        base = np.column_stack(columns)
        assert base.shape == (len(self.names), len(BASE_FEATURES))
        self.context = dict(obs=obs, now=now, free=free, base=base,
                            previous_coil=old_coil, previous_air=old_air,
                            matured_heat=matured_heat)

    def candidate(self, command):
        c, p = self.context, self.policy
        g, supply, coil = p._physical(command, c['obs'], c['now'])
        b = p.theta[:,1]/1000
        predicted = (c['free']+b*(coil+g*supply))/(1+b*g)
        coil_kw, air_kw = coil/1000, g*(supply-predicted)/1000
        action = np.column_stack((
            predicted-c['now'], g/1000, np.where(g>0, supply-c['now'], 0.),
            coil_kw, air_kw, coil_kw-c['previous_coil'], air_kw-c['previous_air'],
            coil_kw+air_kw-c['matured_heat'], self.graph@coil_kw, self.graph@air_kw,
            self.group_mean(coil_kw), self.group_mean(air_kw),
            coil_kw/self.relative_area, air_kw/self.relative_area,
            p.theta[:,1]*(coil_kw+air_kw),
        ))
        features = np.column_stack((c['base'], action)).astype(np.float32)
        assert features.shape == (len(self.names), len(FEATURES))
        assert np.isfinite(features).all() and np.isfinite(predicted).all()
        return features, predicted.copy()

    def commit(self, command, raw_prediction):
        self.policy.history.append(({key:value.copy() for key,value in command.items()},
                                    self.context['obs'].copy()))
        self.raw_predictions.append(raw_prediction.copy())
        self.steps += 1
        self.context = None

    def step(self, observation, command):
        self.prepare(observation)
        features, prediction = self.candidate(command)
        self.commit(command, prediction)
        return features, prediction
