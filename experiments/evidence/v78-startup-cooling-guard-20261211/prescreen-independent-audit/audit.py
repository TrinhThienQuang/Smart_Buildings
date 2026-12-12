"""Independent bounded audit of both completed V78 official prescreen tapes."""
import datetime
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path('/home/sora/Downloads/Smart_Buildings')
D = ROOT / 'experiments/evidence/v78-startup-cooling-guard-20261211'
OUT = Path('/tmp/v78-prescreen-independent-audit')
sys.path[:0] = [str(D), str(ROOT), str(ROOT / 'scripts')]
import harness


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path, steps, metadata):
    with np.load(path, allow_pickle=False) as data:
        assert set(data.files) == {'observations', 'actions', 'discrete', 'reward'}
        tape = [data[key] for key in ('observations', 'actions', 'discrete', 'reward')]
    observations, actions, discrete, reward = tape
    assert observations.shape == (steps + 1, len(metadata['observation_field_names']))
    assert actions.shape == (steps, metadata['n_continuous_action'])
    assert discrete.shape == (steps, metadata['n_discrete_action'])
    assert reward.shape == (steps, 4)
    assert observations.dtype == actions.dtype == np.float32
    assert discrete.dtype == np.int32 and reward.dtype == np.float64
    assert all(np.isfinite(values).all() for values in tape)
    assert (abs(actions) <= 1).all() and np.isin(discrete, [0, 1]).all()
    return tape


def reward_check(reward, weights):
    serialized = reward.astype(np.float32)
    np.testing.assert_array_equal(serialized.astype(np.float64), reward)
    spacing = abs(np.spacing(serialized).astype(float))
    expected = reward[:, 1:] @ weights
    bound = .5 * (spacing[:, 0] + spacing[:, 1:] @ abs(weights))
    bound += 8 * np.finfo(float).eps * (abs(expected) + abs(reward[:, 0]))
    error = abs(expected + reward[:, 0])
    assert (error <= bound).all()
    return dict(max_error=float(error.max()), max_bound=float(bound.max()))


def phase_and_vacancy(observations, controller):
    mode = observations[:-1, controller.comfort_now_idx] > .5
    count = (observations[:, controller.occupancy_index] * controller.occupancy_std
             + controller.occupancy_mean)
    sessions = np.zeros(len(mode), int)
    vacant = np.zeros(len(mode), bool)
    consecutive = 0
    phase = 0
    prior = False
    for tick, comfortable in enumerate(mode):
        phase = phase + 1 if comfortable and prior else int(comfortable)
        prior = comfortable
        consecutive = consecutive + 1 if comfortable and abs(count[tick]) < 1e-8 else 0
        sessions[tick] = phase
        vacant[tick] = consecutive >= controller.vacancy_grace_steps
    return mode, count, sessions, vacant


manifest = read(D / 'manifest.json')
for path, digest in manifest.items():
    assert sha(Path(path)) == digest, path
assert read(D / 'protocol.json')['status'] == 'frozen_before_physical_rollout'
protocol = read(D / 'protocol.json')
panel = read(D / 'prescreen-panel.json')
expected_rows = [read(D / f'prescreen-{weather}.json') for _, weather in harness.PAIRS]
assert panel['rows'] == expected_rows
rows = []
for index, recorded in enumerate(expected_rows):
    building, weather = harness.PAIRS[index]
    assert recorded['pair'] == [building, weather] and recorded['steps'] == 8640
    assert recorded['exact_replayed_commands'] == 8640
    assert recorded['source_manifest_sha256'] == sha(D / 'manifest.json')
    raw = Path(recorded['raw'])
    assert sha(raw) == recorded['raw_sha256']
    baseline = ROOT / 'results/vacancy-thermal-20261208' / f'full-{building}-{weather}'
    metadata = read(baseline / 'metadata.json')
    summary = read(baseline / 'summary.json')
    assert sha(baseline / 'metadata.json') == summary['metadata_sha256']
    assert sha(baseline / 'trajectory.npz') == summary['trajectory_sha256']
    v60_receipt_path = ROOT / 'experiments/evidence/v65-layout-transfer-20261211' / f'dev-{weather}-candidate.json'
    v60_receipt = read(v60_receipt_path)
    v60_raw = v60_receipt_path.with_suffix('.npz')
    assert sha(v60_raw) == v60_receipt['sha256']
    assert v60_receipt['baseline_sha256'] == summary['trajectory_sha256']
    scenario = ROOT / 'smart_buildings/training_scenarios' / building / weather / 'config.gin'
    assert sha(scenario) == recorded['config_sha256'] == v60_receipt['config_sha256']
    tape = load(raw, 8640, metadata['meta'])
    v22 = load(baseline / 'trajectory.npz', 8640, metadata['meta'])
    v60 = load(v60_raw, 8640, metadata['meta'])
    observations, actions, discrete, reward = tape
    names = metadata['meta']['observation_field_names']
    exogenous = [i for i, name in enumerate(names) if name.startswith(('hod_', 'dow_'))
                 or name in ('comfort_mode_now', 'comfort_mode_soon', 'num_occupants')
                 or 'outside_air_temperature' in name]
    for reference in (v22, v60):
        np.testing.assert_array_equal(observations[:, exogenous], reference[0][:, exogenous])
        np.testing.assert_array_equal(observations[0], reference[0][0])
    weights = np.array([metadata['weights'][key] for key in
                        ('productivity_weight', 'energy_cost_weight', 'carbon_emission_weight')])
    weights /= weights.sum()
    rounding = {key: reward_check(values[3], weights)
                for key, values in (('v78', tape), ('v60', v60), ('v22', v22))}
    score = float(-reward[:, 0].mean())
    components = reward[:, 1:].mean(0) * weights
    assert score == recorded['score']
    np.testing.assert_array_equal(components, recorded['components'])
    comparisons = {}
    for key, reference in (('v22', v22), ('v60', v60)):
        base_score = float(-reference[3][:, 0].mean())
        comparison = recorded['comparisons'][key]
        assert base_score == comparison['score']
        assert 1 - score / base_score == comparison['gain']
        np.testing.assert_array_equal(components - reference[3][:, 1:].mean(0) * weights,
                                      comparison['component_deltas'])
        comparisons[key] = comparison
    controller = harness.build(metadata['meta'], metadata['config'])
    mode, count, phase, vacant = phase_and_vacancy(observations, controller)
    lo_indices = [zone['lo_idx'] for zone in controller.zones]
    hi_indices = [zone['hi_idx'] for zone in controller.zones]
    raw_lower = observations[:-1, lo_indices]
    raw_upper = observations[:-1, hi_indices]
    valid_bounds = np.isfinite(raw_lower) & np.isfinite(raw_upper) & (raw_upper > raw_lower)
    expected_activation = vacant & (phase >= 1) & (phase <= 12)
    assert recorded['guard_calls'] == np.flatnonzero(expected_activation).tolist()
    expected_zone_calls = int(valid_bounds[expected_activation].sum())
    assert recorded['guard_zone_calls'] == expected_zone_calls
    # The frozen parent returns the occupied-offset vacant upper band here.
    # Confirm the fixed cap is stricter on every valid expected activation.
    parent_upper = (float(controller.eco_temp_window[1]) + raw_upper
                    - float(controller.comfort_temp_window[1]) + controller.cooling_setback_k)
    guarded_upper = raw_upper + .1 - controller.comfort_margin
    assert (guarded_upper[expected_activation] < parent_upper[expected_activation]).all()
    future_positive = np.r_[count[2:] > 1e-8, False]
    previously_bad = vacant & (count[:-1] <= 1e-8) & future_positive
    prior_delta = (v60[3][:, 1:] - v22[3][:, 1:]) * weights
    intervention_delta = (reward[:, 1:] - v60[3][:, 1:]) * weights
    selected_calls = np.flatnonzero(previously_bad)
    assert len(selected_calls) == 8
    temperature = observations[:, controller.t_indices].astype(float) * controller._zone_std + controller._zone_mean
    old_temperature = v60[0][:, controller.t_indices].astype(float) * controller._zone_std + controller._zone_mean
    old_lo = v60[0][:, lo_indices]
    old_hi = v60[0][:, hi_indices]
    lower = observations[:, lo_indices]
    upper = observations[:, hi_indices]
    new_cold = np.maximum(lower - temperature, 0.)
    old_cold = np.maximum(old_lo - old_temperature, 0.)
    new_hot = np.maximum(temperature - upper, 0.)
    old_hot = np.maximum(old_temperature - old_hi, 0.)
    call_rows = []
    for tick in selected_calls:
        sample = tick + 1
        worst = int(np.argmax(old_hot[sample]))
        call_rows.append(dict(step=int(tick), session_step=int(phase[tick]),
                              current_count=float(count[tick]), next_sensor_count=float(count[tick + 1]),
                              two_calls_later_count=float(count[tick + 2]),
                              v60_weighted_comfort=float(v60[3][tick, 1] * weights[0]),
                              v78_weighted_comfort=float(reward[tick, 1] * weights[0]),
                              component_delta_vs_v60=intervention_delta[tick].tolist(),
                              v60_ahus_running=int(v60[2][tick, [c['run_discrete_idx'] for c in controller.ahu_controllers]].sum()),
                              v78_ahus_running=int(discrete[tick, [c['run_discrete_idx'] for c in controller.ahu_controllers]].sum()),
                              mean_hot_deficit_v60=float(old_hot[sample].mean()),
                              mean_hot_deficit_v78=float(new_hot[sample].mean()),
                              maximum_hot_deficit_v60=float(old_hot[sample].max()),
                              maximum_hot_deficit_v78=float(new_hot[sample].max()),
                              prior_worst_room=controller.zones[worst]['vav_id'],
                              prior_worst_room_temp_v60=float(old_temperature[sample, worst]),
                              prior_worst_room_temp_v78=float(temperature[sample, worst]),
                              prior_worst_room_upper=float(upper[sample, worst])))
    # Participant-band cold excursions are diagnostics. Per-room true occupancy
    # and official per-room productivity attribution are absent from public tape.
    cold_increment = new_cold - old_cold
    occupied_samples = observations[:, controller.comfort_now_idx] > .5
    cold_diagnostic = dict(
        scope='All participant sensor rows. Threshold0.05K suppresses floating-point noise. This is not an official comfort gate or per-room occupancy cost.',
        new_cold_crossing_room_samples_over_005K=int(((new_cold > .05) & (old_cold <= .05)).sum()),
        additional_cold_deficit_room_samples_over_005K=int((cold_increment > .05).sum()),
        occupied_additional_cold_room_samples_over_005K=int((cold_increment[occupied_samples] > .05).sum()),
        maximum_additional_cold_deficit=float(cold_increment.max()),
        total_cold_deficit_sum_v60=float(old_cold.sum()),
        total_cold_deficit_sum_v78=float(new_cold.sum()))
    bad_totals = dict(
        calls=len(selected_calls),
        old_v60_minus_v22_component_contribution=(prior_delta[previously_bad].sum(0) / 8640).tolist(),
        v78_minus_v60_component_contribution=(intervention_delta[previously_bad].sum(0) / 8640).tolist(),
        v78_minus_v22_component_contribution=(((reward[previously_bad, 1:] - v22[3][previously_bad, 1:]) * weights).sum(0) / 8640).tolist(),
        rows=call_rows)
    rows.append(dict(pair=[building, weather], steps=8640, score=score,
                     components=components.tolist(), comparisons=comparisons,
                     raw_sha256=sha(raw), v60_raw_sha256=sha(v60_raw),
                     v22_raw_sha256=sha(baseline / 'trajectory.npz'),
                     receipt_sha256=sha(D / f'prescreen-{weather}.json'),
                     metadata_sha256=sha(baseline / 'metadata.json'),
                     exogenous_fields=len(exogenous), all_exogenous_rows_exact=True,
                     initial_observation_exact=True, reward_rounding=rounding,
                     guard_calls=recorded['guard_calls'], guard_zone_calls=expected_zone_calls,
                     activation_counter_independently_rebuilt=True,
                     prior_bad_arrival_window=bad_totals, cold_diagnostic=cold_diagnostic))
base = np.array([row['comparisons']['v60']['score'] for row in rows])
candidate = np.array([row['score'] for row in rows])
gain = float(1 - candidate.sum() / base.sum())
passes = bool((candidate < base).all() and gain >= .005)
assert gain == panel['pooled_gain_vs_v60'] and bool((candidate < base).all()) == panel['each_pair_improves']
assert passes == panel['passes']
for path, digest in manifest.items():
    assert sha(Path(path)) == digest, path
report = dict(timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
              integrity_passes=True, prescreen_passes=passes,
              pooled_gain_vs_v60=gain, each_pair_improves=bool((candidate < base).all()),
              source_binding_count=len(manifest), source_manifest_sha256=sha(D / 'manifest.json'),
              panel_sha256=sha(D / 'prescreen-panel.json'), script_sha256=sha(Path(__file__)),
              scope='Independent read-only paired official raw feedback audit. Full policy replay was completed by source-bound runner and inspected, not repeated here. Actual interventions improve total official reward on these two reused diagnostic cases. Broader train/stress/development and Kaggle claims require separate evidence.',
              rows=rows)
(OUT / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
print('Independent V78 prescreen', gain, passes, len(manifest), flush=True)
for row in rows:
    print(row['pair'], row['prior_bad_arrival_window']['v78_minus_v60_component_contribution'],
          row['cold_diagnostic'], flush=True)
