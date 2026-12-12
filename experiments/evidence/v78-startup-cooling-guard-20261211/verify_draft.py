"""Guard behavior and full disabled parity, using existing histories only."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path('/home/sora/Downloads/Smart_Buildings')
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / 'tests')]
from startup_cooling_guard_policy import StartupCoolingGuardPolicy
from smart_buildings.learning.layout_recovery_policy import LayoutRecoveryPolicy
from test_adaptive_plant_policy import _make_meta, _make_obs


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make(metadata, config=None, model=None, enabled=True, options=None):
    return StartupCoolingGuardPolicy(
        metadata, None, config,
        recovery_model=model or {'init': 0., 'trees': []},
        startup_cooling_guard=enabled, **(options or {})
    )


def small_checks():
    metadata = _make_meta()
    metadata['observation_field_names'].append('num_occupants')
    options = dict(setback_k=15, cooling_setback_k=15, comfort_margin=.1,
                   vacancy_grace_steps=3, pressure_frontier=False)
    candidate = make(metadata, options=options)
    obs = np.r_[_make_obs(comfort_now=1, comfort_soon=1, lo=294., hi=297.), 0.]
    original = obs.copy()
    for tick in range(1, 31):
        before = candidate.startup_guard_zone_calls
        candidate.get_action(obs)
        assert candidate.startup_session_steps == tick
        changed = candidate.startup_guard_zone_calls - before
        assert bool(changed) == (3 <= tick <= 12)
    assert candidate.observed_vacant
    np.testing.assert_array_equal(obs, original)

    candidate.reset()
    assert candidate.startup_session_steps == 0
    assert candidate.startup_previous_comfort is False
    assert candidate.startup_guard_zone_calls == 0
    off = np.r_[_make_obs(comfort_now=0, comfort_soon=0, lo=289., hi=298.), 0.]
    candidate.get_action(off)
    assert candidate.startup_session_steps == 0
    commands = []
    for _ in range(4):
        commands.append(candidate.get_action(obs))
    candidate.reset()
    candidate.get_action(off)
    for expected in commands:
        actual = candidate.get_action(obs)
        for key in expected:
            np.testing.assert_array_equal(actual[key], expected[key])

    # Check only this wrapper's operation with identical parent state. Direct
    # band calls exercise absent/invalid bounds without full-policy NaN inputs.
    candidate.startup_session_steps = 3
    candidate.observed_vacant = True
    zone = candidate.zones[0]
    valid = obs.copy()
    valid[zone['lo_idx']], valid[zone['hi_idx']] = 294.7, 297.7
    expected = LayoutRecoveryPolicy._zone_sensor_band(candidate, valid, zone, 280., 315.)
    actual = candidate._zone_sensor_band(valid, zone, 280., 315.)
    assert actual[0] == expected[0]
    assert actual[1] == min(expected[1], float(valid[zone['hi_idx']]) + .1 - candidate.comfort_margin)
    assert abs((actual[1] - .1) - (float(valid[zone['hi_idx']]) - candidate.comfort_margin)) < 1e-12
    for key in ('lo_idx', 'hi_idx'):
        missing = dict(zone, **{key: None})
        expected = LayoutRecoveryPolicy._zone_sensor_band(candidate, valid, missing, 280., 315.)
        assert candidate._zone_sensor_band(valid, missing, 280., 315.) == expected
    for lower, upper in ((294., float('nan')), (float('nan'), 297.), (298., 297.), (297., 297.)):
        invalid = valid.copy()
        invalid[zone['lo_idx']], invalid[zone['hi_idx']] = lower, upper
        expected = LayoutRecoveryPolicy._zone_sensor_band(candidate, invalid, zone, 280., 315.)
        np.testing.assert_array_equal(candidate._zone_sensor_band(invalid, zone, 280., 315.), expected)
    for session, vacant in ((0, True), (13, True), (3, False)):
        candidate.startup_session_steps, candidate.observed_vacant = session, vacant
        expected = LayoutRecoveryPolicy._zone_sensor_band(candidate, valid, zone, 280., 315.)
        assert candidate._zone_sensor_band(valid, zone, 280., 315.) == expected

    # Missing occupancy metadata keeps the parent's unavailable-count behavior.
    missing_count = _make_meta()
    parent = LayoutRecoveryPolicy(missing_count, None, recovery_model={'init': 0., 'trees': []}, **options)
    guarded = make(missing_count, options=options)
    for _ in range(15):
        current = _make_obs(comfort_now=1, comfort_soon=1)
        expected, actual = parent.get_action(current), guarded.get_action(current)
        for key in expected:
            np.testing.assert_array_equal(actual[key], expected[key])
    assert guarded.startup_guard_zone_calls == 0
    return dict(first_twelve_only=True, stops_on_empty_holiday=True,
                initial_true_counts_as_session=True, false_to_true_counts_as_session=True,
                reset_exact=True, lower_preserved=True, per_zone_offset_preserved=True,
                missing_invalid_bounds_skip_guard=True, missing_count_parent_exact=True)


def future_poison_check():
    metadata = _make_meta()
    metadata['observation_field_names'].append('num_occupants')
    options = dict(setback_k=15, cooling_setback_k=15, comfort_margin=.1,
                   vacancy_grace_steps=3, pressure_frontier=False)
    prefix = np.stack([np.r_[_make_obs(comfort_now=1, comfort_soon=1), 0.] for _ in range(12)])
    future = np.stack([np.r_[_make_obs(comfort_now=1, comfort_soon=1), 1.] for _ in range(8)])
    original = np.concatenate((prefix, future))
    poisoned = original.copy()
    poisoned[12:] = -1234.
    controllers = [make(metadata, options=options), make(metadata, options=options)]
    # Each normal entry point receives only its own current row. Poisoning
    # future observations cannot affect commands already produced on the prefix.
    for tick in range(12):
        expected = controllers[0].get_action(original[tick])
        actual = controllers[1].get_action(poisoned[tick])
        for key in expected:
            np.testing.assert_array_equal(actual[key], expected[key])
    return dict(prefix_commands_exact=12, poisoned_future_rows=8,
                scope='Normal-entry causal prefix check. Future arrays are harness-owned and never passed to the policy.')


def history_checks():
    frozen_model = ROOT / 'experiments/evidence/v60-layout-load-recovery-20261211/model.json'
    options = read(ROOT / 'experiments/evidence/v32-joint-without-pressure-20261210/protocol.json')['options']
    rows = []
    for weather in ('denver_5', 'singapore_6'):
        folder = ROOT / 'results/vacancy-thermal-20261208' / f'full-building_train_7-{weather}'
        metadata = read(folder / 'metadata.json')
        receipt_path = ROOT / 'experiments/evidence/v65-layout-transfer-20261211' / f'dev-{weather}-candidate.json'
        receipt = read(receipt_path)
        path = receipt_path.with_suffix('.npz')
        assert sha(path) == receipt['sha256']
        with np.load(path, allow_pickle=False) as data:
            observations, actions, discrete = [data[key] for key in ('observations', 'actions', 'discrete')]
        disabled = make(metadata['meta'], metadata['config'], read(frozen_model), False, options)
        enabled = make(metadata['meta'], metadata['config'], read(frozen_model), True, options)
        changed_calls = []
        active_calls = []
        phase = 0
        previous = False
        for tick in range(8640):
            current = observations[tick].copy()
            comfortable = bool(current[enabled.comfort_now_idx] > .5)
            phase = phase + 1 if comfortable and previous else int(comfortable)
            previous = comfortable
            actual = disabled.get_action(current)
            np.testing.assert_array_equal(actual['continuous_action'], actions[tick])
            np.testing.assert_array_equal(actual['discrete_action'], discrete[tick])
            before = enabled.startup_guard_zone_calls
            guarded = enabled.get_action(current)
            assert enabled.startup_session_steps == phase
            if enabled.startup_guard_zone_calls > before:
                assert 1 <= phase <= 12 and enabled.observed_vacant
                active_calls.append(tick)
            assert np.isfinite(guarded['continuous_action']).all()
            assert (abs(guarded['continuous_action']) <= 1).all()
            assert np.isin(guarded['discrete_action'], [0, 1]).all()
            if any(not np.array_equal(guarded[key], actual[key]) for key in actual):
                changed_calls.append(tick)
            np.testing.assert_array_equal(current, observations[tick])
            if (tick + 1) % 2880 == 0:
                print(weather, 'draft history checks', tick + 1, flush=True)
        rows.append(dict(pair=receipt['pair'],steps=8640,source_sha256=sha(path),
                         disabled_exact_commands=8640,enabled_guard_calls=active_calls,
                         enabled_guard_zone_calls=enabled.startup_guard_zone_calls,
                         enabled_same_telemetry_changed_calls=changed_calls,
                         enabled_valid_commands=True,enabled_activation_scope=True))
    return rows


if __name__ == '__main__':
    initial_sources = {name: sha(HERE / name) for name in ('startup_cooling_guard_policy.py', 'verify_draft.py')}
    for path in (ROOT / 'tests/test_adaptive_plant_policy.py', ROOT / 'experiments/evidence/v60-layout-load-recovery-20261211/model.json', ROOT / 'experiments/evidence/v32-joint-without-pressure-20261210/protocol.json'):
        initial_sources[str(path)] = sha(path)
    checks = small_checks()
    future = future_poison_check()
    histories = history_checks()
    for name, digest in initial_sources.items():
        assert sha(Path(name) if Path(name).is_absolute() else HERE / name) == digest
    result = dict(passes=True,scope='No physical simulation. Disabled exact replay and enabled same-telemetry scope/validity diagnostics only.',
                  small_checks=checks, future_poison_check=future, histories=histories,
                  source_hashes=initial_sources)
    (HERE / 'draft_verification.json').write_text(json.dumps(result, indent=2) + '\n')
    print('Draft checks passed', flush=True)
