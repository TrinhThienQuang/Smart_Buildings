"""Freeze and evaluate V78 with paired official full-month feedback."""
import os
for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[variable] = '1'

import datetime
import importlib.metadata
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path('/home/sora/Downloads/Smart_Buildings')
D = Path(__file__).resolve().parent
sys.path[:0] = [str(D), str(ROOT), str(ROOT / 'scripts')]
from assess_predictive_trials import read, write, sha, episode, assert_reward_reconstruction
from startup_cooling_guard_policy import StartupCoolingGuardPolicy

OPTIONS_PATH = ROOT / 'experiments/evidence/v32-joint-without-pressure-20261210/protocol.json'
MODEL_PATH = ROOT / 'experiments/evidence/v60-layout-load-recovery-20261211/model.json'
V65 = ROOT / 'experiments/evidence/v65-layout-transfer-20261211'
KEYS = ('observations', 'actions', 'discrete', 'reward')
PAIRS = (('building_train_7', 'denver_5'), ('building_train_7', 'singapore_6'))


def json_metadata(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, set):
        return sorted(value)
    return str(value)


def references(index):
    building, weather = PAIRS[index]
    v22 = ROOT / 'results/vacancy-thermal-20261208' / f'full-{building}-{weather}'
    receipt = V65 / f'dev-{weather}-candidate.json'
    return v22, receipt, receipt.with_suffix('.npz')


def sources():
    manifest = read(D / 'manifest.json')
    for path, digest in manifest.items():
        assert sha(Path(path)) == digest, path
    return manifest


def build(metadata, config, action_spec=None):
    return StartupCoolingGuardPolicy(
        metadata, action_spec, config, recovery_model=read(MODEL_PATH),
        **read(OPTIONS_PATH)['options']
    )


def freeze():
    assert not (D / 'protocol.json').exists()
    smoke = read(D / 'metadata_smoke.json')
    assert smoke['passes'] and smoke['physical_rollout_steps'] == 0
    assert smoke['harness_sha256'] == sha(Path(__file__))
    checks = read(D / 'draft_verification.json')
    assert checks['passes'] and len(checks['histories']) == 2
    assert all(row['disabled_exact_commands'] == 8640 for row in checks['histories'])
    for path, digest in checks['source_hashes'].items():
        assert sha(Path(path) if Path(path).is_absolute() else D / path) == digest
    draft = read(D / 'protocol.draft.json')
    assert draft['status'] == 'draft_for_root_review_before_freeze_or_physical_rollout'
    protocol = dict(draft)
    protocol['status'] = 'frozen_before_physical_rollout'
    protocol['declared_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    write(D / 'protocol.json', protocol)
    bindings = {}
    for relative, digest in read(V65 / 'manifest.json').items():
        path = ROOT / relative
        assert sha(path) == digest
        bindings[str(path)] = digest
    paths = [Path(__file__), D / 'startup_cooling_guard_policy.py', D / 'verify_draft.py',
             D / 'protocol.draft.json', D / 'protocol.json', D / 'draft_verification.json',
             D / 'metadata_smoke.json',
             MODEL_PATH, OPTIONS_PATH, ROOT / 'configs/frozen_adaptive_champion.json',
             ROOT / 'scripts/assess_predictive_trials.py',
             ROOT / 'tests/test_adaptive_plant_policy.py']
    for index in range(2):
        baseline, receipt_path, raw = references(index)
        summary = read(baseline / 'summary.json')
        metadata = read(baseline / 'metadata.json')
        assert sha(baseline / 'metadata.json') == summary['metadata_sha256']
        assert sha(baseline / 'trajectory.npz') == summary['trajectory_sha256']
        receipt = read(receipt_path)
        assert sha(raw) == receipt['sha256']
        check = checks['histories'][index]
        assert check['pair'] == list(PAIRS[index]) and check['source_sha256'] == receipt['sha256']
        for relative, digest in metadata['sources'].items():
            path = ROOT / relative
            assert sha(path) == digest
            bindings[str(path)] = digest
        paths.extend([baseline / 'metadata.json', baseline / 'summary.json',
                      baseline / 'trajectory.npz', receipt_path, raw])
    for path in paths:
        bindings[str(path)] = sha(path)
    write(D / 'manifest.json', bindings)
    sources()
    print('Frozen V78 source bindings', len(bindings), flush=True)


def reference_tapes(index):
    baseline, receipt_path, raw = references(index)
    summary = read(baseline / 'summary.json')
    summary, metadata, observations, rewards = episode(baseline, summary['options'], 8640)
    receipt = read(receipt_path)
    assert sha(raw) == receipt['sha256']
    assert receipt['pair'] == list(PAIRS[index]) and receipt['steps'] == 8640
    assert receipt['baseline_sha256'] == summary['trajectory_sha256']
    with np.load(raw, allow_pickle=False) as data:
        v60 = [data[key] for key in KEYS]
    assert float(-v60[3][:, 0].mean()) == receipt['score']
    return metadata, (observations, rewards), v60


def replay(metadata, config, tape):
    controller = build(metadata, config)
    active_calls = []
    for tick, expected in enumerate(zip(tape[1], tape[2])):
        before = controller.startup_guard_zone_calls
        action = controller.get_action(tape[0][tick])
        np.testing.assert_array_equal(action['continuous_action'], expected[0])
        np.testing.assert_array_equal(action['discrete_action'], expected[1])
        if controller.startup_guard_zone_calls > before:
            assert 1 <= controller.startup_session_steps <= 12 and controller.observed_vacant
            active_calls.append(tick)
    return controller.startup_guard_zone_calls, active_calls


def run(index):
    sources()
    protocol = read(D / 'protocol.json')
    assert protocol['status'] == 'frozen_before_physical_rollout'
    assert protocol['prescreen']['pairs'] == [list(pair) for pair in PAIRS]
    assert read(D / 'draft_verification.json')['passes']
    metadata, v22, v60 = reference_tapes(index)
    assert metadata['python'] == sys.version
    for package, version in metadata['packages'].items():
        assert importlib.metadata.version(package) == version
    building, weather = PAIRS[index]
    output = D / f'prescreen-{weather}.json'
    assert not output.exists()
    assert shutil.disk_usage(ROOT).free > 8 * 2**30
    os.chdir(ROOT)
    from smart_buildings.evaluate import load_hybrid_environment, create_building_meta_data, validate_action
    scenario = ROOT / 'smart_buildings/training_scenarios' / building / weather / 'config.gin'
    random.seed(42)
    np.random.seed(42)
    environment = load_hybrid_environment(scenario)
    environment.metrics_path = None
    facing = create_building_meta_data(environment, scenario.parent)
    assert json.loads(json.dumps(facing, default=json_metadata)) == metadata['meta']
    controller = build(facing, metadata['config'], environment.action_spec())
    current, _ = environment.reset(seed=42)
    np.testing.assert_array_equal(current, v22[0][0])
    np.testing.assert_array_equal(current, v60[0][0])
    names = facing['observation_field_names']
    exogenous = [i for i, name in enumerate(names) if name.startswith(('hod_', 'dow_'))
                 or name in ('comfort_mode_now', 'comfort_mode_soon', 'num_occupants')
                 or 'outside_air_temperature' in name]
    observations, actions, discrete, rewards = [current.copy()], [], [], []
    official = environment.reward_function.compute_reward
    def capture(info):
        response = official(info)
        rewards.append([response.agent_reward_value, -response.normalized_productivity_regret,
                        response.normalized_energy_cost, response.normalized_carbon_emission])
        return response
    environment.reward_function.compute_reward = capture
    for tick in range(8640):
        action = controller.get_action(current)
        continuous, switches = action['continuous_action'], action['discrete_action']
        assert np.isfinite(continuous).all() and (abs(continuous) <= 1).all()
        assert np.isin(switches, [0, 1]).all()
        current, reward, terminated, truncated, _ = environment.step(
            validate_action(action, environment.action_spec()))
        assert not terminated and not truncated and reward == rewards[-1][0]
        np.testing.assert_array_equal(current[exogenous], v22[0][tick + 1, exogenous])
        np.testing.assert_array_equal(current[exogenous], v60[0][tick + 1, exogenous])
        observations.append(current.copy())
        actions.append(continuous.copy())
        discrete.append(switches.copy())
        if (tick + 1) % 576 == 0:
            print('V78', weather, tick + 1, flush=True)
    tape = [np.asarray(values) for values in (observations, actions, discrete, rewards)]
    assert tape[0].shape == v60[0].shape and tape[1].dtype == np.float32
    assert tape[2].dtype == np.int32 and tape[3].shape == (8640, 4)
    weights = np.array([metadata['weights'][name] for name in
                        ('productivity_weight', 'energy_cost_weight', 'carbon_emission_weight')])
    weights /= weights.sum()
    for reward_tape in (tape[3], v22[1], v60[3]):
        assert_reward_reconstruction(reward_tape, weights)
    changed_zones, changed_calls = replay(facing, metadata['config'], tape)
    assert changed_zones == controller.startup_guard_zone_calls
    sources()
    raw = output.with_suffix('.npz')
    temporary = output.with_suffix('.partial.npz')
    np.savez_compressed(temporary, **dict(zip(KEYS, tape)))
    temporary.replace(raw)
    score = float(-tape[3][:, 0].mean())
    components = tape[3][:, 1:].mean(0) * weights
    comparisons = {}
    for name, reward_tape in (('v22', v22[1]), ('v60', v60[3])):
        base_score = float(-reward_tape[:, 0].mean())
        comparisons[name] = dict(score=base_score, gain=1 - score / base_score,
                                 component_deltas=(components - reward_tape[:, 1:].mean(0) * weights).tolist())
    result = dict(pair=[building, weather], steps=8640, score=score,
                  components=components.tolist(), comparisons=comparisons,
                  raw_sha256=sha(raw), config_sha256=sha(scenario),
                  source_manifest_sha256=sha(D / 'manifest.json'),
                  exact_replayed_commands=8640, guard_zone_calls=changed_zones,
                  guard_calls=changed_calls, exogenous_observations_exact=True,
                  raw=str(raw), method='official full feedback with full own-history command replay')
    write(output, result)
    print(weather, score, comparisons, flush=True)


def report():
    sources()
    rows = [read(D / f'prescreen-{weather}.json') for _, weather in PAIRS]
    for row in rows:
        assert sha(Path(row['raw'])) == row['raw_sha256']
        assert row['source_manifest_sha256'] == sha(D / 'manifest.json')
        with np.load(row['raw'], allow_pickle=False) as data:
            assert float(-data['reward'][:, 0].mean()) == row['score']
    baseline = np.array([row['comparisons']['v60']['score'] for row in rows])
    candidate = np.array([row['score'] for row in rows])
    gain = float(1 - candidate.sum() / baseline.sum())
    passed = bool((candidate < baseline).all() and gain >= .005)
    write(D / 'prescreen-panel.json', dict(rows=rows, pooled_gain_vs_v60=gain,
                                          each_pair_improves=bool((candidate < baseline).all()),
                                          passes=passed, scope='reused local diagnostics'))
    print('V78 prescreen', gain, passed, flush=True)


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'freeze':
        freeze()
    elif mode == 'run':
        run(int(sys.argv[2]))
    elif mode == 'report':
        report()
    else:
        raise ValueError(mode)
