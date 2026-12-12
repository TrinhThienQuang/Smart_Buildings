"""Frozen V78 monthly train stage using the existing official simulation helper.

Preparation and preflight are read-only against the repository. The run entry
requires verified prescreen completion and writes only new V78/train artifacts.
"""
import os
for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[variable] = '1'

import datetime
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path('/home/sora/Downloads/Smart_Buildings')
CONTROL = Path(__file__).resolve().parent
V78 = ROOT / 'experiments/evidence/v78-startup-cooling-guard-20261211'
V63 = ROOT / 'experiments/evidence/v63-layout-panel-20261211'
OUTPUT = V78 / 'train'
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT), str(V78)]
import qualify_layout_panel as qualification
from assess_predictive_trials import read, sha, episode, compare_inputs, assert_reward_reconstruction

spec = importlib.util.spec_from_file_location('frozen_v78_train_harness', V78 / 'harness.py')
harness = importlib.util.module_from_spec(spec)
spec.loader.exec_module(harness)
P = read(ROOT / 'experiments/evidence/v32-joint-without-pressure-20261210/protocol.json')
KEYS = qualification.KEYS
STEPS = 8640


def atomic_json(path, value):
    assert not path.exists()
    temporary = path.with_suffix('.partial.json')
    with temporary.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')
    temporary.replace(path)


def canonical(index):
    building, weather = P['pairs'][index]
    references = {}
    for name, relative in P['reference_roots'].items():
        folder = ROOT / relative / f'full-{building}-{weather}'
        summary = read(folder / 'summary.json')
        verified = episode(folder, summary['options'], STEPS)
        references[name] = (folder, verified)
    metadata = references['v22'][1][1]
    assert metadata['building'] == building and metadata['weather'] == weather
    assert metadata['seed'] == 42
    assert metadata['config'] == read(ROOT / 'configs/frozen_adaptive_champion.json')
    v63_receipt = V63 / f'full-{weather}.json'
    receipt = read(v63_receipt)
    source = ROOT / receipt['source']
    assert receipt['pair'] == [building, weather] and receipt['steps'] == STEPS
    assert sha(source) == receipt['source_hash']
    tape = qualification.raw(source, STEPS)
    assert len(tape[0]) == STEPS + 1 and all(len(part) == STEPS for part in tape[1:])
    assert float(-tape[3][:, 0].mean()) == receipt['score']
    for folder, verified in references.values():
        compare_inputs(metadata, tape[0], folder)
        assert verified[1]['meta'] == metadata['meta']
    scenario = ROOT / 'smart_buildings/training_scenarios' / building / weather / 'config.gin'
    assert metadata['sources'][str(scenario.relative_to(ROOT))] == sha(scenario)
    return metadata, references, receipt, source, tape


def prepare():
    assert not (CONTROL / 'train-protocol.json').exists()
    harness.sources()
    bindings = {str(path): digest for path, digest in
                ((Path(key), value) for key, value in read(V78 / 'manifest.json').items())}
    for path in (Path(__file__), ROOT / 'scripts/qualify_layout_panel.py',
                 ROOT / 'scripts/assess_predictive_trials.py', V78 / 'manifest.json',
                 V63 / 'manifest.json'):
        bindings[str(path)] = sha(path)
    for key, digest in read(V63 / 'manifest.json').items():
        assert sha(ROOT / key) == digest
    for index, (building, weather) in enumerate(P['pairs']):
        metadata, references, receipt, source, tape = canonical(index)
        for folder, verified in references.values():
            for name in ('metadata.json', 'summary.json', 'trajectory.npz'):
                bindings[str(folder / name)] = sha(folder / name)
            for relative, digest in verified[1]['sources'].items():
                assert sha(ROOT / relative) == digest
                bindings[str(ROOT / relative)] = digest
        for path in (V63 / f'full-{weather}.json', source):
            bindings[str(path)] = sha(path)
    protocol = dict(stage='V78 frozen full-month train', steps=STEPS, seed=42,
                    pairs=P['pairs'], gate=P['gate'],
                    declared_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    prerequisite='Verify the two frozen V78 prescreen receipts, raw score reconstruction and their exact gate before any train execution. No V63 screen-panel prerequisite.',
                    reuse='Fresh V78 guard full8640 command replay on each bound V63 raw tape. Reuse only if every serialized command equals. Otherwise simulate fullmonth from reset using unchanged qualification.simulate.',
                    simulation='The helper module policy factory validates actual participant metadata against canonical metadata and delegates to frozen V78 harness.build. The original helper source is unchanged.',
                    verification='Official reward capture, exact ownhistory command replay, perstep reward reconstruction, full exogenous input equality, canonical physical/source/config/asset bindings, and all V32 fulltrain gates.',
                    outputs=str(OUTPUT), notebook_or_kaggle_action=False)
    atomic_json(CONTROL / 'train-protocol.json', protocol)
    bindings[str(CONTROL / 'train-protocol.json')] = sha(CONTROL / 'train-protocol.json')
    atomic_json(CONTROL / 'train-manifest.json', bindings)
    validate_sources()
    print('Prepared V78 monthly train source bindings', len(bindings), flush=True)


def validate_sources():
    for file, digest in read(CONTROL / 'train-manifest.json').items():
        assert sha(Path(file)) == digest, file
    harness.sources()
    protocol = read(CONTROL / 'train-protocol.json')
    assert protocol['pairs'] == P['pairs'] and protocol['gate'] == P['gate']
    assert protocol['steps'] == STEPS and protocol['seed'] == 42


def prescreen():
    validate_sources()
    panel = read(V78 / 'prescreen-panel.json')
    rows = []
    for index, (building, weather) in enumerate(harness.PAIRS):
        row = read(V78 / f'prescreen-{weather}.json')
        assert row['pair'] == [building, weather] and row['steps'] == STEPS
        assert row['source_manifest_sha256'] == sha(V78 / 'manifest.json')
        assert row['exact_replayed_commands'] == STEPS and row['exogenous_observations_exact']
        raw = Path(row['raw'])
        assert raw == V78 / f'prescreen-{weather}.npz'
        assert sha(raw) == row['raw_sha256']
        metadata, v22, v60 = harness.reference_tapes(index)
        with np.load(raw, allow_pickle=False) as data:
            reward, obs = data['reward'], data['observations']
            assert len(reward) == STEPS and len(obs) == STEPS + 1
        weights = np.array([metadata['weights'][name] for name in
                            ('productivity_weight', 'energy_cost_weight', 'carbon_emission_weight')])
        weights /= weights.sum()
        assert_reward_reconstruction(reward, weights)
        assert row['score'] == float(-reward[:, 0].mean())
        np.testing.assert_allclose(row['components'], reward[:, 1:].mean(0) * weights,
                                   rtol=1e-12, atol=1e-15)
        assert row['comparisons']['v22']['score'] == float(-v22[1][:, 0].mean())
        assert row['comparisons']['v60']['score'] == float(-v60[3][:, 0].mean())
        compare_inputs(metadata, obs, harness.references(index)[0])
        rows.append(row)
    baseline = np.array([row['comparisons']['v60']['score'] for row in rows])
    candidate = np.array([row['score'] for row in rows])
    gain = float(1 - candidate.sum() / baseline.sum())
    assert panel['rows'] == rows and panel['pooled_gain_vs_v60'] == gain
    assert panel['each_pair_improves'] and (candidate < baseline).all()
    assert panel['passes'] and gain >= .005
    return {str(V78 / 'prescreen-panel.json'): sha(V78 / 'prescreen-panel.json'),
            **{str(V78 / f'prescreen-{weather}.json'): sha(V78 / f'prescreen-{weather}.json')
               for _, weather in harness.PAIRS},
            **{str(V78 / f'prescreen-{weather}.npz'): sha(V78 / f'prescreen-{weather}.npz')
               for _, weather in harness.PAIRS}}


def run(index):
    gate_bindings = prescreen()
    metadata, references, previous, previous_source, tape = canonical(index)
    building, weather = P['pairs'][index]
    assert shutil.disk_usage(ROOT).free > 8 * 2**30
    OUTPUT.mkdir(exist_ok=True)
    destination = OUTPUT / f'full-{weather}.json'
    assert not destination.exists()
    # An exclusive lock prevents duplicate physical workers for the same pair.
    # A crash leaves the lock for explicit root inspection before retry.
    lock = OUTPUT / f'full-{weather}.running.json'
    with lock.open('x') as stream:
        json.dump(dict(pid=os.getpid(), pair=[building, weather], stage='fulltrain'), stream)
    matched = qualification.parity(harness.build(metadata['meta'], metadata['config']), tape)
    source = previous_source
    method = 'exact V63 full command replay reuse'
    if matched is not None:
        def checked_policy(facing, config, action_spec=None):
            serialized = json.loads(json.dumps(facing, default=harness.json_metadata))
            assert serialized == metadata['meta']
            assert config == metadata['config']
            return harness.build(facing, config, action_spec)
        qualification.policy = checked_policy
        method = 'official full feedback'
        tape = qualification.simulate(building, weather, STEPS, metadata, None,
                                      references['v22'][1][2])
        assert qualification.parity(harness.build(metadata['meta'], metadata['config']), tape) is None
        source = OUTPUT / f'full-{weather}.npz'
        assert not source.exists()
        temporary = source.with_suffix('.partial.npz')
        assert not temporary.exists()
        np.savez_compressed(temporary, **dict(zip(KEYS, tape)))
        temporary.replace(source)
    obs, actions, discrete, reward = tape
    assert obs.shape == references['v22'][1][2].shape
    assert actions.dtype == np.float32 and discrete.dtype == np.int32
    assert len(actions) == len(discrete) == len(reward) == STEPS
    assert np.isfinite(obs).all() and np.isfinite(actions).all() and np.isfinite(reward).all()
    assert (abs(actions) <= 1).all() and np.isin(discrete, [0, 1]).all()
    weights = np.array([metadata['weights'][name] for name in
                        ('productivity_weight', 'energy_cost_weight', 'carbon_emission_weight')])
    weights /= weights.sum()
    assert_reward_reconstruction(reward, weights)
    comparisons = {name: compare_inputs(metadata, obs, folder)
                   for name, (folder, verified) in references.items()}
    validate_sources()
    for file, digest in gate_bindings.items():
        assert sha(Path(file)) == digest
    row = dict(pair=[building, weather], steps=STEPS, method=method,
               source=str(source), source_hash=sha(source), score=float(-reward[:, 0].mean()),
               components=(reward[:, 1:].mean(0) * weights).tolist(), references=comparisons,
               first_nonmatching_v63_step=matched, exact_replayed_commands=STEPS,
               config_sha256=sha(ROOT / 'smart_buildings/training_scenarios' / building / weather / 'config.gin'),
               train_manifest_sha256=sha(CONTROL / 'train-manifest.json'),
               canonical_metadata_sha256=sha(references['v22'][0] / 'metadata.json'),
               prescreen_bindings=gate_bindings, official_full_episode=True,
               previous_v63_source=str(previous_source), previous_v63_sha256=previous['source_hash'])
    atomic_json(destination, row)
    lock.unlink()
    print(weather, method, row['score'], flush=True)


def adjudicate(rows):
    primary = np.array([row['references']['v22'][0] for row in rows])
    aligned = np.array([row['references']['aligned'][0] for row in rows])
    candidate = np.array([row['score'] for row in rows])
    delta = candidate - primary
    gain = float(1 - candidate.sum() / primary.sum())
    loo = max(float(np.delete(delta, index).mean()) for index in range(len(rows)))
    wins = int((delta < 0).sum())
    gate = P['gate']
    passed = bool(gain >= gate['minimum_mean_score_reduction']
                  and wins >= gate['minimum_pair_wins']
                  and loo <= gate['worst_leave_one_out_mean_delta_max']
                  and (candidate / primary - 1).max() <= gate['maximum_pair_relative_regression']
                  and (candidate / aligned - 1).max() <= gate['maximum_pair_relative_regression_vs_aligned'])
    return dict(rows=rows, mean_gain=gain, mean_score=float(candidate.mean()),
                mean_v22=float(primary.mean()), pair_gains=(1 - candidate / primary).tolist(),
                comfort_delta_vs_v22=[row['components'][0] - row['references']['v22'][1] for row in rows],
                wins=wins, worst_loo_delta=loo, cold_share=float(primary[0] / primary.sum()),
                passes=passed, scope='Reused local full-month train, Public target unverified')


def report():
    prescreen()
    rows = []
    for index, pair in enumerate(P['pairs']):
        row = read(OUTPUT / f'full-{pair[1]}.json')
        assert row['pair'] == pair and row['steps'] == STEPS
        assert row['train_manifest_sha256'] == sha(CONTROL / 'train-manifest.json')
        source = Path(row['source'])
        assert sha(source) == row['source_hash']
        tape = qualification.raw(source, STEPS)
        assert row['score'] == float(-tape[3][:, 0].mean())
        metadata, references, previous, previous_source, previous_tape = canonical(index)
        weights = np.array([metadata['weights'][name] for name in
                            ('productivity_weight', 'energy_cost_weight', 'carbon_emission_weight')])
        weights /= weights.sum()
        assert_reward_reconstruction(tape[3], weights)
        np.testing.assert_allclose(row['components'], tape[3][:, 1:].mean(0) * weights,
                                   rtol=1e-12, atol=1e-15)
        for name, (folder, verified) in references.items():
            np.testing.assert_array_equal(row['references'][name], compare_inputs(metadata, tape[0], folder))
        rows.append(row)
    destination = OUTPUT / 'full-panel.json'
    assert not destination.exists()
    atomic_json(destination, adjudicate(rows))
    print('V78 fulltrain', read(destination)['mean_gain'], read(destination)['passes'], flush=True)


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'prepare':
        prepare()
    elif mode == 'check':
        validate_sources()
        print('Prepared source bindings valid. No physical environment created.', flush=True)
    elif mode == 'run':
        index = int(sys.argv[2])
        assert 0 <= index < len(P['pairs'])
        run(index)
    elif mode == 'report':
        report()
    else:
        raise ValueError(mode)
