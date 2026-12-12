"""V78 stress and reused development stages over fixed V65 cases.

The official V65 runner and physical helper remain unchanged. Changed cases
run in isolated new directories. Exact action replay permits source reuse.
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
V65 = ROOT / 'experiments/evidence/v65-layout-transfer-20261211'
OUTPUT = V78 / 'transfer'
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT), str(V78)]
import check_layout_transfer as transfer
from assess_predictive_trials import read, sha, episode, assert_reward_reconstruction


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


harness = load_module('frozen_v78_transfer_harness', V78 / 'harness.py')
train = load_module('frozen_v78_transfer_train', V78 / 'train-control/train_runner.py')
KEYS = transfer.KEYS


def atomic_json(path, value):
    assert not path.exists()
    temporary = path.with_suffix('.partial.json')
    with temporary.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')
    temporary.replace(path)


def weights(metadata):
    result = np.array([metadata['weights'][name] for name in
                       ('productivity_weight', 'energy_cost_weight', 'carbon_emission_weight')])
    return result / result.sum()


def raw(path):
    with np.load(path, allow_pickle=False) as data:
        return [data[name] for name in KEYS]


def validate_tape(tape, steps, metadata):
    observations, actions, discrete, reward = tape
    assert len(observations) == steps + 1
    assert len(actions) == len(discrete) == len(reward) == steps
    assert actions.dtype == np.float32 and discrete.dtype == np.int32
    assert np.isfinite(observations).all() and np.isfinite(actions).all() and np.isfinite(reward).all()
    assert (abs(actions) <= 1).all() and np.isin(discrete, [0, 1]).all()
    assert_reward_reconstruction(reward, weights(metadata))


def exogenous_match(first, second, metadata):
    indices = [index for index, name in enumerate(metadata['meta']['observation_field_names'])
               if name.startswith(('hod_', 'dow_'))
               or name in ('comfort_mode_now', 'comfort_mode_soon', 'num_occupants')
               or 'outside_air_temperature' in name]
    np.testing.assert_array_equal(first[0], second[0])
    np.testing.assert_array_equal(first[:, indices], second[:, indices])


def case(stage, index):
    name, building, weather, config, steps, baseline_folder = transfer.design(stage, index)
    prototype = ROOT / transfer.P['reference_roots']['v22'] / f'full-{building}-{weather}'
    summary = read(prototype / 'summary.json')
    summary, metadata, prototype_obs, prototype_reward = episode(prototype, summary['options'], 8640)
    assert metadata['building'] == building and metadata['weather'] == weather and metadata['seed'] == 42
    assert metadata['config'] == read(ROOT / 'configs/frozen_adaptive_champion.json')
    old_receipt_path = V65 / f'{stage}-{name}-candidate.json'
    old_source = old_receipt_path.with_suffix('.npz')
    previous = read(old_receipt_path)
    assert previous['pair'] == [building, weather] and previous['steps'] == steps
    assert previous['config_sha256'] == sha(config) and previous['sha256'] == sha(old_source)
    tape = raw(old_source)
    validate_tape(tape, steps, metadata)
    assert previous['score'] == float(-tape[3][:, 0].mean())
    if baseline_folder is not None:
        base_summary = read(baseline_folder / 'summary.json')
        base_summary, base_meta, baseline_obs, baseline_reward = episode(
            baseline_folder, base_summary['options'], steps)
        assert base_meta['seed'] == 42 and base_meta['meta'] == metadata['meta']
        assert base_meta['config'] == metadata['config'] and base_meta['weights'] == metadata['weights']
        assert base_meta['python'] == metadata['python'] and base_meta['packages'] == metadata['packages']
        if stage == 'stress':
            assert base_meta['sources'][str(config.relative_to(ROOT))] == sha(config)
        baseline_path = baseline_folder / 'trajectory.npz'
        baseline_digest = base_summary['trajectory_sha256']
    else:
        baseline_path = V65 / f'{stage}-{name}-v22.npz'
        control = read(baseline_path.with_suffix('.json'))
        assert control['control'] == 'v22' and control['pair'] == [building, weather]
        assert control['steps'] == steps and control['config_sha256'] == sha(config)
        assert control['sha256'] == sha(baseline_path)
        baseline_digest = control['sha256']
        baseline = raw(baseline_path)
        validate_tape(baseline, steps, metadata)
        baseline_obs, baseline_reward = baseline[0], baseline[3]
        assert control['score'] == float(-baseline_reward[:, 0].mean())
    assert previous['baseline_sha256'] == baseline_digest
    assert previous['baseline'] == float(-baseline_reward[:, 0].mean())
    exogenous_match(tape[0], baseline_obs, metadata)
    preferred_source = None
    if stage == 'dev' and weather in ('denver_5', 'singapore_6'):
        receipt_path = V78 / f'prescreen-{weather}.json'
        receipt = read(receipt_path)
        preferred_source = Path(receipt['raw'])
        assert receipt['pair'] == [building, weather] and receipt['steps'] == steps
        assert receipt['config_sha256'] == sha(config)
        assert sha(preferred_source) == receipt['raw_sha256']
        preferred_tape = raw(preferred_source)
        validate_tape(preferred_tape, steps, metadata)
        exogenous_match(preferred_tape[0], baseline_obs, metadata)
        assert receipt['score'] == float(-preferred_tape[3][:, 0].mean())
    return dict(preferred_source=preferred_source, name=name, building=building, weather=weather, config=config, steps=steps,
                metadata=metadata, previous=previous, previous_receipt=old_receipt_path,
                previous_source=old_source, tape=tape, baseline_folder=baseline_folder,
                baseline_path=baseline_path, baseline_sha256=baseline_digest,
                baseline_obs=baseline_obs, baseline_reward=baseline_reward)


def prepare():
    assert not (CONTROL / 'transfer-protocol.json').exists()
    harness.sources()
    train.validate_sources()
    bindings = dict(read(V78 / 'manifest.json'))
    for key, digest in read(V65 / 'manifest.json').items():
        assert sha(ROOT / key) == digest
        bindings[str(ROOT / key)] = digest
    for file, digest in read(V78 / 'train-control/train-manifest.json').items():
        assert sha(Path(file)) == digest
        bindings[file] = digest
    paths = [Path(__file__), ROOT / 'scripts/check_layout_transfer.py',
             ROOT / 'scripts/qualify_layout_panel.py', ROOT / 'scripts/assess_predictive_trials.py',
             V78 / 'manifest.json', V65 / 'manifest.json', V78 / 'train-control/train_runner.py',
             V78 / 'train-control/train-protocol.json', V78 / 'train-control/train-manifest.json']
    for stage, size in (('stress', 8), ('dev', 10)):
        for index in range(size):
            item = case(stage, index)
            prototype = ROOT / transfer.P['reference_roots']['v22'] / f'full-{item["building"]}-{item["weather"]}'
            folders = [prototype]
            if item['baseline_folder'] is not None:
                folders.append(item['baseline_folder'])
            for folder in folders:
                for name in ('metadata.json', 'summary.json', 'trajectory.npz'):
                    paths.append(folder / name)
                for relative, digest in read(folder / 'metadata.json')['sources'].items():
                    assert sha(ROOT / relative) == digest
                    bindings[str(ROOT / relative)] = digest
            paths.extend([item['config'], item['previous_receipt'], item['previous_source'],
                          item['baseline_path']])
            if item['preferred_source'] is not None:
                paths.extend([item['preferred_source'], item['preferred_source'].with_suffix('.json')])
            if item['baseline_folder'] is None:
                paths.append(item['baseline_path'].with_suffix('.json'))
    for path in paths:
        bindings[str(path)] = sha(path)
    protocol = dict(stage='V78 fixed stress then reused development', seed=42,
                    cases={stage: [transfer.design(stage, index)[0] for index in range(size)]
                           for stage, size in (('stress', 8), ('dev', 10))},
                    declared_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    prerequisites='Rebuild V78 fulltrain adjudication from all five receipts before stress. Rebuild all eight stress rows and their fixed5% gate before development.',
                    gates=dict(stress_maximum_pair_relative_regression=.05,
                               dev_minimum_mean_score_reduction=.10, dev_minimum_pair_wins=8,
                               dev_maximum_pair_relative_regression=.03, dev_worst_loo_max=0.),
                    reuse='Fresh frozen V78 policy full action replay on the bound V65 case tape. Exact equality of every continuous/discrete command is required. Same fixed config/assets/seed/reference controls remain.',
                    simulation='Unchanged check_layout_transfer.run candidate in a private directory, runtime policy delegates frozen V78 harness.build after canonical metadata check. Fixed V22 sparse controls are hardlinks to bound prior controls. No new baseline simulation.',
                    outputs=str(OUTPUT), physical_stage_launched=False,
                    public_target_verified=False)
    atomic_json(CONTROL / 'transfer-protocol.json', protocol)
    bindings[str(CONTROL / 'transfer-protocol.json')] = sha(CONTROL / 'transfer-protocol.json')
    atomic_json(CONTROL / 'transfer-manifest.json', bindings)
    validate_sources()
    print('Prepared V78 transfer source bindings', len(bindings), flush=True)


def validate_sources():
    for file, digest in read(CONTROL / 'transfer-manifest.json').items():
        assert sha(Path(file)) == digest, file
    harness.sources()
    train.validate_sources()
    protocol = read(CONTROL / 'transfer-protocol.json')
    assert protocol['seed'] == 42
    assert protocol['gates'] == dict(stress_maximum_pair_relative_regression=.05,
                                    dev_minimum_mean_score_reduction=.10, dev_minimum_pair_wins=8,
                                    dev_maximum_pair_relative_regression=.03, dev_worst_loo_max=0.)


def fulltrain_gate():
    validate_sources()
    train.prescreen()
    panel_path = V78 / 'train/full-panel.json'
    panel = read(panel_path)
    rows = []
    bindings = {str(panel_path): sha(panel_path)}
    for index, pair in enumerate(train.P['pairs']):
        receipt_path = V78 / 'train' / f'full-{pair[1]}.json'
        row = read(receipt_path)
        assert row['pair'] == pair and row['steps'] == 8640
        assert row['train_manifest_sha256'] == sha(V78 / 'train-control/train-manifest.json')
        assert row['exact_replayed_commands'] == 8640 and row['official_full_episode']
        source = Path(row['source'])
        assert sha(source) == row['source_hash']
        metadata, references, previous, previous_source, previous_tape = train.canonical(index)
        tape = raw(source)
        validate_tape(tape, 8640, metadata)
        assert row['score'] == float(-tape[3][:, 0].mean())
        np.testing.assert_allclose(row['components'], tape[3][:, 1:].mean(0) * weights(metadata), rtol=1e-12, atol=1e-15)
        for name, (folder, verified) in references.items():
            actual = train.compare_inputs(metadata, tape[0], folder)
            np.testing.assert_array_equal(row['references'][name], actual)
        rows.append(row)
        bindings[str(receipt_path)] = sha(receipt_path)
        bindings[str(source)] = sha(source)
    assert train.adjudicate(rows) == panel
    assert panel['passes']
    return bindings


def adjudicate(stage, rows):
    primary = np.array([row['baseline'] for row in rows])
    candidate = np.array([row['score'] for row in rows])
    loo = max(float(np.delete(candidate - primary, index).mean()) for index in range(len(rows)))
    gain = float(1 - candidate.sum() / primary.sum())
    wins = int((candidate < primary).sum())
    worst = float((candidate / primary - 1).max())
    passed = worst <= .05 if stage == 'stress' else (gain >= .10 and wins >= 8 and worst <= .03 and loo <= 0.)
    return dict(rows=rows, gain=gain, wins=wins, worst_relative_regression=worst,
                worst_loo=loo, passes=bool(passed), scope='Reused local qualification, Public target unverified')


def existing_rows(stage):
    rows = []
    bindings = {}
    for index in range(8 if stage == 'stress' else 10):
        item = case(stage, index)
        path = OUTPUT / f'{stage}-{item["name"]}-candidate.json'
        row = read(path)
        assert row['pair'] == [item['building'], item['weather']] and row['steps'] == item['steps']
        assert row['transfer_manifest_sha256'] == sha(CONTROL / 'transfer-manifest.json')
        assert row['config_sha256'] == sha(item['config']) and row['replayed_commands'] == item['steps']
        source = Path(row['source'])
        assert sha(source) == row['sha256']
        tape = raw(source)
        validate_tape(tape, item['steps'], item['metadata'])
        exogenous_match(tape[0], item['baseline_obs'], item['metadata'])
        assert row['score'] == float(-tape[3][:, 0].mean())
        assert row['baseline'] == float(-item['baseline_reward'][:, 0].mean())
        assert row['baseline_sha256'] == item['baseline_sha256']
        np.testing.assert_allclose(row['components'], tape[3][:, 1:].mean(0) * weights(item['metadata']), rtol=1e-12, atol=1e-15)
        expected_delta = (tape[3][:, 1:].mean(0) - item['baseline_reward'][:, 1:].mean(0)) * weights(item['metadata'])
        np.testing.assert_allclose(row['component_deltas'], expected_delta, rtol=1e-12, atol=1e-15)
        rows.append(row)
        bindings[str(path)] = sha(path)
        bindings[str(source)] = sha(source)
    return rows, bindings


def prerequisites(stage):
    bindings = fulltrain_gate()
    if stage == 'dev':
        rows, stress_bindings = existing_rows('stress')
        panel_path = OUTPUT / 'stress-panel.json'
        panel = read(panel_path)
        assert adjudicate('stress', rows) == panel and panel['passes']
        bindings.update(stress_bindings)
        bindings[str(panel_path)] = sha(panel_path)
    return bindings


def run(stage, index):
    gate_bindings = prerequisites(stage)
    item = case(stage, index)
    name, metadata, steps = item['name'], item['metadata'], item['steps']
    assert shutil.disk_usage(ROOT).free > 8 * 2**30
    OUTPUT.mkdir(exist_ok=True)
    label = f'{stage}-{name}-candidate'
    destination = OUTPUT / (label + '.json')
    assert not destination.exists()
    lock = OUTPUT / (label + '.running.json')
    with lock.open('x') as stream:
        json.dump(dict(pid=os.getpid(), stage=stage, index=index, case=name), stream)
    policy = harness.build(metadata['meta'], metadata['config'])
    source = item['preferred_source'] or item['previous_source']
    tape = raw(source) if item['preferred_source'] is not None else item['tape']
    matched = transfer.parity(policy, tape)
    method = ('exact V78 prescreen full command replay reuse' if item['preferred_source'] is not None
              else 'exact V65 full command replay reuse')
    if item['preferred_source'] is not None:
        assert matched is None
    work = None
    if matched is not None:
        method = 'official full feedback'
        work = OUTPUT / f'.{stage}-{index}-{os.getpid()}.partial'
        work.mkdir()
        if item['baseline_folder'] is None:
            for suffix in ('.json', '.npz'):
                baseline_path = item['baseline_path'].with_suffix(suffix)
                os.link(baseline_path, work / baseline_path.name)
        if stage == 'dev':
            os.link(OUTPUT / 'stress-panel.json', work / 'stress-panel.json')
        def checked_policy(facing, config, action_spec=None):
            assert json.loads(json.dumps(facing, default=harness.json_metadata)) == metadata['meta']
            assert config == metadata['config']
            return harness.build(facing, config, action_spec)
        # Per-process module redirection leaves all helper source files intact.
        transfer.D = work
        transfer.TRAIN = V78 / 'train'
        transfer.sources = validate_sources
        transfer.policy = checked_policy
        transfer.run(stage, index, 'candidate')
        private_source = work / (label + '.npz')
        private_receipt = read(work / (label + '.json'))
        assert sha(private_source) == private_receipt['sha256']
        assert private_receipt['replayed_commands'] == steps
        tape = raw(private_source)
        source = OUTPUT / (label + '.npz')
        assert not source.exists()
    validate_tape(tape, steps, metadata)
    exogenous_match(tape[0], item['baseline_obs'], metadata)
    score = float(-tape[3][:, 0].mean())
    components = tape[3][:, 1:].mean(0) * weights(metadata)
    base_score = float(-item['baseline_reward'][:, 0].mean())
    validate_sources()
    for file, digest in gate_bindings.items():
        assert sha(Path(file)) == digest
    if work is not None:
        private_source.replace(source)
    row = dict(label=label, case=name, pair=[item['building'], item['weather']],
               steps=steps, source=str(source), sha256=sha(source), score=score,
               components=components.tolist(), config_sha256=sha(item['config']),
               baseline=base_score, baseline_sha256=item['baseline_sha256'], gain=1 - score / base_score,
               component_deltas=((tape[3][:, 1:].mean(0) - item['baseline_reward'][:, 1:].mean(0)) * weights(metadata)).tolist(),
               control='candidate', replayed_commands=steps, method=method,
               first_nonmatching_v65_step=matched, previous_source=str(item['previous_source']),
               previous_sha256=item['previous']['sha256'],
               transfer_manifest_sha256=sha(CONTROL / 'transfer-manifest.json'),
               gate_bindings=gate_bindings, exogenous_observations_exact=True)
    atomic_json(destination, row)
    lock.unlink()
    if work is not None:
        shutil.rmtree(work)
    print(stage, name, method, score, flush=True)


def report(stage):
    bindings = prerequisites(stage)
    rows, row_bindings = existing_rows(stage)
    validate_sources()
    for file, digest in {**bindings, **row_bindings}.items():
        assert sha(Path(file)) == digest
    destination = OUTPUT / f'{stage}-panel.json'
    atomic_json(destination, adjudicate(stage, rows))
    print(stage, read(destination)['gain'], read(destination)['passes'], flush=True)


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'prepare':
        prepare()
    elif mode == 'check':
        validate_sources()
        print('Transfer source bindings valid. No physical environment created.', flush=True)
    elif mode == 'run':
        stage, index = sys.argv[2], int(sys.argv[3])
        assert stage in ('stress', 'dev') and 0 <= index < (8 if stage == 'stress' else 10)
        run(stage, index)
    elif mode == 'report':
        stage = sys.argv[2]
        assert stage in ('stress', 'dev')
        report(stage)
    else:
        raise ValueError(mode)
