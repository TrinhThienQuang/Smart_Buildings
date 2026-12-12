"""Frozen V78 command replay on each frozen V60 monthly training history."""
import datetime
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path('/home/sora/Downloads/Smart_Buildings')
V78 = ROOT / 'experiments/evidence/v78-startup-cooling-guard-20261211'
V63 = ROOT / 'experiments/evidence/v63-layout-panel-20261211'
OUT = Path('/tmp/v78-train-parity')
sys.path[:0] = [str(V78), str(ROOT), str(ROOT / 'scripts')]
import harness
from assess_predictive_trials import assert_reward_reconstruction


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


manifest = harness.sources()
assert read(V78 / 'protocol.json')['status'] == 'frozen_before_physical_rollout'
assert read(V63 / 'full-panel.json')['passes']
for relative, digest in read(V63 / 'manifest.json').items():
    assert sha(ROOT / relative) == digest
options_path = ROOT / 'experiments/evidence/v32-joint-without-pressure-20261210/protocol.json'
options = read(options_path)['options']
config = read(ROOT / 'configs/frozen_adaptive_champion.json')
rows = []
for recorded in read(V63 / 'full-panel.json')['rows']:
    building, weather = recorded['pair']
    canonical = ROOT / 'results/vacancy-thermal-20261208' / f'full-{building}-{weather}'
    baseline_metadata = read(canonical / 'metadata.json')
    baseline_summary = read(canonical / 'summary.json')
    assert sha(canonical / 'metadata.json') == baseline_summary['metadata_sha256']
    assert sha(canonical / 'trajectory.npz') == baseline_summary['trajectory_sha256']
    assert baseline_metadata['config'] == config and baseline_metadata['seed'] == 42
    original_v32 = ROOT / 'results/v32-joint-without-pressure-20261210' / f'screen-{building}-{weather}'
    metadata = read(original_v32 / 'metadata.json')
    summary = read(original_v32 / 'summary.json')
    assert sha(original_v32 / 'metadata.json') == summary['metadata_sha256']
    assert metadata['options'] == summary['options'] == options
    for field in ('meta', 'config', 'packages', 'python', 'weights', 'seed'):
        assert metadata[field] == baseline_metadata[field]
    for name, digest in metadata['sources'].items():
        assert sha(ROOT / name) == digest
    receipt_path = V63 / f'full-{weather}.json'
    receipt = read(receipt_path)
    assert receipt == recorded
    source = ROOT / receipt['source']
    assert sha(source) == receipt['source_hash']
    with np.load(source, allow_pickle=False) as data:
        observations, actions, discrete, reward = [data[key] for key in
            ('observations', 'actions', 'discrete', 'reward')]
    assert len(actions) == len(discrete) == len(reward) == receipt['steps'] == 8640
    assert len(observations) == 8641
    assert actions.dtype == np.float32 and discrete.dtype == np.int32
    assert float(-reward[:, 0].mean()) == receipt['score']
    weights = np.array([metadata['weights'][name] for name in
        ('productivity_weight', 'energy_cost_weight', 'carbon_emission_weight')])
    weights /= weights.sum()
    assert_reward_reconstruction(reward, weights)
    np.testing.assert_array_equal(reward[:, 1:].mean(0) * weights, receipt['components'])
    controller = harness.build(metadata['meta'], metadata['config'])
    first_difference = None
    active_guard_calls = []
    for tick in range(8640):
        before = controller.startup_guard_zone_calls
        actual = controller.get_action(observations[tick])
        if controller.startup_guard_zone_calls > before:
            active_guard_calls.append(tick)
        continuous_equal = np.array_equal(actual['continuous_action'], actions[tick])
        discrete_equal = np.array_equal(actual['discrete_action'], discrete[tick])
        if not continuous_equal or not discrete_equal:
            first_difference = dict(
                step=tick, checked_commands=tick + 1,
                continuous_equal=continuous_equal, discrete_equal=discrete_equal,
                continuous_changed_indices=np.flatnonzero(actual['continuous_action'] != actions[tick]).tolist(),
                discrete_changed_indices=np.flatnonzero(actual['discrete_action'] != discrete[tick]).tolist(),
                session_step=controller.startup_session_steps,
                observed_vacant=controller.observed_vacant,
                current_count=float(observations[tick, controller.occupancy_index]),
                guard_zone_calls=controller.startup_guard_zone_calls - before
            )
            break
    same = first_difference is None
    row = dict(pair=receipt['pair'], exact_full_history_match=same,
               checked_commands=8640 if same else first_difference['checked_commands'],
               first_difference=first_difference, guard_active_calls=active_guard_calls,
               guard_zone_calls=controller.startup_guard_zone_calls,
               source=str(source), source_sha256=sha(source),
               source_receipt_sha256=sha(receipt_path),
               original_metadata_sha256=sha(original_v32 / 'metadata.json'),
               canonical_v22_metadata_sha256=sha(canonical / 'metadata.json'),
               frozen_v60_score=receipt['score'],
               evidence='Full exact command equality on own V60 history permits deterministic tape reuse after prescreen qualification.' if same
                   else 'First differing command found on V60 telemetry. V78 feedback outcome requires an actual matching environment run.')
    rows.append(row)
    print(weather, 'full match' if same else first_difference, flush=True)
    result = dict(timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  scope='No physical rollout. Frozen V78 replay on exact V60 own training histories. Stop each case at first differing command. No score improvement inferred from differing-command diagnostics. Tape reuse requires full command equality and prescreen pass.',
                  complete=len(rows) == 5, rows=rows,
                  frozen_v78_manifest_sha256=sha(V78 / 'manifest.json'),
                  frozen_v63_panel_sha256=sha(V63 / 'full-panel.json'),
                  script_sha256=sha(Path(__file__)))
    (OUT / 'report.json').write_text(json.dumps(result, indent=2) + '\n')
harness.sources()
assert all(sha(Path(name)) == digest for name, digest in manifest.items())
print('Complete training parity diagnostic', flush=True)
