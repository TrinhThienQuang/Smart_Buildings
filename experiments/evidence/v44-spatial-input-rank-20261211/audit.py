"""Check the excitation of issued commands and mature forcing on the V35 fit split."""
import hashlib
import json
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
root = here.parents[2]
protocol = json.loads((here / 'protocol.json').read_text())
v35 = root / 'results/v35-controlled-excitation-20261211'
v36 = root / 'experiments/evidence/v36-two-channel-spatial-20261211'
hashes = json.loads((v36 / 'report.json').read_text())['result_hashes']
metadata = root / 'results/v26-aligned-band-resume-20261210/full-building_train_1-fairbanks_1/metadata.json'
zones = json.loads(metadata.read_text())['meta']['zone_action_indices']
columns = [z[name] for name in ('reheat_valve_percentage_command', 'supply_air_damper_percentage_command')
           for z in zones.values()]
assert len(set(columns)) == protocol['required_dimensions']
commands, forcing, inputs = [], [], {}
count = protocol['calls_per_origin']


def checked(path, expected):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == expected
    inputs[str(path.relative_to(root))] = digest
    return np.load(path, allow_pickle=False)


def spectrum(matrix):
    assert np.isfinite(matrix).all()
    norms = np.linalg.norm(matrix, axis=0)
    scaled = matrix / np.where(norms > 0, norms, 1.)
    singular = np.linalg.svd(scaled, compute_uv=False)
    rank = int(np.sum(singular >= protocol['minimum_singular_ratio'] * singular[0])) if singular[0] else 0
    return dict(shape=list(matrix.shape), nonzero_columns=int(np.count_nonzero(norms)),
                rows_with_contrast=int(np.any(matrix != 0, axis=1).sum()),
                effective_rank=rank, singular_values=singular.tolist())


for origin in protocol['origins']:
    folder = v35 / f'origin-{origin}'
    branch_hashes = json.loads((folder / 'summary.json').read_text())['branch_hashes']
    with checked(folder / 'baseline.npz', branch_hashes['baseline']) as baseline, \
         checked(folder / 'excited.npz', branch_hashes['excited']) as excited:
        commands.append(excited['actions'][:count, columns].astype(float) - baseline['actions'][:count, columns])
    path = v36 / f'origin-{origin}.npz'
    with checked(path, hashes[path.name]) as f:
        channels = f['canonical_coil_and_air_delta_w']
        assert channels.shape == (count, 2, 39)
        forcing.append(channels.reshape(count, 78))
command, heat = np.vstack(commands), np.vstack(forcing)
report = {name: spectrum(values) for name, values in (
    ('commands', command), ('valves', command[:, :39]), ('dampers', command[:, 39:]), ('forcing', heat))}
report['passes'] = all(report[k]['effective_rank'] == protocol['required_dimensions'] for k in ('commands', 'forcing'))
report['inputs_sha256'] = inputs
(here / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
for name in ('commands', 'valves', 'dampers', 'forcing'):
    print(name, {k: v for k, v in report[name].items() if k != 'singular_values'})
