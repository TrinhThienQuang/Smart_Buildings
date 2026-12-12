"""Reuse measured feedback only when the exported combination sends every same command."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
from pathlib import Path
import hashlib
import json
import sys
import types
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'scripts'))
import build_adaptive_opening_submission as builder


def run(stage):
    notebook, _ = builder.assemble()
    source = ''.join(notebook['cells'][2]['source'])
    module = types.ModuleType('combined_submission_controller')
    sys.modules[module.__name__] = module
    exec(compile(source, 'combined_submission_controller', 'exec'), module.__dict__)
    if stage == 'warm':
        cases = [(builder.RESERVE, 'reserve', 'building_train_1', 'phoenix_5', True),
                 (builder.RESERVE, 'reserve', 'building_train_2', 'singapore_1', True),
                 (builder.PHASE, '24', 'building_train_7', 'atlanta_8', False)]
    else:
        cases = [(builder.ADAPTIVE, 'adaptive', 'building_train_1', 'fairbanks_1', True)]
    rows = []
    for folder, variant, building, weather, required in cases:
        report_path = folder / f'screen-{variant}-{building}-{weather}.json'
        report = builder.read(report_path)
        path = report_path.with_suffix('.npz')
        assert builder.sha(path) == report['raw_sha256']
        meta = builder.read(ROOT / f'results/vacancy-thermal-20261208/full-{building}-{weather}/metadata.json')['meta']
        with np.load(path, allow_pickle=False) as data:
            obs, actions, discrete = (data[key] for key in ('observations', 'actions', 'discrete'))
        policy = module.make_policy(meta)
        first_difference = None
        for tick in range(report['steps']):
            command = policy.get_action(obs[tick])
            if not (np.array_equal(command['continuous_action'], actions[tick])
                    and np.array_equal(command['discrete_action'], discrete[tick])):
                first_difference = tick
                break
        match = first_difference is None
        row = dict(pair=[building, weather], steps=report['steps'], required=required,
                   all_actions_exact=match, first_difference=first_difference,
                   source_receipt=str(report_path.relative_to(ROOT)), raw_sha256=report['raw_sha256'],
                   source_receipt_sha256=builder.sha(report_path))
        if match:
            row.update(reused_official_score=report['score'], components=report['components'],
                       attendance_expired_calls=policy.arrival_expired_calls,
                       reserve_zone_calls=policy.reserve_zone_calls)
        rows.append(row)
        print(json.dumps(row), flush=True)
        if required and not match:
            raise AssertionError('Do not attribute component scores to a different combined command stream')
    result = dict(rows=rows, passes=all(row['all_actions_exact'] for row in rows if row['required']),
                  controller_sha256=hashlib.sha256(source.encode()).hexdigest(),
                  scope='Exact complete own-history command replay qualifies reuse of the measured '
                        'official feedback for this combined controller. No new simulated score '
                        'and no Kaggle score are invented. A nonmatching optional case is excluded.')
    (OUT / f'{stage}-reuse.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    run(sys.argv[1])
