"""Report the final controller's coarse actual-feedback comparisons without mixing horizons."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'scripts'))
import build_adaptive_opening_submission as builder


def main():
    warm, cold = builder.read(OUT / 'warm-reuse.json'), builder.read(OUT / 'cold-reuse.json')
    notebook, _ = builder.assemble()
    source_hash = hashlib.sha256(''.join(notebook['cells'][2]['source']).encode()).hexdigest()
    assert warm['passes'] and cold['passes']
    assert warm['controller_sha256'] == cold['controller_sha256'] == source_hash
    cases = [
        (builder.ADAPTIVE, 'adaptive', builder.PHASE, 'building_train_1', 'fairbanks_1', 8640),
        (builder.RESERVE, 'reserve', builder.PHASE, 'building_train_1', 'phoenix_5', 2016),
        (builder.RESERVE, 'reserve', builder.RESERVE, 'building_train_2', 'singapore_1', 2016),
        (OUT, 'combined', builder.PHASE, 'building_train_7', 'atlanta_8', 4032),
    ]
    rows = []
    for folder, variant, baseline_folder, building, weather, steps in cases:
        candidate_path = folder / f'screen-{variant}-{building}-{weather}.json'
        baseline_path = baseline_folder / f'screen-23-{building}-{weather}.json'
        candidate, baseline = builder.read(candidate_path), builder.read(baseline_path)
        with np.load(candidate_path.with_suffix('.npz')) as data:
            obs, rewards = data['observations'], data['reward']
        with np.load(baseline_path.with_suffix('.npz')) as data:
            old_obs, old_rewards = data['observations'][:steps+1], data['reward'][:steps]
        assert len(rewards) == candidate['steps'] == steps
        assert builder.sha(candidate_path.with_suffix('.npz')) == candidate['raw_sha256']
        assert candidate['scenario_sha256'] == baseline['scenario_sha256']
        meta = builder.read(ROOT / f'results/vacancy-thermal-20261208/full-{building}-{weather}/metadata.json')['meta']
        indices = [i for i, name in enumerate(meta['observation_field_names'])
                   if name.startswith(('hod_', 'dow_'))
                   or name in ('num_occupants', 'comfort_mode_now', 'comfort_mode_soon')
                   or 'outside_air_temperature' in name]
        np.testing.assert_array_equal(obs[0], old_obs[0])
        np.testing.assert_array_equal(obs[:, indices], old_obs[:, indices])
        score, base = float(-rewards[:, 0].mean()), float(-old_rewards[:, 0].mean())
        assert score == candidate['score']
        delta = (rewards[:, 1:].mean(0)-old_rewards[:, 1:].mean(0))*[.6, .2, .2]
        row = dict(pair=[building, weather], steps=steps, days=steps/288,
                   notebook23=base, candidate=score, improvement=1.-score/base,
                   component_deltas=delta.tolist(),
                   same_initial_and_exogenous_inputs=True,
                   measured_source_receipt=str(candidate_path.relative_to(ROOT)),
                   measured_source_sha256=builder.sha(candidate_path))
        rows.append(row)
    # This transfer run used exactly the combined notebook being exported.
    transfer = builder.read(OUT / 'screen-combined-building_train_7-atlanta_8.json')
    assert transfer['notebook_sha256'] == builder.sha(OUT / 'candidate.ipynb')
    serialized = json.dumps(notebook, ensure_ascii=False, indent=1) + '\n'
    assert hashlib.sha256(serialized.encode()).hexdigest() == transfer['notebook_sha256']
    report = dict(rows=rows, all_cases_improve=all(r['improvement'] > 0 for r in rows),
                  controller_sha256=source_hash,
                  notebook_sha256=transfer['notebook_sha256'],
                  scope='Four coarse official physical feedback comparisons on three layouts. '
                        'A complete month in cold weather, a complete fortnight on another layout, '
                        'and complete weeks in hot and tropical weather. Component-run scores '
                        'are reused only after every combined command matches its own actual history. '
                        'Different horizons are not pooled or converted into a Kaggle score.',
                  public_score_verified=False, kaggle_target_below_0095_verified=False)
    (OUT / 'final-assessment.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
