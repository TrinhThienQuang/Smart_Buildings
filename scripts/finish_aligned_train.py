#!/usr/bin/env python3
"""Adjudicate the resumed fixed train run, then its predeclared stress check."""
import json
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from assess_predictive_trials import episode, compare_inputs, read, write, sha

TRAIN = ROOT/'experiments/evidence/v26-resume-20261210'
STRESS = ROOT/'experiments/evidence/v26-aligned-stress-20261210'


def wait_for_queue(directory):
    jobs = read(directory/'jobs.json')['jobs']
    while not all((ROOT/j['output']/'summary.json').exists() for j in jobs):
        if (directory/'status.json').exists():
            failed = [j['label'] for j in read(directory/'status.json')['jobs']
                      if j['status'] == 'failed']
            if failed:
                raise RuntimeError('Failed jobs: ' + ', '.join(failed))
        time.sleep(10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assess-only', action='store_true')
    args = parser.parse_args()
    if args.assess_only:
        assess_stress()
        return
    wait_for_queue(TRAIN)
    subprocess.run([sys.executable, 'scripts/assess_predictive_trials.py',
                    '--aligned-root', 'results/v26-aligned-band-resume-20261210',
                    '--report-root', str(TRAIN)], cwd=ROOT, check=True)
    assessment = read(TRAIN/'aligned_train_assessment.json')
    if not assessment['passes_gate']:
        write(STRESS/'status_gate.json', {'started': False,
              'reason': 'Unchanged candidate failed the predeclared full-train gate'})
        return
    protocol = read(STRESS/'protocol.json')
    jobs = []
    (STRESS/'logs').mkdir(exist_ok=True)
    for case in protocol['cases']:
        weather = case['name'].rsplit('-', 1)[0]
        output = 'results/v26-aligned-stress-20261210/' + case['name']
        argv = [sys.executable, 'scripts/run_aligned_stress.py',
                '--building', 'building_train_1', '--weather', weather,
                '--scenario', case['config'], '--controller', 'aligned',
                '--options', json.dumps(protocol['options']),
                '--steps', str(protocol['steps']), '--output', output]
        jobs.append({'label': case['name'], 'argv': argv, 'output': output,
                     'log': str(STRESS/'logs'/(case['name']+'.log'))})
    manifest = {'maximum_global_active_workers': 3, 'jobs': jobs}
    if (STRESS/'jobs.json').exists():
        assert read(STRESS/'jobs.json') == manifest
    else:
        write(STRESS/'jobs.json', manifest)
    subprocess.run([sys.executable, 'scripts/run_v25_detached_queue.py',
                    '--directory', str(STRESS)], cwd=ROOT, check=True)
    wait_for_queue(STRESS)
    assess_stress()


def assess_stress():
    protocol = read(STRESS/'protocol.json')
    jobs = read(STRESS/'jobs.json')['jobs']
    references = read(ROOT/'experiments/evidence/v23-audit-20261209/synthetic_baseline_report.json')
    rows = []
    for case, job in zip(protocol['cases'], jobs):
        folder = ROOT/job['output']
        s, m, o, _ = episode(folder, protocol['options'], protocol['steps'])
        reference = next(r for r in references['rows'] if r['case'] == case['name'])
        reference_folder = ROOT/reference['profile']
        base_meta = read(reference_folder/'metadata.json')
        # Historical baselines use synthetic_light/heavy as a diagnostic
        # building label. Verify the physical case before canonicalizing that
        # label in memory; never change either saved artifact.
        assert m['synthetic_stress'] and base_meta['synthetic_stress']
        manifest = ROOT/'experiments/synthetic/v23-20261209/manifest.json'
        assert m['stress_manifest_sha256'] == base_meta['stress_manifest_sha256'] == sha(manifest)
        config = case['config']
        assert sha(ROOT/config) == case['config_sha256']
        assert m['sources'][config] == base_meta['sources'][config] == case['config_sha256']
        assert m['building'] == Path(case['prototype']).parent.name
        assert base_meta['building'] == 'synthetic_'+case['name'].rsplit('-', 1)[1]
        for path, digest in read(ROOT/'experiments/synthetic/v23-20261209/asset_bindings.json').items():
            assert sha(Path(path)) == digest, path
        canonical = {**m, 'building': base_meta['building']}
        baseline, comfort = compare_inputs(canonical, o, reference_folder)
        rows.append({'case': case['name'], 'baseline_score': baseline,
                     'candidate_score': s['score'],
                     'relative_reduction': 1-s['score']/baseline,
                     'comfort_delta': s['comfort_loss']-comfort,
                     'trajectory_sha256': s['trajectory_sha256'],
                     'identical_synthetic_config_sha256': case['config_sha256'],
                     'building_labels': [base_meta['building'], m['building']]})
    gate = protocol['gate']
    passed = all(r['relative_reduction'] >= -gate['maximum_pair_relative_regression']
                 and r['comfort_delta'] <= gate['maximum_absolute_comfort_increase'] for r in rows)
    write(STRESS/'assessment.json', {'rows': rows, 'passes_gate': passed,
          'scope': protocol['scope'], 'public_target_verified': False,
          'submission_exported': False})


if __name__ == '__main__':
    main()
