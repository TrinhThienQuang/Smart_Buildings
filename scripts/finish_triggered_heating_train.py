#!/usr/bin/env python3
"""Gate full-month train evaluation on the unchanged long recovery screen."""
import importlib.metadata
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from assess_predictive_trials import read, write, sha, episode, compare_inputs

DIRECTORY = ROOT/'experiments/evidence/v29-triggered-train-20261210'
SCREEN = ROOT/'experiments/evidence/v29-triggered-heating-long-20261210'
EQUIVALENCE = ROOT/'experiments/evidence/v29-triggered-equivalence-20261210'


def wait_screen():
    while True:
        workers = read(SCREEN/'workers.json')
        missing = [w for w in workers if not (ROOT/w['output']/'summary.json').exists()]
        if not missing:
            return
        for worker in missing:
            proc = Path('/proc')/str(worker['pid'])
            if not proc.exists() or not (proc/'cmdline').read_bytes():
                raise RuntimeError('Screen worker stopped without summary: '+worker['label'])
        time.sleep(5)


def main():
    protocol = read(DIRECTORY/'protocol.json')
    wait_screen()
    subprocess.run([sys.executable, 'scripts/assess_energy_screen.py', '--directory', str(SCREEN)],
                    cwd=ROOT, check=True)
    if not read(SCREEN/'screen_assessment.json')['passes_screen']:
        write(DIRECTORY/'decision.json', {'started_full_train': False,
              'reason': 'Long screen score/comfort/mechanism gate failed; no export'})
        return
    while not (EQUIVALENCE/'report.json').exists():
        pid = read(EQUIVALENCE/'worker.json')['pid']
        proc = Path('/proc')/str(pid)
        if not proc.exists() or not (proc/'cmdline').read_bytes():
            raise RuntimeError('Equivalence worker stopped without complete report')
        time.sleep(5)
    proof = read(EQUIVALENCE/'report.json')
    assert proof['options'] == protocol['options']
    assert all(sha(ROOT/p) == digest for p, digest in proof['sources'].items())
    reuse = {tuple(r['pair']): r for r in proof['rows'] if r['all8640_actions_exact']}
    jobs = []
    (DIRECTORY/'logs').mkdir(exist_ok=True)
    for building, weather in protocol['pairs']:
        if (building, weather) in reuse:
            continue
        label = f'{building}-{weather}'
        output = f'results/v29-triggered-train-20261210/full-{label}'
        import json
        jobs.append({'label': label, 'output': output,
                     'log': str(DIRECTORY/'logs'/(label+'.log')),
                     'argv': [sys.executable, 'scripts/run_triggered_heating_long.py',
                              '--building', building, '--weather', weather,
                              '--options', json.dumps(protocol['options']), '--steps', '8640',
                              '--output', output]})
    manifest = {'maximum_global_active_workers': 3, 'jobs': jobs}
    if (DIRECTORY/'jobs.json').exists():
        assert read(DIRECTORY/'jobs.json') == manifest
    else:
        write(DIRECTORY/'jobs.json', manifest)
    if jobs:
        subprocess.run([sys.executable, 'scripts/run_v25_detached_queue.py',
                        '--directory', str(DIRECTORY)], cwd=ROOT, check=True)
    rows = []
    for building, weather in protocol['pairs']:
        reference = ROOT/protocol['reference_root']/f'full-{building}-{weather}'
        rs = read(reference/'summary.json')
        base, bm, bo, _ = episode(reference, rs['options'], 8640)
        assert bm['python'] == sys.version
        assert all(importlib.metadata.version(p) == version for p, version in bm['packages'].items())
        if (building, weather) in reuse:
            r = reuse[(building, weather)]
            assert r['reference_trajectory_sha256'] == base['trajectory_sha256']
            assert r['reused_reference_score'] == base['score']
            score, comfort = base['score'], base['comfort_loss']
            evidence_type = 'Verified deterministic reference reuse; not a new rollout'
            digest = base['trajectory_sha256']
        else:
            folder = ROOT/f'results/v29-triggered-train-20261210/full-{building}-{weather}'
            s, m, obs, _ = episode(folder, protocol['options'], 8640)
            compare_inputs(m, obs, reference)
            score, comfort = s['score'], s['comfort_loss']
            evidence_type, digest = 'New full8640step rollout', s['trajectory_sha256']
        rows.append({'pair': [building, weather], 'baseline_score': base['score'],
                     'candidate_score': score, 'relative_reduction': 1-score/base['score'],
                     'comfort_delta': comfort-base['comfort_loss'], 'evidence_type': evidence_type,
                     'trajectory_sha256': digest})
    gain = 1-sum(r['candidate_score'] for r in rows)/sum(r['baseline_score'] for r in rows)
    deltas = [r['candidate_score']-r['baseline_score'] for r in rows]
    worst_loo = max((sum(deltas)-d)/4 for d in deltas)
    gate = protocol['gate']
    passed = (gain >= gate['minimum_mean_score_reduction'] and worst_loo <= 0.
              and any(r['relative_reduction'] > 0. for r in rows)
              and all(r['relative_reduction'] >= -gate['maximum_pair_relative_regression']
                      and r['comfort_delta'] <= gate['maximum_absolute_pair_comfort_increase'] for r in rows))
    write(DIRECTORY/'assessment.json', {'rows': rows, 'mean_score_reduction': gain,
          'worst_leave_one_out_delta': worst_loo, 'passes_train_gate': passed,
          'final_combined_development_required_reduction_vs_v22': .1,
          'public_target_verified': False, 'submission_exported': False})


if __name__ == '__main__': main()
