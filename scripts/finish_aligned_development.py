#!/usr/bin/env python3
"""Run the unchanged aligned component on development only after stress passes."""
import subprocess
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from assess_predictive_trials import episode, compare_inputs, read, write
from finish_aligned_train import wait_for_queue

DIRECTORY = ROOT/'experiments/evidence/v27-aligned-development-20261210'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adopt-queue', action='store_true',
                        help='Keep the existing dispatcher/workers and only wait/assess')
    args = parser.parse_args()
    protocol = read(DIRECTORY/'protocol.json')
    prerequisite = ROOT/protocol['prerequisite_assessment']
    while not prerequisite.exists():
        declined = ROOT/'experiments/evidence/v26-aligned-stress-20261210/status_gate.json'
        if declined.exists() and not read(declined)['started']:
            write(DIRECTORY/'decision.json', {'started': False, 'reason': 'Train gate failed'})
            return
        time.sleep(10)
    if not read(prerequisite)['passes_gate']:
        write(DIRECTORY/'decision.json', {'started': False, 'reason': 'Stress gate failed'})
        return
    if not args.adopt_queue:
        subprocess.run([sys.executable, 'scripts/run_v25_detached_queue.py',
                        '--directory', str(DIRECTORY)], cwd=ROOT, check=True)
    wait_for_queue(DIRECTORY)
    rows = []
    for job in read(DIRECTORY/'jobs.json')['jobs']:
        folder = ROOT/job['output']
        summary, meta, obs, _ = episode(folder, protocol['options'], protocol['steps'])
        baseline, comfort = compare_inputs(meta, obs, ROOT/job['reference'])
        rows.append({'pair': [summary['building'], summary['weather']],
                     'baseline_score': baseline, 'candidate_score': summary['score'],
                     'relative_reduction': 1-summary['score']/baseline,
                     'comfort_delta': summary['comfort_loss']-comfort,
                     'trajectory_sha256': summary['trajectory_sha256']})
    gain = 1-sum(r['candidate_score'] for r in rows)/sum(r['baseline_score'] for r in rows)
    gate = protocol['gate']
    passed = (gain >= gate['minimum_mean_score_reduction']
              and all(r['relative_reduction'] >= -gate['maximum_pair_relative_regression']
                      and r['comfort_delta'] <= gate['maximum_absolute_comfort_increase'] for r in rows))
    write(DIRECTORY/'assessment.json', {'rows': rows, 'mean_score_reduction': gain,
          'passes_component_gate': passed, 'final_combined_required_reduction': .1,
          'public_target_verified': False, 'submission_exported': False})


if __name__ == '__main__':
    main()
