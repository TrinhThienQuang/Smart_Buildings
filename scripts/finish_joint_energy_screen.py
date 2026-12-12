#!/usr/bin/env python3
"""Verify the combined screen after its exact dispatcher jobs are terminal."""
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT/'experiments/evidence/v31-joint-candidate-20261210'


def main():
    while True:
        path = DIRECTORY/'status.json'
        state = json.loads(path.read_text()) if path.exists() else None
        if state and all(j['status'] in ('complete', 'failed') for j in state['jobs']): break
        time.sleep(10)
    if any(j['status'] != 'complete' for j in state['jobs']):
        (DIRECTORY/'decision.json').write_text(json.dumps({'all_complete': False, 'started_full_train': False,
                                                          'reason': 'Inspect terminal failed episodes before any restart'}, indent=2))
        return
    subprocess.run([sys.executable, 'scripts/assess_joint_energy.py', '--directory', str(DIRECTORY)],
                   cwd=ROOT, check=True)
    report = json.loads((DIRECTORY/'assessment.json').read_text())
    (DIRECTORY/'decision.json').write_text(json.dumps({'all_complete': True,
        'passes_joint_total_reward_gate': report['passes_joint_total_reward_gate'],
        'started_full_train': False, 'submission_exported': False,
        'next': 'Full train/robustness only if gate passes; no automatic export'}, indent=2))


if __name__ == '__main__':
    main()
