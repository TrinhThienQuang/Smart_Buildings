#!/usr/bin/env python3
"""Wait for the declared timing queue, verify complete screens; never export."""
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT/'experiments/evidence/v30-heating-queue-20261210'


def main():
    modes = ('late-half-hour', 'ramp-one-hour')
    while True:
        state_path = QUEUE/'status.json'
        state = json.loads(state_path.read_text()) if state_path.exists() else None
        if state is not None and all(j['status'] in ('complete', 'failed') for j in state['jobs']):
            break
        time.sleep(10)
    if any(j['status'] != 'complete' for j in state['jobs']):
        (QUEUE/'screen_panel_decision.json').write_text(json.dumps({
            'all_episodes_complete': False, 'started_full_train': False,
            'reason': 'Queue has terminal failed episodes; inspect evidence before restarting'}, indent=2))
        return
    reports = {}
    for mode in modes:
        directory = ROOT/f'experiments/evidence/v30-heating-{mode}-20261210'
        subprocess.run([sys.executable, 'scripts/assess_energy_screen.py', '--directory', str(directory)],
                       cwd=ROOT, check=True)
        reports[mode] = json.loads((directory/'screen_assessment.json').read_text())
    (QUEUE/'screen_panel_decision.json').write_text(json.dumps({
        'all_episodes_complete': True,
        'passing_modes': [mode for mode, report in reports.items() if report['passes_screen']],
        'screen_reports': {mode: f'experiments/evidence/v30-heating-{mode}-20261210/screen_assessment.json'
                           for mode in modes},
        'started_full_train': False, 'submission_exported': False,
        'public_target_verified': False}, indent=2))


if __name__ == '__main__':
    main()
