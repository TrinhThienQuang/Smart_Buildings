#!/usr/bin/env python3
"""Isolate pressure frontier; preserve both original and ablation gates."""
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from assess_predictive_trials import read, write, sha, episode, compare_inputs

DIRECTORY = ROOT/'experiments/evidence/v32-joint-without-pressure-20261210'
PARENT = ROOT/'experiments/evidence/v31-joint-candidate-20261210'


def processes(argv=None):
    found = []
    for folder in Path('/proc').iterdir():
        if not folder.name.isdigit(): continue
        try:
            args = (folder/'cmdline').read_bytes().decode().rstrip('\0').split('\0')
        except (OSError, UnicodeError): continue
        if argv is not None:
            if args == argv: found.append(int(folder.name))
        elif len(args) > 1 and Path(args[1]).name == 'run_joint_energy.py':
            found.append(int(folder.name))
    return found


def main():
    protocol = read(DIRECTORY/'protocol.json')
    assert sha(PARENT/'protocol.json') == protocol['parent_protocol_sha256']
    assert all(sha(ROOT/p) == h for p, h in protocol['sources'].items())
    workers = read(DIRECTORY/'workers.json')
    cold = workers[0]
    folder = ROOT/cold['output']
    handles = processes(cold['argv'])
    if len(handles) > 1: raise ValueError('Duplicate cold ablation worker')
    child = None
    if not (folder/'summary.json').exists():
        if not handles:
            if folder.exists() and any(folder.iterdir()):
                raise ValueError('Interrupted output has no live matching worker; inspect without blind restart')
            # The old dispatcher may still launch its declared pending jobs.
            # Wait until those are all launched so only this new dispatcher
            # can consume subsequent free simulation slots.
            while True:
                old = read(PARENT/'status.json')
                if not any(j['status'] == 'pending' for j in old['jobs']) and len(processes()) < 3: break
                time.sleep(10)
            log = open(cold['log'], 'w')
            child = subprocess.Popen(cold['argv'], cwd=ROOT, stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            handles = [child.pid]
        write(DIRECTORY/'cold_worker.json', {'pid': handles[0], 'argv': cold['argv']})
        while processes(cold['argv']): time.sleep(10)
        if child is not None: child.wait()
        if not (folder/'summary.json').exists():
            write(DIRECTORY/'decision.json', {'cold_complete': False, 'remaining_screen_started': False,
                                             'reason': 'Worker terminal without complete artifacts; inspect error'})
            return
    s, m, observations, _ = episode(folder, protocol['options'], protocol['steps'])
    reference = ROOT/protocol['reference_roots']['v22']/'full-building_train_1-fairbanks_1'
    baseline, comfort = compare_inputs(m, observations, reference)
    original = read(ROOT/protocol['parent_cold_verified'])
    original_row = next(r for r in original['complete_rows'] if r['pair'] == ['building_train_1', 'fairbanks_1'])
    gain = 1.-s['score']/baseline
    passes = gain >= protocol['cold_prescreen_gate']['minimum_relative_reduction_vs_v22'] and s['score'] < original_row['candidate']
    write(DIRECTORY/'cold_assessment.json', {'baseline_v22_score': baseline, 'no_pressure_score': s['score'],
          'with_pressure_score': original_row['candidate'], 'relative_reduction_vs_v22': gain,
          'relative_reduction_vs_with_pressure': 1.-s['score']/original_row['candidate'],
          'comfort_delta_vs_v22': s['comfort_loss']-comfort,
          'passes_cold_prescreen_gate': bool(passes), 'raw_sources_exogenous_reward_verified': True,
          'whole_panel_qualification': False})
    if not passes:
        write(DIRECTORY/'decision.json', {'cold_complete': True, 'passes_cold_prescreen_gate': False,
              'remaining_screen_started': False, 'whole_panel_complete': False,
              'started_full_train': False, 'submission_exported': False})
        return
    assert all(sha(ROOT/p) == h for p, h in protocol['sources'].items())
    # Cold episode is complete; explicitly adopt that result instead of
    # launching it twice. Remaining cases keep identical frozen options.
    write(DIRECTORY/'jobs.json', {'maximum_global_active_workers': 3, 'jobs': workers})
    write(DIRECTORY/'status.json', {'active_workers': 0, 'jobs': [
        {**w, 'status': 'complete' if i == 0 else 'pending'} for i, w in enumerate(workers)]})
    argv = [sys.executable, 'scripts/run_v25_detached_queue.py', '--directory', str(DIRECTORY)]
    log = open(DIRECTORY/'dispatcher.log', 'w')
    dispatcher = subprocess.Popen(argv, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
                                  stderr=subprocess.STDOUT, start_new_session=True)
    write(DIRECTORY/'dispatcher_pid.json', {'pid': dispatcher.pid, 'argv': argv})
    dispatcher.wait()
    state = read(DIRECTORY/'status.json')
    if not all(j['status'] == 'complete' for j in state['jobs']):
        write(DIRECTORY/'decision.json', {'cold_complete': True, 'remaining_screen_started': True,
              'whole_panel_complete': False, 'started_full_train': False, 'submission_exported': False})
        return
    subprocess.run([sys.executable, 'scripts/assess_joint_energy.py', '--directory', str(DIRECTORY)],
                   cwd=ROOT, check=True)
    report = read(DIRECTORY/'assessment.json')
    write(DIRECTORY/'decision.json', {'cold_complete': True, 'remaining_screen_started': True,
          'whole_panel_complete': True, 'passes_joint_total_reward_gate': report['passes_joint_total_reward_gate'],
          'started_full_train': False, 'submission_exported': False})


if __name__ == '__main__':
    main()
