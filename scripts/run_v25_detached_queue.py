#!/usr/bin/env python3
"""Run declared experiments as existing workers free CPU slots."""
import json
import fcntl
import argparse
from pathlib import Path
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / 'experiments/evidence/v25-detached-20261210'


def active_workers():
    total = 0
    declared = {Path(j['argv'][1]).name for j in json.loads((DIRECTORY / 'jobs.json').read_text())['jobs']}
    for folder in Path('/proc').iterdir():
        if not folder.name.isdigit():
            continue
        try:
            parts = (folder / 'cmdline').read_bytes().decode().split('\0')
            if (len(parts) > 1 and 'python' in Path(parts[0]).name
                and Path(parts[1]).name in declared | {'run_deep_heating.py', 'run_ensemble_thermal.py',
                    'run_v22_reference.py', 'replay_plant_audit.py', 'run_bias_thermal.py',
                    'run_thermal_stress.py'}):
                total += 1
        except (OSError, UnicodeError):
            continue
    return total


def matching_worker(job):
    """Adopt a surviving worker after dispatcher restart; exact argv only."""
    matches = []
    for folder in Path('/proc').iterdir():
        if not folder.name.isdigit():
            continue
        try:
            parts = (folder / 'cmdline').read_bytes().decode().rstrip('\0').split('\0')
            if parts == job['argv']:
                matches.append(int(folder.name))
        except (OSError, UnicodeError):
            continue
    if len(matches) > 1:
        raise RuntimeError('Duplicate worker: ' + job['label'])
    return matches[0] if matches else None


def main():
    global DIRECTORY
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=DIRECTORY)
    args = parser.parse_args()
    DIRECTORY = args.directory.resolve()
    lock = open(DIRECTORY / 'dispatcher.lock', 'w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = json.loads((DIRECTORY / 'jobs.json').read_text())
    jobs = manifest['jobs']
    handles = {}
    status_path = DIRECTORY / 'status.json'
    previous = {j['label']: j for j in json.loads(status_path.read_text())['jobs']} if status_path.exists() else {}
    for job in jobs:
        saved = previous.get(job['label'])
        if saved is not None and saved['argv'] != job['argv']:
            raise ValueError('Declared command changed: ' + job['label'])
        if saved is not None:
            job.update({k: v for k, v in saved.items() if k in ('status', 'pid', 'exit_code')})
        else:
            job['status'] = 'pending'
        pid = matching_worker(job)
        if pid is not None:
            job.update(status='running', pid=pid)
    while True:
        current = json.loads((DIRECTORY / 'jobs.json').read_text())
        known = {j['label']: j for j in jobs}
        for declared in current['jobs']:
            if declared['label'] in known:
                if declared['argv'] != known[declared['label']]['argv']:
                    raise ValueError('Declared command changed')
                known[declared['label']]['priority'] = declared.get('priority', 100)
            else:
                jobs.append({**declared, 'status': 'pending'})
        for index, job in enumerate(jobs):
            if job['status'] == 'running' and index not in handles and matching_worker(job) is None:
                summary = ROOT / job['output'] / 'summary.json'
                job['status'] = 'complete' if summary.exists() else 'failed'
                print(json.dumps({'label': job['label'], 'status': job['status'], 'resumed_worker': True}), flush=True)
        for index, (process, logfile) in list(handles.items()):
            code = process.poll()
            if code is not None:
                logfile.close()
                summary = ROOT / jobs[index]['output'] / 'summary.json'
                jobs[index].update(status='complete' if code == 0 and summary.exists() else 'failed', exit_code=code)
                print(json.dumps({'label': jobs[index]['label'], 'status': jobs[index]['status']}), flush=True)
                del handles[index]
        room = manifest['maximum_global_active_workers'] - active_workers()
        for index, job in sorted(enumerate(jobs), key=lambda item: item[1].get('priority', 100)):
            if room <= 0 or shutil.disk_usage(ROOT).free < 8 * 1024 ** 3:
                break
            if job['status'] != 'pending':
                continue
            out = ROOT / job['output']
            if out.exists() and any(out.iterdir()):
                raise RuntimeError('Refuse existing experiment directory: ' + str(out))
            logfile = open(job['log'], 'w')
            process = subprocess.Popen(job['argv'], cwd=ROOT, stdin=subprocess.DEVNULL, stdout=logfile, stderr=subprocess.STDOUT,
                                       close_fds=True, start_new_session=True)
            handles[index] = (process, logfile)
            job.update(status='running', pid=process.pid)
            print(json.dumps({'label': job['label'], 'status': 'running', 'pid': process.pid}), flush=True)
            room -= 1
        temporary = DIRECTORY / 'status.json.tmp'
        temporary.write_text(json.dumps({'active_workers': active_workers(), 'jobs': jobs}, indent=2) + '\n')
        temporary.replace(DIRECTORY / 'status.json')
        if all(job['status'] in ('complete', 'failed') for job in jobs):
            break
        time.sleep(5)


if __name__ == '__main__':
    main()
