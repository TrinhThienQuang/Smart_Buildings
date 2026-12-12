#!/usr/bin/env python3
"""Verify the optional vectorized implementation as full reference runs finish."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/evidence/thermal-controller'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    frozen={p:sha(ROOT/p) for p in ('smart_buildings/learning/thermal_load_policy.py',
            'smart_buildings/learning/thermal_fast_policy.py','scripts/check_thermal_fast.py')}
    completed={}
    while True:
        if frozen!={p:sha(ROOT/p) for p in frozen}:raise ValueError('Equivalence implementation changed')
        folders=sorted((ROOT/'artifacts/thermal-profile').glob('load-v2-full-*'))
        folders+=sorted((ROOT/'artifacts/thermal-paired-v1/episodes').glob('*__load_v2'))
        for folder in folders:
            if not (folder/'summary.json').exists():continue
            if not json.loads((folder/'summary.json').read_text()).get('full_horizon'):continue
            if str(folder) in completed:continue
            proof=OUT/('fast-replay-'+folder.name+'.json')
            if proof.exists():
                old=json.loads(proof.read_text());rows=old.get('rows',[])
                if (old.get('reference_sha256')==frozen['smart_buildings/learning/thermal_load_policy.py']
                    and old.get('optimized_sha256')==frozen['smart_buildings/learning/thermal_fast_policy.py']
                    and len(rows)==1 and rows[0].get('exact_all_actions')
                    and rows[0].get('trajectory_sha256')==sha(folder/'trajectory.npz')
                    and rows[0].get('metadata_sha256')==sha(folder/'metadata.json')):
                    completed[str(folder)]=str(proof);continue
            with open(folder/'fast_replay.log','w') as log:
                subprocess.run([sys.executable,str(ROOT/'scripts/check_thermal_fast.py'),str(folder)],
                               cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
            completed[str(folder)]=str(proof)
            print(json.dumps({'exact_month_replay':folder.name,'completed_profiles':len(completed)}),flush=True)
        (OUT/'fast_equivalence_index.json').write_text(json.dumps({'sources':frozen,'profiles':completed,
                  'scope':'No score/model change; optional vectorization must match all recorded actions'},indent=2))
        report=ROOT/'artifacts/thermal-paired-v1/development_report.json'
        if report.exists() and len(completed)==15:
            print('ALL15_TRAIN_AND_DEVELOPMENT_CANDIDATE_REPLAYS_EXACT',flush=True)
            return
        time.sleep(10)


if __name__=='__main__':main()
