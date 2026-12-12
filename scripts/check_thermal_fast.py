#!/usr/bin/env python3
"""Verify exact month-long action equivalence, then report controller CPU time."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from smart_buildings.learning.thermal_load_policy import ThermalLoadPolicy
from smart_buildings.learning.thermal_fast_policy import FastThermalLoadPolicy


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profiles',nargs='+',type=Path)
    parser.add_argument('--benchmark-steps',type=int,default=0)
    args=parser.parse_args()
    cfg=json.loads((ROOT/'configs/frozen_adaptive_champion.json').read_text())
    rows=[]
    for folder in args.profiles:
        meta=json.loads((folder/'metadata.json').read_text())
        with np.load(folder/'trajectory.npz',allow_pickle=False) as a:
            obs=a['observations'].copy();actions=a['actions'].copy();discrete=a['discrete'].copy()
        if len(actions)!=8640:raise ValueError('Full profile required')
        fast=FastThermalLoadPolicy(meta,None,cfg,variant='load_v2')
        started=time.process_time()
        for i,o in enumerate(obs[:-1]):
            result=fast.get_action(o)
            if (not np.array_equal(result['continuous_action'],actions[i])
                or not np.array_equal(result['discrete_action'],discrete[i])):
                delta=np.abs(result['continuous_action']-actions[i])
                raise ValueError(f'Action differs at {folder} step{i}: max delta={delta.max()} indices={np.flatnonzero(delta).tolist()}')
            if (i+1)%1440==0:print(f'FAST_EXACT {folder.name} {i+1}/8640',flush=True)
        row={'profile':str(folder),'steps':len(actions),'exact_all_actions':True,
             'fast_cpu_s':time.process_time()-started,
             'trajectory_sha256':hashlib.sha256((folder/'trajectory.npz').read_bytes()).hexdigest(),
             'metadata_sha256':hashlib.sha256((folder/'metadata.json').read_bytes()).hexdigest()}
        if args.benchmark_steps:
            timing={}
            for cls in (ThermalLoadPolicy,FastThermalLoadPolicy):
                policy=cls(meta,None,cfg,variant='load_v2')
                started=time.process_time()
                for o in obs[:args.benchmark_steps]:policy.get_action(o)
                timing[cls.__name__]=time.process_time()-started
            row['benchmark_steps']=args.benchmark_steps
            row['timing_cpu_s']=timing
            row['speedup']=timing['ThermalLoadPolicy']/timing['FastThermalLoadPolicy']
        rows.append(row)
        print(json.dumps(row),flush=True)
    receipt={'reference_sha256':hashlib.sha256((ROOT/'smart_buildings/learning/thermal_load_policy.py').read_bytes()).hexdigest(),
             'optimized_sha256':hashlib.sha256((ROOT/'smart_buildings/learning/thermal_fast_policy.py').read_bytes()).hexdigest(),
             'numpy':np.__version__,'scope':'Recorded-observation exact action replay; deterministic simulator equivalence on these trajectories','rows':rows}
    output=ROOT/'experiments/evidence/thermal-controller'/('fast-replay-'+args.profiles[0].name+'.json')
    output.write_text(json.dumps(receipt,indent=2))


if __name__=='__main__':main()
