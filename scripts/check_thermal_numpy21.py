#!/usr/bin/env python3
"""Replay a recorded month under Kaggle's NumPy version without altering .venv."""
from pathlib import Path
import sys

sys.path.insert(0,'/tmp/smart-buildings-numpy21')
import numpy as np
import hashlib
import json
import platform
import types
import argparse
import ast

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from build_thermal_submission import standalone_source


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--notebook',type=Path)
    args=parser.parse_args()
    if np.__version__!='2.1.3':raise ValueError('Requires isolated NumPy2.1.3')
    module=types.ModuleType('thermal_numpy21_probe')
    sys.modules[module.__name__]=module
    source=standalone_source()
    if args.notebook:
        notebook=json.loads(args.notebook.read_text())
        source=''.join(notebook['cells'][1]['source'])
    exec(compile(source,'<standalone notebook source>','exec'),module.__dict__)
    folder=ROOT/'artifacts/thermal-profile/load-v2-full-phoenix5'
    meta=json.loads((folder/'metadata.json').read_text())
    cfg=json.loads((ROOT/'configs/frozen_adaptive_champion.json').read_text())
    controller=module.ThermalLoadPolicy
    if args.notebook:
        gateway=''.join(notebook['cells'][-1]['source'])
        tree=ast.parse(gateway)
        stored_cfg=next(n.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='FROZEN_CONFIG' for t in n.targets))
        if ast.literal_eval(stored_cfg)!=cfg:raise ValueError('Notebook config differs')
        if 'self.controller=FastThermalLoadPolicy(' in gateway:controller=module.FastThermalLoadPolicy
    policy=controller(meta,None,cfg,variant='load_v2')
    changes=0;max_delta=0.;discrete_changes=0
    with np.load(folder/'trajectory.npz',allow_pickle=False) as arrays:
        if len(arrays['actions'])!=8640:raise ValueError('Full recorded month required')
        for i,obs in enumerate(arrays['observations'][:-1]):
            result=policy.get_action(obs)
            delta=np.abs(result['continuous_action']-arrays['actions'][i]).max(initial=0)
            max_delta=max(max_delta,float(delta))
            changes+=int(delta!=0)
            discrete_changes+=int(not np.array_equal(result['discrete_action'],arrays['discrete'][i]))
            if (i+1)%1440==0:print(f'NUMPY21_REPLAY {i+1}/8640 max_delta={max_delta} discrete_changes={discrete_changes}',flush=True)
    receipt={'scope':'Recorded-observation action replay, not a new closed-loop Kaggle rollout',
             'python':platform.python_version(),'numpy':np.__version__,
             'original_profile_numpy':meta['packages']['numpy'],
             'standalone_sha256':hashlib.sha256(source.encode()).hexdigest(),
             'steps':8640,'continuous_changed_steps':changes,'max_continuous_delta':max_delta,
             'discrete_changed_steps':discrete_changes,'all_actions_exact':changes==0 and discrete_changes==0,
             'notebook_sha256':hashlib.sha256(args.notebook.read_bytes()).hexdigest() if args.notebook else None}
    name='numpy21_submission_replay.json' if args.notebook else 'numpy21_replay.json'
    (ROOT/'experiments/evidence/thermal-controller'/name).write_text(json.dumps(receipt,indent=2))
    print(json.dumps(receipt,indent=2),flush=True)


if __name__=='__main__':main()
