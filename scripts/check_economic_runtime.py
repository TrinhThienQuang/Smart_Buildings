#!/usr/bin/env python3
"""Verify packaged policy replay and official PolicyAgent reset behavior.

RPC transport is stubbed. Recorded-observation replay is not a new rollout.
"""
import abc
import argparse
import ast
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
import types
from typing import Any,cast
import numpy as np
from gymnasium import spaces

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from build_economic_submission import economic_source,transfer_source


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--notebook',type=Path)
    parser.add_argument('--profiles',nargs='+',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--manifest',type=Path,default=ROOT/'experiments/evidence/economic-thermal-20261208/train_candidate.json')
    args=parser.parse_args()
    manifest=json.loads(args.manifest.read_text())
    cfg=json.loads((ROOT/'configs/frozen_adaptive_champion.json').read_text())
    controller=manifest.get('controller_class','EconomicThermalPolicy')
    source=economic_source(controller);gateway=transfer_source(cfg,manifest['options'],controller)
    if args.notebook:
        notebook=json.loads(args.notebook.read_text())
        source=''.join(notebook['cells'][1]['source']);gateway=''.join(notebook['cells'][-1]['source'])
    constants={}
    for node in ast.parse(gateway).body:
        if isinstance(node,ast.Assign):
            for target in node.targets:
                if isinstance(target,ast.Name) and target.id in ('FROZEN_CONFIG','ECONOMIC_OPTIONS'):
                    constants[target.id]=ast.literal_eval(node.value)
    if constants!={'FROZEN_CONFIG':cfg,'ECONOMIC_OPTIONS':manifest['options']}:raise ValueError('Packaged parameters differ')
    module=types.ModuleType('economic_packaging_probe');sys.modules[module.__name__]=module
    exec(compile(source,'<packaged economic controller>','exec'),module.__dict__)
    contract=ROOT/'artifacts/kaggle-contract/smart_buildings_inference_server.py'
    nodes=[n for n in ast.parse(contract.read_text()).body if
           (isinstance(n,ast.ClassDef) and n.name in ('Policy','DefaultPolicy','PolicyAgent')) or
           (isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='BUILDING_META_DATA' for t in n.targets))]
    official=types.ModuleType('economic_official_contract');sys.modules[official.__name__]=official
    official.__dict__.update(abc=abc,np=np,spaces=spaces,Any=Any,cast=cast,RemoteAgent=type('RemoteAgent',(),{}))
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(contract),'exec'),official.__dict__)
    module.__dict__.update(**constants,smart_buildings_inference_server=official)
    adapter=next(n for n in ast.parse(gateway).body if isinstance(n,ast.ClassDef))
    exec(compile(ast.Module(body=[adapter],type_ignores=[]),'<adapter>','exec'),module.__dict__)
    agent=official.PolicyAgent(module.TransferPolicy)
    rows=[]
    for p in args.profiles:
        wall_started=time.monotonic();cpu_started=time.process_time()
        m=json.loads((p/'metadata.json').read_text());meta=m['meta']
        if m['options']!=manifest['options']:raise ValueError('Profile parameters differ')
        policy=getattr(module,controller)(meta,None,cfg,**manifest['options'])
        continuous_changes=0;discrete_changes=0;maximum=0.
        with np.load(p/'trajectory.npz',allow_pickle=False) as x:
            for i,obs in enumerate(x['observations'][:-1]):
                result=policy.get_action(obs)
                delta=float(np.max(np.abs(result['continuous_action']-x['actions'][i]),initial=0))
                continuous_changes+=int(delta!=0);maximum=max(maximum,delta)
                discrete_changes+=int(not np.array_equal(result['discrete_action'],x['discrete'][i]))
            sample=x['observations'][:6].copy();steps=len(x['actions'])
        spec=spaces.Dict({'continuous_action':spaces.Box(-1,1,(meta['n_continuous_action'],),dtype=np.float32),
                          'discrete_action':spaces.Box(0,1,(meta['n_discrete_action'],),dtype=np.int32)})
        reference=getattr(module,controller)(meta,spec,cfg,**manifest['options'])
        first=None
        for i,obs in enumerate(sample):
            result=agent.choose_action(spec,obs,{official.BUILDING_META_DATA:meta} if i==0 else {})
            expected=reference.get_action(obs)
            for k in result:
                if not spec[k].contains(result[k]) or not np.array_equal(result[k],expected[k]):raise ValueError('PolicyAgent action mismatch')
            if i==0:first={k:v.copy() for k,v in result.items()}
        if agent._policy.controller.model_updates==0:raise ValueError('Online state did not persist')
        previous=agent._policy
        result=agent.choose_action(spec,sample[0],{official.BUILDING_META_DATA:meta})
        if agent._policy is previous or agent._policy.controller.model_updates!=0:raise ValueError('Scenario state did not reset')
        if any(not np.array_equal(result[k],first[k]) for k in result):raise ValueError('Reset not reproducible')
        row={'profile':str(p),'steps':steps,'continuous_changed_steps':continuous_changes,
             'discrete_changed_steps':discrete_changes,'max_continuous_delta':maximum,
             'all_actions_exact':continuous_changes==0 and discrete_changes==0,
             'policy_agent_contract':True,'state_persists_and_resets':True,
             'replay_and_contract_cpu_s':time.process_time()-cpu_started,
             'replay_and_contract_wall_s':time.monotonic()-wall_started,
             'trajectory_sha256':sha(p/'trajectory.npz'),'metadata_sha256':sha(p/'metadata.json')}
        rows.append(row);print(json.dumps(row),flush=True)
    report={'scope':'Recorded-observation action replay plus official PolicyAgent with transport stub; not RPC/container evaluation',
            'python':platform.python_version(),'numpy':np.__version__,'contract_sha256':sha(contract),
            'source_sha256':hashlib.sha256(source.encode()).hexdigest(),
            'notebook_sha256':sha(args.notebook) if args.notebook else None,'rows':rows,
            'all_actions_exact':all(r['all_actions_exact'] for r in rows)}
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    if not report['all_actions_exact']:raise ValueError('Packaged source differs from recorded actions')


if __name__=='__main__':main()
