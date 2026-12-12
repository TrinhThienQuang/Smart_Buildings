#!/usr/bin/env python3
"""Exercise the official PolicyAgent reset path without RPC/container claims."""
import abc
import ast
import hashlib
import json
from pathlib import Path
import sys
import types
import argparse
from typing import Any,cast
import numpy as np
from gymnasium import spaces

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from build_thermal_submission import standalone_source,transfer_source
from smart_buildings.learning.thermal_load_policy import ThermalLoadPolicy


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--notebook',type=Path)
    args=parser.parse_args()
    contract=ROOT/'artifacts/kaggle-contract/smart_buildings_inference_server.py'
    tree=ast.parse(contract.read_text())
    nodes=[node for node in tree.body if isinstance(node,ast.ClassDef)
           and node.name in ('Policy','DefaultPolicy','PolicyAgent')]
    nodes += [node for node in tree.body if isinstance(node,ast.Assign)
              and any(isinstance(t,ast.Name) and t.id=='BUILDING_META_DATA' for t in node.targets)]
    official=types.ModuleType('official_smart_buildings_contract_probe')
    official.__dict__.update(abc=abc,np=np,spaces=spaces,Any=Any,cast=cast,RemoteAgent=type('RemoteAgent',(),{}))
    sys.modules[official.__name__]=official
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(contract),'exec'),official.__dict__)
    cfg=json.loads((ROOT/'configs/frozen_adaptive_champion.json').read_text())
    module=types.ModuleType('thermal_notebook_contract_probe')
    sys.modules[module.__name__]=module
    core=standalone_source();gateway=transfer_source(cfg)
    if args.notebook:
        notebook=json.loads(args.notebook.read_text())
        core=''.join(notebook['cells'][1]['source'])
        gateway=''.join(notebook['cells'][-1]['source'])
        stored_cfg=next(n.value for n in ast.parse(gateway).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='FROZEN_CONFIG' for t in n.targets))
        if ast.literal_eval(stored_cfg)!=cfg:raise ValueError('Notebook config differs')
    exec(compile(core,'<notebook controller>','exec'),module.__dict__)
    module.__dict__.update(FROZEN_CONFIG=cfg,smart_buildings_inference_server=official)
    adapter=next(n for n in ast.parse(gateway).body if isinstance(n,ast.ClassDef))
    exec(compile(ast.Module(body=[adapter],type_ignores=[]),'<notebook adapter>','exec'),module.__dict__)
    agent=official.PolicyAgent(module.TransferPolicy)
    checks=[]
    for tag in ('load-v2-full-phoenix5','load-v2-full-singapore1'):
        folder=ROOT/'artifacts/thermal-profile'/tag
        meta=json.loads((folder/'metadata.json').read_text())
        with np.load(folder/'trajectory.npz',allow_pickle=False) as arrays:
            observations=arrays['observations'][:6].copy()
        spec=spaces.Dict({'continuous_action':spaces.Box(-1,1,(meta['n_continuous_action'],),dtype=np.float32),
                          'discrete_action':spaces.Box(0,1,(meta['n_discrete_action'],),dtype=np.int32)})
        previous=agent._policy
        reference=ThermalLoadPolicy(meta,spec,cfg,variant='load_v2')
        first_action=None
        for i,obs in enumerate(observations):
            result=agent.choose_action(spec,obs,{official.BUILDING_META_DATA:meta} if i==0 else {})
            expected=reference.get_action(obs)
            for key,dtype in (('continuous_action',np.float32),('discrete_action',np.int32)):
                if result[key].dtype!=dtype or result[key].shape!=spec[key].shape or not spec[key].contains(result[key]):
                    raise ValueError('Gateway shape/dtype/bounds contract failed')
                if not np.array_equal(result[key],expected[key]):raise ValueError('Standalone/module action parity failed')
            if i==0:
                if agent._policy is previous:raise ValueError('Scenario metadata did not reset policy')
                first_action={k:v.copy() for k,v in result.items()}
        if agent._policy.controller.model_updates==0:raise ValueError('State did not persist between turns')
        old=agent._policy
        repeated=agent.choose_action(spec,observations[0],{official.BUILDING_META_DATA:meta})
        if agent._policy is old or agent._policy.controller.model_updates!=0:
            raise ValueError('Online model leaked across scenarios')
        for key in repeated:
            if not np.array_equal(repeated[key],first_action[key]):raise ValueError('Reset was not reproducible')
        checks.append({'profile':tag,'action_shape':{k:list(v.shape) for k,v in repeated.items()},
                       'turns':6,'exact_parity':True,'state_persisted':True,'scenario_reset':True})
    receipt={'scope':'Official PolicyAgent.choose_action with RemoteAgent transport stub; not an RPC/container end-to-end test',
             'contract_source':'Kaggle competition Data / kaggle_evaluation/smart_buildings_inference_server.py',
             'contract_sha256':hashlib.sha256(contract.read_bytes()).hexdigest(),
             'standalone_sha256':hashlib.sha256(core.encode()).hexdigest(),'checks':checks,
             'notebook_sha256':hashlib.sha256(args.notebook.read_bytes()).hexdigest() if args.notebook else None}
    name='submission_contract_check.json' if args.notebook else 'contract_check.json'
    output=ROOT/'experiments/evidence/thermal-controller'/name
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(receipt,indent=2))
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':main()
