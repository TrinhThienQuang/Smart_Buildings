"""Exercise the notebook adapter and the archived local policy contract, without network transport."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import ast, abc, json, hashlib, types, sys
from typing import Any,cast
from pathlib import Path
import numpy as np
from gymnasium import spaces
D=Path(__file__).resolve().parent
root=D.parents[2]
src=root/'artifacts/kaggle-contract/smart_buildings_inference_server.py'
target=Path(sys.argv[1]) if len(sys.argv)>1 else D/'final/draft.ipynb'
b=json.loads(target.read_text())
orig=json.loads((root/'notebooks/thermal_control/24_submit_adaptive_opening.ipynb').read_text())
assert b['cells'][-1]['source']==orig['cells'][-1]['source']
assert '\n\n'.join(''.join(c['source']) for c in b['cells'] if 'controller' in c['metadata'].get('tags',[]))+'\n'==(D/'final/controller.py').read_text()
assert b['nbformat']==4 and b['nbformat_minor']==5
ns={}
for cell in b['cells'][:-1]:
    if cell['cell_type']=='code':exec(compile(''.join(cell['source']),cell['id'],'exec',dont_inherit=True),ns)
scope=dict(abc=abc,Any=Any,cast=cast,np=np,spaces=spaces,RemoteAgent=object,BUILDING_META_DATA='building_meta_data')
def classes(text,keys,scope):
    tree=ast.parse(text)
    tree.body=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name in keys]
    exec(compile(tree,'contract','exec'),scope)
classes(src.read_text(),['Policy','DefaultPolicy','PolicyAgent'],scope)
ns['sb_server']=types.SimpleNamespace(Policy=scope['Policy'])
classes(''.join(b['cells'][-1]['source']),['TransferPolicy'],ns)
agent=scope['PolicyAgent'](ns['TransferPolicy'])
rows=[]
for num in (1,2,4,5,7,8):
    folder=next(f for f in sorted((root/'results/vacancy-thermal-20261208').glob('full-building_train_%d-*'%num)) if f.is_dir())
    meta=json.loads((folder/'metadata.json').read_text())['meta']
    space=spaces.Dict({'continuous_action':spaces.Box(-1.,1.,(meta['n_continuous_action'],),dtype=np.float32),'discrete_action':spaces.Box(0,1,(meta['n_discrete_action'],),dtype=np.int32)})
    with np.load(folder/'trajectory.npz') as z:obs=z['observations'][:600]
    for step,x in enumerate(obs):
        act=agent.choose_action(space,x,{'building_meta_data':meta} if step==0 else {})
        assert space.contains(act) and act['continuous_action'].dtype==np.float32 and act['discrete_action'].dtype==np.int32
        if step==0:first=act
    policy=agent._policy.controller
    assert policy.water_steps==len(obs)
    policy.reset()
    again=policy.get_action(obs[0])
    for k in first:assert np.array_equal(first[k],again[k])
    row=dict(building=num,steps=len(obs),zones=len(policy.zones),AHUs=policy.n_ahu,reset_exact=True)
    rows.append(row);print(row,flush=True)
out=dict(notebook_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),controller_exact=True,
         local_contract_only=True,kaggle_gateway_cell_unchanged=True,tests=rows)
(D/'final/contract.json').write_text(json.dumps(out,indent=2)+'\n')
