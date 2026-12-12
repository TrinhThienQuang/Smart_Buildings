"""Exercise the archived official PolicyAgent reset path with a transport stub."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import abc,ast,importlib.util,json,hashlib,sys
from pathlib import Path
from typing import Any,cast
import numpy as np
from gymnasium import spaces
R=Path('/home/sora/Downloads/Smart_Buildings');D=Path(__file__).resolve().parent;V78=D.parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_text())
for path,digest in read(D/'source-manifest.json').items():assert sha(Path(path))==digest,path
spec=importlib.util.spec_from_file_location('standalone_agent_core',D/'standalone_core.py');core=importlib.util.module_from_spec(spec);sys.modules[spec.name]=core;spec.loader.exec_module(core)
contract=R/'artifacts/kaggle-contract/smart_buildings_inference_server.py';tree=ast.parse(contract.read_text());selected=[]
for node in tree.body:
 if isinstance(node,ast.ClassDef) and node.name in ('Policy','DefaultPolicy','PolicyAgent'):selected.append(node)
 elif isinstance(node,ast.Assign) and any(isinstance(target,ast.Name) and target.id=='BUILDING_META_DATA' for target in node.targets):selected.append(node)
class RemoteAgent:
 def __init__(self):pass
namespace=dict(abc=abc,Any=Any,cast=cast,np=np,spaces=spaces,RemoteAgent=RemoteAgent)
exec(compile(ast.fix_missing_locations(ast.Module(body=selected,type_ignores=[])),str(contract),'exec'),namespace)
constructed=[]
class TransferPolicy(namespace['Policy']):
 def __init__(self,metadata,action_spec):
  super().__init__(metadata,action_spec);self.controller=core.make_policy(metadata,action_spec);constructed.append(self)
 def get_action(self,observation):return self.controller.get_action(observation)
agent=namespace['PolicyAgent'](TransferPolicy)
try:agent.choose_action(spaces.Dict({}),np.zeros(1),{})
except RuntimeError:missing_metadata_rejected=True
else:raise AssertionError('Missing first metadata was accepted')
rows=[]
for b,w,steps in [('building_train_1','fairbanks_1',2880),('building_train_2','singapore_1',1152),('building_train_8','singapore_7',1152),('building_train_1','fairbanks_1',288)]:
 meta=read(R/f'results/vacancy-thermal-20261208/full-{b}-{w}/metadata.json')['meta']
 for key in ['floor_plan','zone_map']:meta[key]=np.asarray(meta[key],dtype=np.int32)
 receipt=read(V78/(f'transfer/dev-{w}-candidate.json' if b=='building_train_8' else f'train/full-{w}.json'));src=Path(receipt['source']);assert sha(src)==receipt.get('sha256',receipt.get('source_hash'))
 with np.load(src) as z:obs,a,d=[z[k] for k in ('observations','actions','discrete')]
 space=spaces.Dict(dict(continuous_action=spaces.Box(-1.,1.,shape=(meta['n_continuous_action'],),dtype=np.float32),discrete_action=spaces.Box(0,1,shape=(meta['n_discrete_action'],),dtype=np.int32)))
 previous=agent._policy
 for t in range(steps):
  result=agent.choose_action(space,obs[t],{namespace['BUILDING_META_DATA']:meta} if t==0 else {})
  for key,expected in [('continuous_action',a[t]),('discrete_action',d[t])]:assert space[key].contains(result[key]);np.testing.assert_array_equal(result[key],expected)
 assert agent._policy is not previous
 rows.append(dict(pair=[b,w],exact_agent_commands=steps,native_floor_arrays=True,fresh_policy=True,source_sha256=sha(src)));print(rows[-1],flush=True)
assert len(constructed)==4
report=dict(passes=True,rows=rows,missing_initial_metadata_rejected=missing_metadata_rejected,contract_sha256=sha(contract),core_sha256=sha(D/'standalone_core.py'),script_sha256=sha(Path(__file__)),numpy=np.__version__,scope='Archived official PolicyAgent.choose_action with RemoteAgent transport stub and real gymaction spaces. Checks metadata-once, native arrays, changing dimensions, fresh scenario state and exact commands. Not an actual RPC/container/Kaggle execution.')
(D/'agent-contract.json').write_text(json.dumps(report,indent=2)+'\n')
