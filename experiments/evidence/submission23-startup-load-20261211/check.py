"""Short notebook syntax, standalone action and adapter checks; no score inference."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[name]='1'
from pathlib import Path
import ast,json,hashlib,sys,types,platform
import numpy as np
R=Path('/home/sora/Downloads/Smart_Buildings');D=Path(__file__).resolve().parent;V78=R/'experiments/evidence/v78-startup-cooling-guard-20261211'
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
manifest=read(D/'build-manifest.json');notebook=Path(manifest['notebook']);assert sha(notebook)==manifest['notebook_sha256'];nb=read(notebook)
assert nb['nbformat']==4 and len(nb['cells'])==4
for cell in nb['cells']:
 if cell['cell_type']=='code':compile(''.join(cell['source']),cell['id'],'exec');assert cell['outputs']==[] and cell['execution_count'] is None
try:
 import nbformat
except ImportError:format_check='JSON structure and compiled Python cells'
else:nbformat.validate(nbformat.from_dict(nb));format_check='nbformat.validate'
source=''.join(nb['cells'][2]['source']);gateway=''.join(nb['cells'][3]['source'])
assert hashlib.sha256(source.encode()).hexdigest()==manifest['controller_sha256']
assert hashlib.sha256(gateway.encode()).hexdigest()==manifest['gateway_sha256']
module=types.ModuleType('submission23_controller');sys.modules[module.__name__]=module;exec(compile(source,'notebook_controller','exec'),module.__dict__)
rows=[]
for b,w in [('building_train_1','fairbanks_1'),('building_train_2','singapore_1'),('building_train_7','atlanta_8')]:
 meta=read(R/f'results/vacancy-thermal-20261208/full-{b}-{w}/metadata.json')['meta']
 for key in ['floor_plan','zone_map']:meta[key]=np.asarray(meta[key],dtype=np.int32)
 ref=read(V78/(f'transfer/dev-{w}-candidate.json' if b=='building_train_7' else f'train/full-{w}.json'));raw=Path(ref['source']);assert sha(raw)==ref.get('sha256',ref.get('source_hash'))
 with np.load(raw) as z:obs,a,d=[z[k] for k in ('observations','actions','discrete')]
 disabled=module.make_policy(meta,opening_load_compensation=False,startup_heating_guard=False);enabled=module.make_policy(meta);initial=[]
 for t in range(1152):
  off=disabled.get_action(obs[t]);np.testing.assert_array_equal(off['continuous_action'],a[t]);np.testing.assert_array_equal(off['discrete_action'],d[t])
  before_open=enabled.opening_load_zone_calls;before_heat=enabled.heating_guard_zone_calls;cmd=enabled.get_action(obs[t]);aa,dd=cmd['continuous_action'],cmd['discrete_action']
  assert aa.dtype==np.float32 and dd.dtype==np.int32
  assert aa.shape==(meta['n_continuous_action'],) and dd.shape==(meta['n_discrete_action'],)
  assert np.isfinite(aa).all() and (abs(aa)<=1).all() and np.isin(dd,[0,1]).all()
  if enabled.opening_load_zone_calls>before_open:assert enabled.startup_session_steps in (1,2) and enabled.opening_load_ready
  if enabled.heating_guard_zone_calls>before_heat:assert enabled.last_presence is not None and enabled.observed_vacant and 1<=enabled.startup_session_steps<=12
  if t<24:initial.append({k:v.copy() for k,v in cmd.items()})
 counts=dict(opening=enabled.opening_load_zone_calls,heating=enabled.heating_guard_zone_calls)
 enabled.reset();assert enabled.opening_load_tick==0 and len(enabled.opening_load_pending)==0 and enabled.heating_guard_zone_calls==0 and enabled.last_presence is None
 for t,expected in enumerate(initial):
  cmd=enabled.get_action(obs[t])
  for key in expected:np.testing.assert_array_equal(cmd[key],expected[key])
 # Execute the exact notebook adapter class, without starting an RPC server.
 class PolicyBase:
  def __init__(self,metadata,space):self.building_meta_data=metadata;self.action_spec=space
 namespace=dict(sb_server=types.SimpleNamespace(Policy=PolicyBase),make_policy=module.make_policy)
 nodes=[node for node in ast.parse(gateway).body if isinstance(node,ast.ClassDef) and node.name=='TransferPolicy']
 exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),'notebook_adapter','exec'),namespace)
 wrapper=namespace['TransferPolicy'](meta,None);fresh=module.make_policy(meta)
 for t in range(24):
  wrapped=wrapper.get_action(obs[t]);direct=fresh.get_action(obs[t])
  for key in direct:np.testing.assert_array_equal(wrapped[key],direct[key])
 row=dict(pair=[b,w],disabled_exact_v78_commands=1152,enabled_valid_commands=1152,reset_exact_commands=24,adapter_exact_commands=24,activation_counts=counts);rows.append(row);print(row,flush=True)
assert any(row['activation_counts']['opening']>0 for row in rows) and any(row['activation_counts']['heating']>0 for row in rows)
for path,digest in manifest['sources'].items():assert sha(Path(path))==digest,path
assert sha(notebook)==manifest['notebook_sha256']
result=dict(passes=True,rows=rows,python=platform.python_version(),numpy=np.__version__,format_check=format_check,notebook_sha256=sha(notebook),source_sha256=manifest['controller_sha256'],script_sha256=sha(Path(__file__)),mro=[c.__name__ for c in module.SubmissionThermalPolicy.__mro__],scope='Short assembly/standalone/shape/reset/adapter checks on saved participant observations, not a new physical rollout, complete panel, real RPC or Kaggle score. User explicitly requested candidate notebook now.')
(D/'verification.json').write_text(json.dumps(result,indent=2)+'\n');print('Notebook candidate checks passed',flush=True)
