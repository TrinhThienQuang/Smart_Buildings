import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json,sys,ast,datetime,hashlib,holidays
from pathlib import Path
import numpy as np
R=Path('/home/sora/Downloads/Smart_Buildings');D=Path('/tmp/cost-normalization-audit')
# Extract definitions only. Do not execute the rollout work in run.py.
script=D/'run.py';tree=ast.parse(script.read_text());nodes=[]
for node in tree.body:
 if isinstance(node,(ast.Import,ast.ImportFrom,ast.FunctionDef)):nodes.append(node)
 elif isinstance(node,ast.Assign):
  names=[x.id for x in node.targets if isinstance(x,ast.Name)]
  if any(x in ('R','D','el','ga','co','pe','ce','pg','cg') for x in names):nodes.append(node)
ns={'sources':{}};exec(compile(ast.Module(body=nodes,type_ignores=[]),str(script),'exec'),ns)
rows=[]
for w in ('fairbanks_1','phoenix_5'):
 f=R/f'results/vacancy-thermal-20261208/full-building_train_1-{w}/metadata.json';m=ns['read'](f);vals=ns['configuration'](m)
 N,A,slope,ec,gc=ns['factors'](m,vals)
 start=datetime.datetime.fromisoformat(vals['start_timestamp']);cal=holidays.US()
 expected=[]
 for t in range(8640):
  stamp=start+datetime.timedelta(minutes=5*(t+1));daytype=int(not(stamp.weekday()<5 and stamp.date() not in cal))
  expected.append([ec[stamp.month-1,daytype,stamp.hour],gc[stamp.month-1,daytype,stamp.hour]])
 expected=np.asarray(expected)
 f=R/f'results/v23-audit-20261209/full-{w}/diagnostics.npz'
 with np.load(f) as z:loss,power,heat=[z[k] for k in ('loss_components','actual_power_w','heat_balance')]
 electricity=power[:,:3].sum(1);actual_e=np.divide(loss[:,1:4].sum(1),electricity,out=np.zeros(8640),where=electricity>1)
 actual_g=np.divide(loss[:,4],heat[:,0],out=np.zeros(8640),where=heat[:,0]>1)
 eerr=np.max(abs(actual_e[electricity>1]-expected[electricity>1,0]));gerr=np.max(abs(actual_g[heat[:,0]>1]-expected[heat[:,0]>1,1]),initial=0.)
 rows.append(dict(weather=w,max_electric_coefficient_abs_error=float(eerr),max_gas_coefficient_abs_error=float(gerr),audit_sha256=ns['sha'](f)))
print(rows)
(D/'price_verification.json').write_text(json.dumps({'rows':rows,'all_prices_match':all(max(r['max_electric_coefficient_abs_error'],r['max_gas_coefficient_abs_error'])<1e-12 for r in rows)},indent=2))
