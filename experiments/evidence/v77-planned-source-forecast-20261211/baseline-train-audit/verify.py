import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import json,hashlib,sys,ast,copy
from pathlib import Path
import numpy as np
R=Path('/home/sora/Downloads/Smart_Buildings');D=Path('/tmp/baseline-command-forecast-audit');sys.path.insert(0,str(R))
from smart_buildings.learning.aligned_band_policy import AlignedBandPolicy
read=lambda f:json.loads(Path(f).read_text())
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
report=read(D/'report.json');assert all(sha(f)==h for f,h in report['sources'].items())
parent=read(R/'experiments/evidence/v35-controlled-excitation-20261211/protocol.json');ref=R/parent['reference_profile'];meta=read(ref/'metadata.json')
p=AlignedBandPolicy(meta['meta'],None,meta['config'],**parent['options'])
with np.load(ref/'trajectory.npz') as z:o,a,d=z['observations'],z['actions'],z['discrete']
origins=[216,468,564,852,1140];rows=[]
for t in range(max(origins)+1):
 prior=p.history[-1] if p.history else None
 cmd=p.get_action(o[t]);np.testing.assert_array_equal(cmd['continuous_action'],a[t]);np.testing.assert_array_equal(cmd['discrete_action'],d[t])
 if t not in origins:continue
 family='v45' if t in (216,468) else 'v35';file=D/f'{family}-{t}.npz'
 with np.load(file) as z:s={k:z[k] for k in z.files}
 measured=o[t,p.t_indices].astype(float)*p._zone_std+p._zone_mean
 g,ts,coil=p._physical(prior[0],prior[1],measured);oldq=coil+g*(ts-p.diagnostic['now'])
 for actual,key in ((p.diagnostic['now'],'initial_now'),(p.theta,'initial_theta'),(oldq,'initial_previous_net_q'),(p.diagnostic['now']-measured,'initial_delta')):
  np.testing.assert_array_equal(actual,s[key])
 folder=R/(f'experiments/evidence/v45-orthogonal-spatial-20261211/origin-{t}' if family=='v45' else f'results/v35-controlled-excitation-20261211/origin-{t}')
 with np.load(folder/'baseline.npz') as z:raw={k:z[k] for k in z.files}
 n=len(s['arx_end']);actual_T=raw['observations'][:,p.t_indices].astype(float)*p._zone_std+p._zone_mean
 np.testing.assert_array_equal(s['actual_end'],actual_T[2:n+2]);np.testing.assert_array_equal(s['actual_start'],actual_T[1:n+1])
 state=s['initial_now'].copy();change=s['initial_delta'].copy();oldq=s['initial_previous_net_q'].copy();aa,bb,cc=s['initial_theta'].T
 output=[];power=[]
 for j in range(n):
  action=dict(continuous_action=raw['actions'][j],discrete_action=raw['discrete'][j])
  gg,tt,qq=p._physical(action,s['initial_obs'],state)
  # Independently isolate end-temperature from implicit input power equation.
  unforced=state+aa*change+cc-bb*oldq/1000
  end=(unforced+bb*(qq+gg*tt)/1000)/(1+bb*gg/1000)
  qnew=qq+gg*(tt-end)
  output.append(end.copy());power.append(np.stack((qq,gg*(tt-end)))/1000)
  change=end-state;state=end;oldq=qnew
 np.testing.assert_allclose(np.asarray(output),s['arx_end'],rtol=0,atol=1e-10)
 np.testing.assert_allclose(np.asarray(power),s['arx_power_kw'],rtol=0,atol=1e-10)
 # Execute only pure frozen forecast helper. Labels and future sensors are
 # deliberately absent from its namespace except poisoned arrays.
 module=ast.parse((D/'run.py').read_text());module.body=[node for node in module.body if isinstance(node,ast.FunctionDef) and node.name=='predict']
 namespace=dict(np=np,p=p);exec(compile(module,str(D/'run.py'),'exec'),namespace)
 initial={key.removeprefix('initial_'):value for key,value in s.items() if key.startswith('initial_')}
 for method in ('arx','linear'):
  expected=namespace['predict'](raw,n,initial,method)
  for fill in (-1234.,1234.):
   altered=copy.deepcopy(raw);altered['observations'][1:]=fill
   poisoned=namespace['predict'](altered,n,initial,method)
   for key in expected:np.testing.assert_array_equal(expected[key],poisoned[key])
 for method in ('arx','linear'):
  for h in (6,12):
   err=s[method+'_end'][:h]-s['actual_end'][:h]
   row=next(r for r in report['rows'] if r['origin']==t)['metrics'][method][str(h)]['temperature']
   np.testing.assert_equal(row['rmse'],np.sqrt(np.mean(err**2)))
 rows.append(dict(family=family,origin=t,source_state_exact=True,forecast_recurrence_max_error=float(abs(np.asarray(output)-s['arx_end']).max()),future_sensor_mutations_bitwise_invariant=True,steps=n))
assert all(sha(f)==h for f,h in report['sources'].items())
verification=dict(rows=rows,parent_action_replays=max(origins)+1,all_origin_now_theta_delta_and_q_tminus1_exact=True,first6_12_metrics_rebuilt=True,report_sha256=sha(D/'report.json'),worker_sha256=sha(D/'run.py'),verifier_sha256=sha(Path(__file__)),same_prescribed_commands_and_issue_held_exogenous=True,held_branch_labels_read=False)
(D/'verification.json').write_text(json.dumps(verification,indent=2))
seal={f.name:sha(f) for f in D.iterdir() if f.is_file() and f.name!='terminal-hashes.json'};(D/'terminal-hashes.json').write_text(json.dumps(seal,indent=2))
print(json.dumps(verification,indent=2))
