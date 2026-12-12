"""Independent timestamp-qualified preparation forecast reconstruction from V78."""
import os,select
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import sys
import numpy as np
R=Path('/home/sora/Downloads/Smart_Buildings');D=Path(__file__).resolve().parent;V78=R/'experiments/evidence/v78-startup-cooling-guard-20261211'
sys.path[:0]=[str(V78),str(R/'scripts'),str(R)]
from startup_cooling_guard_policy import StartupCoolingGuardPolicy
from assess_predictive_trials import read,write,sha
workers=[]
for path in Path('/proc').iterdir():
 if not path.name.isdigit():continue
 try:args=(path/'cmdline').read_bytes().split(b'\0')
 except (FileNotFoundError,PermissionError,ProcessLookupError):continue
 if len(args)>1 and Path(args[0].decode(errors='ignore')).name.startswith('python') and args[1].endswith(b'v95-preparation-load-calibration-20261211/check_launcher.py'):workers.append(int(path.name))
assert len(workers)<=1
for pid in workers:
 handle=os.pidfd_open(pid);print('Waiting confirmed V95preflight',pid,flush=True)
 while not select.select([handle],[],[],30)[0]:pass
 os.close(handle)
expected=read(D/'check.json');assert expected['technical_passes']
options=read(R/'experiments/evidence/v32-joint-without-pressure-20261210/protocol.json')['options'];model=read(R/'experiments/evidence/v60-layout-load-recovery-20261211/model.json');rows=[]
for old in expected['rows']:
 b,w=old['pair'];meta=read(R/f'results/vacancy-thermal-20261208/full-{b}-{w}/metadata.json');receipt=read(V78/f'train/full-{w}.json');src=Path(receipt['source']);assert sha(src)==old['source_sha256']==receipt['source_hash']
 with np.load(src) as z:obs,a,d=[z[k] for k in ('observations','actions','discrete')]
 p=StartupCoolingGuardPolicy(meta['meta'],None,meta['config'],recovery_model=model,**options);events={};raw_errors=[];corrected_errors=[];eligible=0
 for t in range(8640):
  cmd=p.get_action(obs[t]);np.testing.assert_array_equal(cmd['continuous_action'],a[t]);np.testing.assert_array_equal(cmd['discrete_action'],d[t]);assert p.risk_step==t+1
  if not p.preparing:continue
  steps=int(np.rint(p.remaining_hours*12.))
  if not 1<=steps<=36:continue
  gap=0 if p.last_presence is None else 2 if t-p.last_presence>=432 else 1;key=(steps,gap);eligible+=len(p.zones)
  # Match the controller check's maturity horizon: no get_action at tick8640.
  if t+2>=8640:continue
  history=[e for e in events.get(key,[]) if e['issue']+2<=t][-3:]
  g,ts,coil=p._physical(cmd,obs[t].astype(float),p.diagnostic['now']);bb=p.theta[:,1]/1000.;factor=1+bb*g;prediction=(p.diagnostic['free']+bb*(coil+g*ts))/factor
  actual=obs[t+2,p.t_indices].astype(float)*p._zone_std+p._zone_mean;error=actual-prediction
  if len(history)>=2:
   correction=np.clip(np.median(np.stack([e['sample'] for e in history]),axis=0),-2,2);raw_errors.append(error);corrected_errors.append(error-correction/factor)
  events.setdefault(key,[]).append(dict(issue=t,sample=np.clip(error*factor,-2,2)))
 x=np.concatenate(raw_errors);y=np.concatenate(corrected_errors)
 assert len(x)==old['evaluated_room_calls'] and eligible==old['eligible_room_calls']
 assert float(np.sum(x*x))==old['raw_sse'] and float(np.sum(y*y))==old['corrected_sse']
 assert float(np.sqrt(np.mean(x*x)))==old['raw_rmse'] and float(np.sqrt(np.mean(y*y)))==old['corrected_rmse']
 row=dict(pair=[b,w],exact_reference_commands=8640,forecast_metrics_exact=True,coverage_exact=True,past_issue_plus2_le_current_only=True,room_calls=len(x),source_sha256=sha(src));rows.append(row);print(row,flush=True)
for source,digest in read(D/'manifest.json').items():assert sha(Path(source))==digest,source
write(D/'forecast-verification.json',dict(passes=True,rows=rows,check_sha256=sha(D/'check.json'),script_sha256=sha(Path(__file__)),policy_sha256=sha(D/'policy.py'),scope='Independent V78event replay, exact metric/coverage and timestamp reconstruction without importing V95. Current/future labels are grader-only and cannot enter the deployed policy. No score inference.'))
