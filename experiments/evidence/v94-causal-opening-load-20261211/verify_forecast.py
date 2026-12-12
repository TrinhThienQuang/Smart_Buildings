"""Rebuild V94 forecasts independently from V78 and timestamp-qualified past events."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import sys
import numpy as np
R=Path('/home/sora/Downloads/Smart_Buildings');D=Path(__file__).resolve().parent;V78=R/'experiments/evidence/v78-startup-cooling-guard-20261211'
sys.path[:0]=[str(V78),str(R/'scripts'),str(R)]
from startup_cooling_guard_policy import StartupCoolingGuardPolicy
from assess_predictive_trials import read,write,sha
options=read(R/'experiments/evidence/v32-joint-without-pressure-20261210/protocol.json')['options'];model=read(R/'experiments/evidence/v60-layout-load-recovery-20261211/model.json');expected=read(D/'check.json');rows=[]
for previous in expected['rows']:
 b,w=previous['pair'];meta=read(R/f'results/vacancy-thermal-20261208/full-{b}-{w}/metadata.json');receipt=read(V78/f'train/full-{w}.json');src=Path(receipt['source']);assert sha(src)==previous['source_sha256']==receipt['source_hash']
 with np.load(src) as z:obs,a,d=[z[k] for k in ('observations','actions','discrete')]
 p=StartupCoolingGuardPolicy(meta['meta'],None,meta['config'],recovery_model=model,**options)
 events={1:[],2:[]};raw_errors=[];corrected_errors=[];phases=[]
 for t in range(8640):
  cmd=p.get_action(obs[t]);np.testing.assert_array_equal(cmd['continuous_action'],a[t]);np.testing.assert_array_equal(cmd['discrete_action'],d[t])
  phase=p.startup_session_steps
  if phase not in (1,2):continue
  # The verifier can inspect labels, but only events whose label has already
  # matured may contribute to the forecast at the current issue timestamp.
  eligible=[e for e in events[phase] if e['issue']+2<=t][-3:]
  g,ts,coil=p._physical(cmd,obs[t].astype(float),p.diagnostic['now']);btheta=p.theta[:,1]/1000.;factor=1+btheta*g
  prediction=(p.diagnostic['free']+btheta*(coil+g*ts))/factor
  actual=obs[t+2,p.t_indices].astype(float)*p._zone_std+p._zone_mean
  error=actual-prediction
  if len(eligible)>=2:
   correction=np.clip(np.median(np.stack([e['sample'] for e in eligible]),axis=0),0,2)
   raw_errors.append(error);corrected_errors.append(error-correction/factor);phases.append(phase)
  events[phase].append(dict(issue=t,sample=np.clip(error*factor,-2,2)))
 x=np.concatenate(raw_errors);y=np.concatenate(corrected_errors)
 raw=float(np.sqrt(np.mean(x*x)));corrected=float(np.sqrt(np.mean(y*y)))
 assert len(x)==previous['evaluated_room_calls'] and raw==previous['raw_rmse'] and corrected==previous['corrected_rmse']
 for phase in (1,2):
  xx=np.concatenate([e for e,pp in zip(raw_errors,phases) if pp==phase]);yy=np.concatenate([e for e,pp in zip(corrected_errors,phases) if pp==phase]);rr=previous['phases'][str(phase)]
  assert len(xx)==rr['room_calls'] and float(np.sqrt(np.mean(xx*xx)))==rr['raw_rmse'] and float(np.sqrt(np.mean(yy*yy)))==rr['corrected_rmse']
 row=dict(pair=previous['pair'],exact_reference_commands=8640,raw_and_corrected_forecast_metrics_exact=True,past_issue_plus2_le_current_only=True,room_calls=len(x),source_sha256=sha(src));rows.append(row);print(row,flush=True)
for source,digest in read(D/'manifest.json').items():assert sha(Path(source))==digest,source
write(D/'forecast-verification.json',dict(passes=True,rows=rows,check_sha256=sha(D/'check.json'),script_sha256=sha(Path(__file__)),policy_sha256=sha(D/'policy.py'),scope='Independent forecast metric reconstruction without importing V94 policy, using timestamp-qualified V78 events. Control or Kaggle performance still unverified.'))
