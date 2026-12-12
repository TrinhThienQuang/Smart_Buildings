"""Trace actual parent bands/forecasts across opening, using future sensors as labels only."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import sys
import numpy as np
R=Path('/home/sora/Downloads/Smart_Buildings');D=Path(__file__).resolve().parent;V78=R/'experiments/evidence/v78-startup-cooling-guard-20261211'
sys.path[:0]=[str(R/'scripts'),str(V78),str(R)]
from startup_cooling_guard_policy import StartupCoolingGuardPolicy
from assess_predictive_trials import read,write,sha
class Trace(StartupCoolingGuardPolicy):
 def _allocate(self,ctrl,inds,now,free,lower,upper,tw,oat):
  result=super()._allocate(ctrl,inds,now,free,lower,upper,tw,oat)
  self.trace.append((inds.copy(),lower.copy(),upper.copy(),free.copy() if result is None else result[5].copy()))
  return result
rows=[]
for b,w in [('building_train_1','phoenix_5'),('building_train_2','singapore_1')]:
 meta=read(R/f'results/vacancy-thermal-20261208/full-{b}-{w}/metadata.json');ref=read(V78/f'train/full-{w}.json');src=Path(ref['source']);assert sha(src)==ref['source_hash']
 with np.load(src) as z:obs,a,d,r=[z[k] for k in ('observations','actions','discrete','reward')]
 p=Trace(meta['meta'],None,meta['config'],recovery_model=read(R/'experiments/evidence/v60-layout-load-recovery-20261211/model.json'),**read(R/'experiments/evidence/v32-joint-without-pressure-20261210/protocol.json')['options'])
 events=[]
 for t in range(581):
  p.trace=[];cmd=p.get_action(obs[t]);np.testing.assert_array_equal(cmd['continuous_action'],a[t]);np.testing.assert_array_equal(cmd['discrete_action'],d[t])
  if not 568<=t<=580:continue
  band=np.zeros((len(p.zones),2));pred=np.zeros(len(p.zones))
  for idx,lo,hi,pr in p.trace:band[idx]=np.column_stack((lo,hi));pred[idx]=pr
  actual=obs[t+2,p.t_indices]*p._zone_std+p._zone_mean
  events.append(dict(t=t,phase=p.startup_session_steps,remaining=p.remaining_hours,preparing=p.preparing,upper_min_mean_max=[float(band[:,1].min()),float(band[:,1].mean()),float(band[:,1].max())],prediction_mean=float(pred.mean()),actual_mean=float(actual.mean()),mean_prediction_error=float((actual-pred).mean()),actual_minus_297_mean=float((actual-297).mean()),loss=float(r[t,1]),on=d[t,:p.n_ahu].tolist(),opening_phase=p.opening_phase))
 rows.append(dict(pair=[b,w],source_sha256=sha(src),events=events))
write(D/'boundary-trace.json',dict(rows=rows,script_sha256=sha(Path(__file__)),scope='Exact parent action replay, causal bands/forecasts. Observed t+2 temperature and official reward are retrospective labels only.'))
for row in rows:
 print(row['pair'])
 for event in row['events']:print(event)
