"""Read-only chronological forecast transfer across the fixed ten V78 dev cases."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import sys
import numpy as np
R=Path('/home/sora/Downloads/Smart_Buildings');D=Path(__file__).resolve().parent;V78=R/'experiments/evidence/v78-startup-cooling-guard-20261211'
sys.path[:0]=[str(D),str(V78),str(R/'scripts'),str(R)]
from policy import CausalOpeningLoadPolicy
from assess_predictive_trials import read,write,sha
options=read(R/'experiments/evidence/v32-joint-without-pressure-20261210/protocol.json')['options'];options['recovery_model']=read(R/'experiments/evidence/v60-layout-load-recovery-20261211/model.json')
rows=[];xx=[];yy=[]
for parent in read(V78/'transfer/dev-panel.json')['rows']:
 b,w=parent['pair'];src=Path(parent['source']);assert sha(src)==parent['sha256'];meta=read(R/f'results/vacancy-thermal-20261208/full-{b}-{w}/metadata.json')
 with np.load(src) as z:obs,a,d,reward=[z[k] for k in ('observations','actions','discrete','reward')]
 p=CausalOpeningLoadPolicy(meta['meta'],None,meta['config'],opening_load_compensation=False,**options);first_two=[]
 for t in range(8640):
  cmd=p.get_action(obs[t]);np.testing.assert_array_equal(cmd['continuous_action'],a[t]);np.testing.assert_array_equal(cmd['discrete_action'],d[t])
  if p.startup_session_steps in (1,2):first_two.append(t)
 x=np.concatenate([e['raw_error'] for e in p.opening_load_matured]);y=np.concatenate([e['corrected_error'] for e in p.opening_load_matured]);xx.append(x);yy.append(y)
 cw=meta['weights']['productivity_weight']/sum(meta['weights'].values());loss=float(reward[first_two,1].sum()/8640*cw)
 row=dict(pair=[b,w],exact_reference_commands=8640,evaluated_room_calls=len(x),raw_rmse=float(np.sqrt(np.mean(x*x))),corrected_rmse=float(np.sqrt(np.mean(y*y))),rmse_reduction=1-float(np.sqrt(np.mean(y*y)))/float(np.sqrt(np.mean(x*x))),parent_first2_mean_comfort_loss=loss,parent_total_score=parent['score'],parent_source_sha256=sha(src));rows.append(row);print(row,flush=True)
x=np.concatenate(xx);y=np.concatenate(yy)
for source,digest in read(D/'manifest.json').items():assert sha(Path(source))==digest,source
result=dict(rows=rows,pooled_rmse_reduction=1-float(np.sqrt(np.mean(y*y)))/float(np.sqrt(np.mean(x*x))),all_cases_forecast_improve=all(r['rmse_reduction']>0 for r in rows),script_sha256=sha(Path(__file__)),policy_sha256=sha(D/'policy.py'),scope='Secondary diagnostic on reused fixeddev10parent states, not actual control or independent hidden holdout. V94 policy and all prospective feedback/qualification gates already frozen; no tuning follows from these scores. Lower forecast RMSE need not reduce official total reward.')
write(D/'transfer-forecast.json',result);print({k:v for k,v in result.items() if k!='rows'},flush=True)
