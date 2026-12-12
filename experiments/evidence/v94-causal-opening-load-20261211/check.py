"""Chronological opening forecast check and disabled full-month command parity."""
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
rows=[];warm_raw=[];warm_corrected=[]
for b,w in read(D/'protocol.json')['pairs']:
 meta=read(R/f'results/vacancy-thermal-20261208/full-{b}-{w}/metadata.json');rr=read(V78/f'train/full-{w}.json');src=Path(rr['source']);assert sha(src)==rr['source_hash']
 with np.load(src) as z:obs,a,d=[z[k] for k in ('observations','actions','discrete')]
 disabled=CausalOpeningLoadPolicy(meta['meta'],None,meta['config'],opening_load_compensation=False,**options);enabled=CausalOpeningLoadPolicy(meta['meta'],None,meta['config'],**options)
 for t in range(8640):
  old=disabled.opening_load_pending[0] if len(disabled.opening_load_pending)==2 else None
  cmd=disabled.get_action(obs[t]);np.testing.assert_array_equal(cmd['continuous_action'],a[t]);np.testing.assert_array_equal(cmd['discrete_action'],d[t])
  if old is not None and old['phase'] in (1,2):
   actual=obs[t,disabled.t_indices].astype(float)*disabled._zone_std+disabled._zone_mean
   np.testing.assert_array_equal(disabled.opening_load_samples[old['phase']][-1],np.clip((actual-old['raw_prediction'])*old['factor'],-2.,2.))
  if t<2016:
   proposed=enabled.get_action(obs[t]);aa,dd=proposed['continuous_action'],proposed['discrete_action'];assert np.isfinite(aa).all() and (abs(aa)<=1).all() and np.isin(dd,[0,1]).all()
   correction=enabled.opening_load_recommended if enabled.opening_load_ready else np.zeros(len(enabled.zones))
   np.testing.assert_array_equal(enabled.diagnostic['free'],enabled.opening_load_raw_free+correction)
   if enabled.opening_load_ready:assert enabled.startup_session_steps in (1,2) and len(enabled.opening_load_samples[enabled.startup_session_steps])>=2
   else:assert not enabled.opening_load_recommended.any()
 raw=np.concatenate([x['raw_error'] for x in disabled.opening_load_matured]);corrected=np.concatenate([x['corrected_error'] for x in disabled.opening_load_matured])
 raw_rmse=float(np.sqrt(np.mean(raw**2)));corrected_rmse=float(np.sqrt(np.mean(corrected**2)));gain=1-corrected_rmse/raw_rmse
 phases={}
 for phase in (1,2):
  x=np.concatenate([r['raw_error'] for r in disabled.opening_load_matured if r['phase']==phase]);y=np.concatenate([r['corrected_error'] for r in disabled.opening_load_matured if r['phase']==phase]);phases[str(phase)]=dict(room_calls=len(x),raw_rmse=float(np.sqrt(np.mean(x**2))),corrected_rmse=float(np.sqrt(np.mean(y**2))))
 row=dict(pair=[b,w],disabled_exact_commands=8640,enabled_valid_steps=2016,evaluated_room_calls=len(raw),raw_rmse=raw_rmse,corrected_rmse=corrected_rmse,rmse_reduction=gain,phases=phases,maturity_exact_2calls=True,compensation_only_first2=True,source_sha256=sha(src));rows.append(row);print(row,flush=True)
 if w!='fairbanks_1':warm_raw.append(raw);warm_corrected.append(corrected)
 enabled.reset();assert enabled.opening_load_tick==0 and len(enabled.opening_load_pending)==0 and enabled.opening_load_zone_calls==0 and all(not v for v in enabled.opening_load_samples.values())
x=np.concatenate(warm_raw);y=np.concatenate(warm_corrected);pooled=1-float(np.sqrt(np.mean(y**2)))/float(np.sqrt(np.mean(x**2)));g=read(D/'protocol.json')['forecast_gate']
passes=pooled>=g['minimum_pooled_warm_rmse_reduction'] and all(x['rmse_reduction']>0 for x in rows[1:]) and len(x)>=g['minimum_evaluated_warm_room_calls']
result=dict(passes=passes,technical_passes=True,forecast_passes=passes,rows=rows,pooled_warm_rmse_reduction=pooled,evaluated_warm_room_calls=len(x),policy_sha256=sha(D/'policy.py'),script_sha256=sha(Path(__file__)),scope='Chronological same-policy baseline forecast test, not a control reward. Enabled2016steps are only technical validity on past baseline observations. Full new physical feedback still required.')
write(D/'check.json',result);print({k:v for k,v in result.items() if k!='rows'},flush=True)
