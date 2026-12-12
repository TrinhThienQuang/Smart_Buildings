"""Disabled parity, opening-only equivalence and chronological preparation forecasts."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import sys
import numpy as np
R=Path('/home/sora/Downloads/Smart_Buildings');D=Path(__file__).resolve().parent;V78=R/'experiments/evidence/v78-startup-cooling-guard-20261211'
sys.path[:0]=[str(D),str(V78),str(R/'scripts'),str(R)]
from policy import PreparationLoadPolicy
from opening_load_policy import CausalOpeningLoadPolicy
from assess_predictive_trials import read,write,sha
options=read(R/'experiments/evidence/v32-joint-without-pressure-20261210/protocol.json')['options'];options['recovery_model']=read(R/'experiments/evidence/v60-layout-load-recovery-20261211/model.json')


def run(index):
 for source,digest in read(D/'manifest.json').items():assert sha(Path(source))==digest,source
 b,w=read(D/'protocol.json')['pairs'][index];meta=read(R/f'results/vacancy-thermal-20261208/full-{b}-{w}/metadata.json');rr=read(V78/f'train/full-{w}.json');src=Path(rr['source']);assert sha(src)==rr['source_hash']
 with np.load(src) as z:obs,a,d=[z[k] for k in ('observations','actions','discrete')]
 args=(meta['meta'],None,meta['config'])
 disabled=PreparationLoadPolicy(*args,opening_load_compensation=False,preparation_load_compensation=False,**options)
 opening_only=PreparationLoadPolicy(*args,preparation_load_compensation=False,**options)
 v94=CausalOpeningLoadPolicy(*args,**options)
 enabled=PreparationLoadPolicy(*args,**options);eligible=0
 for t in range(8640):
  old=disabled.opening_load_pending[0] if len(disabled.opening_load_pending)==2 else None
  cmd=disabled.get_action(obs[t]);np.testing.assert_array_equal(cmd['continuous_action'],a[t]);np.testing.assert_array_equal(cmd['discrete_action'],d[t])
  eligible+=int(disabled.preparation_issue_key is not None)*len(disabled.zones)
  if old is not None and old.get('preparation_key') is not None:
   actual=obs[t,disabled.t_indices].astype(float)*disabled._zone_std+disabled._zone_mean
   np.testing.assert_array_equal(disabled.preparation_load_samples[old['preparation_key']][-1],np.clip((actual-old['raw_prediction'])*old['factor'],-2,2))
  one=opening_only.get_action(obs[t]);two=v94.get_action(obs[t]);np.testing.assert_array_equal(one['continuous_action'],two['continuous_action']);np.testing.assert_array_equal(one['discrete_action'],two['discrete_action'])
  if t<2016:
   before=enabled.preparation_load_zone_calls;proposed=enabled.get_action(obs[t]);aa,dd=proposed['continuous_action'],proposed['discrete_action']
   assert np.isfinite(aa).all() and (abs(aa)<=1).all() and np.isin(dd,[0,1]).all()
   if enabled.preparation_load_zone_calls>before:assert enabled.preparing and enabled.preparation_issue_key is not None and enabled.startup_session_steps==0 and enabled.preparation_ready
   assert (abs(enabled.preparation_recommended)<=2).all()
   if not enabled.preparation_ready:assert not enabled.preparation_recommended.any()
 x=np.concatenate([e['raw_error'] for e in disabled.preparation_load_matured]);y=np.concatenate([e['corrected_error'] for e in disabled.preparation_load_matured])
 phases={}
 for gap in (0,1,2):
  selected=[e for e in disabled.preparation_load_matured if e['key'][1]==gap]
  if selected:
   xx=np.concatenate([e['raw_error'] for e in selected]);yy=np.concatenate([e['corrected_error'] for e in selected]);phases[str(gap)]=dict(room_calls=len(xx),raw_rmse=float(np.sqrt(np.mean(xx**2))),corrected_rmse=float(np.sqrt(np.mean(yy**2))))
 result=dict(pair=[b,w],disabled_exact_commands=8640,opening_only_exact_v94_commands=8640,enabled_valid_steps=2016,eligible_room_calls=eligible,evaluated_room_calls=len(x),coverage=len(x)/eligible,raw_sse=float(np.sum(x*x)),corrected_sse=float(np.sum(y*y)),raw_rmse=float(np.sqrt(np.mean(x*x))),corrected_rmse=float(np.sqrt(np.mean(y*y))),rmse_reduction=1-float(np.sqrt(np.mean(y*y)))/float(np.sqrt(np.mean(x*x))),gap_metrics=phases,maturity_exact_2calls=True,scope_only_preparation=True,script_sha256=sha(Path(__file__)),policy_sha256=sha(D/'policy.py'),source_sha256=sha(src))
 enabled.reset();assert enabled.preparation_load_samples=={} and enabled.preparation_load_zone_calls==0 and not enabled.opening_load_pending
 write(D/f'check-{w}.json',result);print(result,flush=True)


def combine():
 rows=[read(D/f'check-{w}.json') for b,w in read(D/'protocol.json')['pairs']];count=sum(r['evaluated_room_calls'] for r in rows);eligible=sum(r['eligible_room_calls'] for r in rows)
 gain=1-float(np.sqrt(sum(r['corrected_sse'] for r in rows)/count))/float(np.sqrt(sum(r['raw_sse'] for r in rows)/count));coverage=count/eligible;g=read(D/'protocol.json')['forecast_gate']
 checks=dict(gain=gain>=g['minimum_pooled_preparation_rmse_reduction'],each=all(r['rmse_reduction']>0 for r in rows),count=count>=g['minimum_evaluated_room_calls'],coverage=coverage>=g['minimum_fraction_preparation_calls_evaluated'])
 result=dict(passes=all(checks.values()),technical_passes=True,forecast_passes=all(checks.values()),criteria=checks,rows=rows,pooled_rmse_reduction=gain,evaluated_room_calls=count,eligible_room_calls=eligible,coverage=coverage,policy_sha256=sha(D/'policy.py'),script_sha256=sha(Path(__file__)),scope='Causal chronological preparation forecasts on exact unchanged V78monthly actions. Opening-only V94equivalence verified independently of forecast labels. No actual V95feedback or score inferred.')
 write(D/'check.json',result);print({k:v for k,v in result.items() if k!='rows'},flush=True)


if __name__=='__main__':
 if sys.argv[1]=='combine':combine()
 else:run(int(sys.argv[1]))
