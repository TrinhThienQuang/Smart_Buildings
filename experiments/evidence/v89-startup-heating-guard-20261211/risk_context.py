"""Describe causal startup cold-risk signals on the frozen parent tapes."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import sys
import numpy as np
R=Path('/home/sora/Downloads/Smart_Buildings');D=Path(__file__).resolve().parent;V78=R/'experiments/evidence/v78-startup-cooling-guard-20261211'
sys.path[:0]=[str(D),str(V78),str(R/'scripts'),str(R)]
from run import build
from assess_predictive_trials import read,write,sha
bad={r['pair'][1]:set() for r in read(R/'experiments/evidence/v88-startup-heating-diagnostic-20261211/airflow-context.json')['rows']}
for r in read(R/'experiments/evidence/v88-startup-heating-diagnostic-20261211/airflow-context.json')['rows']:bad[r['pair'][1]].add(r['step'])
rows=[]
for b,w,ref in [('building_train_1','fairbanks_1',V78/'train/full-fairbanks_1.json'),('building_train_7','atlanta_8',V78/'transfer/dev-atlanta_8-candidate.json'),('building_train_7','fairbanks_7',V78/'transfer/dev-fairbanks_7-candidate.json')]:
    meta=read(R/f'results/vacancy-thermal-20261208/full-{b}-{w}/metadata.json');rr=read(ref);src=Path(rr['source']);assert sha(src)==rr.get('source_hash',rr.get('sha256'))
    from startup_cooling_guard_policy import StartupCoolingGuardPolicy
    p=StartupCoolingGuardPolicy(meta['meta'],None,meta['config'],recovery_model=read(R/'experiments/evidence/v60-layout-load-recovery-20261211/model.json'),**read(R/'experiments/evidence/v32-joint-without-pressure-20261210/protocol.json')['options'])
    with np.load(src) as z:obs,a,d,r=[z[k] for k in ('observations','actions','discrete','reward')]
    events=[]
    for t in range(8640):
        cmd=p.get_action(obs[t]);np.testing.assert_array_equal(cmd['continuous_action'],a[t]);np.testing.assert_array_equal(cmd['discrete_action'],d[t])
        if p.observed_vacant and 1<=p.startup_session_steps<=12:
            lo=obs[t,[z['lo_idx'] for z in p.zones]];now=p.diagnostic['now'];free=p.diagnostic['free'];raw=obs[t,p.t_indices]*p._zone_std+p._zone_mean
            deficit={name:np.maximum(0,lo-value) for name,value in [('sensor',raw),('now',now),('free',free)]}
            events.append(dict(t=t,phase=p.startup_session_steps,prior_presence_age=None if p.last_presence is None else t-p.last_presence,loss=float(r[t,1]),bad=t in bad.get(w,set()),on=d[t,:p.n_ahu].tolist(),**{name:dict(max=float(v.max()),mean=float(v.mean()),over1=int((v>1).sum()),over2=int((v>2).sum())) for name,v in deficit.items()}))
    rows.append(dict(pair=[b,w],source=str(src),sha256=sha(src),events=events))
    print(w,len(events),flush=True)
write(D/'risk-context.json',dict(rows=rows,script_sha256=sha(Path(__file__)),scope='Causal parent risk telemetry; reward and prior diagnosed error labels are retrospective evaluation only, never policy inputs.'))
