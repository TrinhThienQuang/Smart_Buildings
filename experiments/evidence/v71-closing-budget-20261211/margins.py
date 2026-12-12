import json,sys
from pathlib import Path
import numpy as np
ROOT=Path('/home/sora/Downloads/Smart_Buildings');sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from smart_buildings.learning.layout_recovery_policy import LayoutRecoveryPolicy
def policy(meta,config):
    model=json.loads((ROOT/"experiments/evidence/v60-layout-load-recovery-20261211/model.json").read_text())
    options=json.loads((ROOT/"experiments/evidence/v32-joint-without-pressure-20261210/protocol.json").read_text())["options"]
    return LayoutRecoveryPolicy(meta,None,config,recovery_model=model,**options)
OUT=Path('/tmp/closure-budget-agent');rows=[]
for weather in ('phoenix_5','singapore_1','fairbanks_1','denver_2','atlanta_6'):
    receipt=json.loads((ROOT/f'experiments/evidence/v63-layout-panel-20261211/full-{weather}.json').read_text());b,w=receipt['pair']
    m=json.loads((ROOT/f'results/vacancy-thermal-20261208/full-{b}-{w}/metadata.json').read_text())
    with np.load(ROOT/receipt['source']) as z:o,a,d,r=[z[k] for k in ('observations','actions','discrete','reward')]
    p=policy(m['meta'],m['config']);modes=o[:,p.comfort_now_idx]>.5;closes=np.flatnonzero(modes[:-1]&~modes[1:])+1
    sums={'all':0,'group_on':0,'within_band':0,'safe_static_30':0,'safe_static_60':0,'safe_passive_remainder':0,'safe_passive_30':0,'safe_passive_60':0};bad_abs=[];late_bad=[];predictions=[];lastclose=None;prev=None
    for t in range(len(a)):
        action=p.get_action(o[t]);assert np.array_equal(action['continuous_action'],a[t]) and np.array_equal(action['discrete_action'],d[t])
        mode=modes[t]
        if prev and not mode:lastclose=t
        prev=mode
        if lastclose is None or not mode:continue
        remain=(lastclose-t)%288
        if not 1<=remain<=12:continue
        lo=np.array([o[t,z['lo_idx']] for z in p.zones]);hi=np.array([o[t,z['hi_idx']] for z in p.zones]);temp=o[t,p.t_indices]*p._zone_std+p._zone_mean
        now,free=p.diagnostic['now'],p.diagnostic['free'];aa,_,cc=p.theta.T
        delta=free-now
        future=[];value=now.copy()
        for k in range(1,25):
            value=value+delta;future.append(value.copy());delta=aa*delta+cc
        future=np.asarray(future)
        for c,inds in zip(p.ahu_controllers,p.groups):
            sums['all']+=1
            if not d[t,c['run_discrete_idx']]:continue
            sums['group_on']+=1
            sums['within_band']+=int(np.all(temp[inds]>=lo[inds]) and np.all(temp[inds]<=hi[inds]))
            # Static projection uses one-call free drift repeated. Values are diagnostic only.
            for n,label in ((6,'30'),(12,'60')):
                vf=now[inds]+n*(free[inds]-now[inds])
                sums['safe_static_'+label]+=int(np.all(vf>=lo[inds]+.1) and np.all(vf<=hi[inds]-.1))
                vf=future[:n,inds]
                sums['safe_passive_'+label]+=int(np.all(vf>=lo[inds]+.1) and np.all(vf<=hi[inds]-.1))
            vf=future[:remain,inds]
            sums['safe_passive_remainder']+=int(np.all(vf>=lo[inds]+.1) and np.all(vf<=hi[inds]-.1))
        if (t+1)%2880==0:print(weather,t+1,flush=True)
    row=dict(weather=weather,sums=sums);rows.append(row);print(row,flush=True)
(OUT/'margins.json').write_text(json.dumps(dict(scope='Read-only replay of official V60 participant observations and commands. No alternate environment or counterfactual reward. Repeated free drift is an unvalidated RLS extrapolation, so counts are eligibility diagnostics only. AHU is eligible only if all its rooms satisfy its observed comfort band with 0.1K safety margin.',rows=rows),indent=2))
