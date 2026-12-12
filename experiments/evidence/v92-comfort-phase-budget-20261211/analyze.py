"""Partition all remaining V78 official comfort loss, without altering a policy."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import sys,datetime
import numpy as np
R=Path('/home/sora/Downloads/Smart_Buildings');D=Path(__file__).resolve().parent;V78=R/'experiments/evidence/v78-startup-cooling-guard-20261211'
sys.path[:0]=[str(R/'scripts')]
from assess_predictive_trials import read,write,sha,assert_reward_reconstruction
rows=[]
for panel_path,split in [(V78/'train/full-panel.json','train5'),(V78/'transfer/dev-panel.json','dev10')]:
 for parent in read(panel_path)['rows']:
    b,w=parent['pair'];source=Path(parent['source']);assert sha(source)==parent.get('sha256',parent.get('source_hash'))
    meta=read(R/f'results/vacancy-thermal-20261208/full-{b}-{w}/metadata.json');names=meta['meta']['observation_field_names']
    with np.load(source) as z:obs,reward=z['observations'],z['reward']
    weights=np.array([meta['weights'][k] for k in ('productivity_weight','energy_cost_weight','carbon_emission_weight')]);weights/=weights.sum();assert_reward_reconstruction(reward,weights)
    n=len(reward);mode=obs[:n,names.index('comfort_mode_now')]>.5
    phase=np.zeros(n,int);after=np.zeros(n,int)
    for t in range(n):
        phase[t]=(phase[t-1] if t and mode[t-1] else 0)+1 if mode[t] else 0
        after[t]=(after[t-1] if t and not mode[t-1] else 0)+1 if not mode[t] else 0
    masks=dict(opening1_12=(phase>0)&(phase<=12),opening13_36=(phase>12)&(phase<=36),steady36plus=phase>36,afterclosing1_2=(after>0)&(after<=2),afterclosing3_12=(after>2)&(after<=12),other_offhours=after>12)
    loss=reward[:,1]*weights[0];assert sum(int(x.sum()) for x in masks.values())==n
    costs={name:dict(steps=int(mask.sum()),positive_calls=int((mask&(loss>1e-8)).sum()),mean_loss=float(loss[mask].sum()/n),energy_carbon=float((reward[mask,2:]*weights[1:]).sum()/n)) for name,mask in masks.items()}
    order=np.argsort(loss)[-20:][::-1];top=[dict(t=int(t),phase=int(phase[t]),after_closing=int(after[t]),loss=float(loss[t]),comfort=bool(mode[t])) for t in order if loss[t]>1e-8]
    rows.append(dict(pair=[b,w],split=split,score=float(-reward[:,0].mean()),comfort=float(loss.mean()),costs=costs,top=top,source=str(source),sha256=sha(source)))
summary={}
for split in ['train5','dev10','all15']:
    selected=[x for x in rows if split=='all15' or x['split']==split];total=sum(x['score'] for x in selected)
    summary[split]=dict(score_sum=total,comfort_fraction=sum(x['comfort'] for x in selected)/total,phase_fractions={k:sum(x['costs'][k]['mean_loss'] for x in selected)/total for k in rows[0]['costs']})
result=dict(rows=rows,summary=summary,declared_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),script_sha256=sha(Path(__file__)),scope='Retrospective official reward accounting over previously used fullmonthly V78 tapes. Removing a category of comfort penalty is an optimistic accounting credit, not a feasible closed-loop energy saving or Kaggle forecast. No policy tuning or rollout here.')
write(D/'report.json',result);print(summary,flush=True)
