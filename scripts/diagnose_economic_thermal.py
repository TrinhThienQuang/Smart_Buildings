#!/usr/bin/env python3
"""Separate recovery comfort losses from energy in completed train rollouts."""
import argparse
import json
from pathlib import Path
import numpy as np

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('profile',type=Path)
parser.add_argument('--output',type=Path)
args=parser.parse_args()
metadata=json.loads((args.profile/'metadata.json').read_text())
meta=metadata.get('meta',metadata)
with np.load(args.profile/'trajectory.npz',allow_pickle=False) as x:
    obs=x['observations'][:-1];r=x['reward'][:,1:]*[.6,.2,.2]
names=meta['observation_field_names']
comfort=obs[:,names.index('comfort_mode_now')]>.5
soon=obs[:,names.index('comfort_mode_soon')]>.5
hod=np.arctan2(obs[:,names.index('hod_sin_000')],obs[:,names.index('hod_cos_000')])%(2*np.pi)*24/(2*np.pi)
hours=np.floor(hod+1e-5).astype(int)%24
contribution={}
for label,mask in [('occupied_schedule',comfort),('precondition',~comfort&soon),('off_hours',~comfort&~soon)]:
    contribution[label]={'steps':int(mask.sum()),'total_score_contribution':r[mask].sum(0).tolist(),
                         'weighted_mean_over_entire_episode':(r[mask].sum(0)/len(r)).tolist()}
report={'profile':str(args.profile),'steps':len(r),'losses':r.mean(0).tolist(),
        'components_order':['comfort','energy','carbon'],'by_mode':contribution,
        'by_clock_hour':{str(h):r[hours==h].mean(0).tolist() for h in range(24) if np.any(hours==h)},
        'note':'Mode/hour from causal observation at action time. Comfort uses actual simulator reward, not sensor-derived surrogate.'}
if args.output:args.output.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k!='by_clock_hour'},indent=2))
