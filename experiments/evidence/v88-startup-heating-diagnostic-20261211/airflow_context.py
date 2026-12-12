"""Locate cold arrival rooms within running versus stopped baseline AHUs."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import sys
import numpy as np
R=Path('/home/sora/Downloads/Smart_Buildings');D=Path(__file__).resolve().parent
V78=R/'experiments/evidence/v78-startup-cooling-guard-20261211'
sys.path[:0]=[str(V78),str(R/'scripts'),str(R)]
from harness import build
from assess_predictive_trials import read,write,sha
rows=[]
for diagnostic in read(D/'report.json')['rows']:
    if diagnostic['startup_official_comfort']<=0:continue
    b,w=diagnostic['pair'];receipt=read(V78/f'transfer/dev-{w}-candidate.json')
    source=Path(receipt['source']);assert sha(source)==receipt['sha256']
    metadata=read(R/f'results/vacancy-thermal-20261208/full-{b}-{w}/metadata.json');p=build(metadata['meta'],metadata['config'])
    with np.load(source) as z:obs,commands,switches=z['observations'],z['actions'],z['discrete']
    for t in diagnostic['startup_vacant_arrival_calls']:
        temp=obs[t+2,p.t_indices].astype(float)*p._zone_std+p._zone_mean
        lower=obs[t,[z['lo_idx'] for z in p.zones]]
        groups=[]
        for ctrl,indices in zip(p.ahu_controllers,p.groups):
            cold=np.maximum(lower[indices]-temp[indices],0)
            groups.append(dict(on=int(switches[t,ctrl['run_discrete_idx']]),cold_rooms=int((cold>0).sum()),cold_sum=float(cold.sum()),cold_max=float(cold.max()),
                previous_on=int(switches[t-1,ctrl['run_discrete_idx']]),two_before_on=int(switches[t-2,ctrl['run_discrete_idx']])))
        rows.append(dict(pair=[b,w],step=t,groups=groups,source_sha256=sha(source)))
write(D/'airflow-context.json',dict(rows=rows,script_sha256=sha(Path(__file__)),scope='Retrospective baseline actuator context and future sensor temperatures for diagnosis only. No causal effect inferred.'))
for row in rows:print(row['pair'][1],row['step'],[(g['on'],g['cold_rooms'],round(g['cold_max'],2)) for g in row['groups']])
