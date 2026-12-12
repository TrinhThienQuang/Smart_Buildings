"""Training-only diagnosis of where current-action prediction adds value."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import json
import hashlib
import pickle
from pathlib import Path
import numpy as np
R=Path('/home/sora/Downloads/Smart_Buildings')
V=R/'experiments/evidence/v79-action-residual-20261211'
D=Path(__file__).resolve().parent
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
with (V/'models.pkl').open('rb') as stream:model=pickle.load(stream)['full']
all_rows=[]
for case in read(V/'cases.json'):
    if case['split']!='train' or case['kind']!='normal':continue
    name=case['id'];metadata=read(case['metadata'])
    receipt=read(V/f'features/{name}.json')
    names=metadata['meta']['observation_field_names']
    with np.load(case['trajectory']) as z:obs,reward=z['observations'],z['reward']
    with np.load(V/f'features/{name}.npz') as z:x,target,issues=z['x'],z['residual'],z['issues']
    rooms=receipt['rooms']
    mode=obs[:,names.index('comfort_mode_now')]>.5
    soon=obs[:,names.index('comfort_mode_soon')]>.5
    presence=obs[:,names.index('num_occupants')]>0
    phase=np.zeros(len(mode),int)
    for t in range(len(mode)):
        if mode[t]:phase[t]=phase[t-1]+1 if t else 1
    masks={'opening_first36':mode&(phase<=36),'occupied_steady':mode&(phase>36)&presence,
           'preparation':~mode&soon,'other_vacant':~mode&~soon,'mode_zero_count':mode&~presence}
    correction=np.clip(model.predict(x),-2,2)
    weights=np.array([metadata['weights'][k] for k in ('productivity_weight','energy_cost_weight','carbon_emission_weight')]);weights/=weights.sum()
    row=dict(case=name,building=case['building'],weather=metadata['weather'],source_sha256=sha(case['trajectory']),parts={})
    for part,mask in masks.items():
        selected=np.repeat(mask[issues],rooms)
        if not selected.any():continue
        raw=target[selected];new=raw-correction[selected]
        whole=mask[:len(reward)]
        row['parts'][part]=dict(rows=int(selected.sum()),raw_rmse=float(np.sqrt(np.mean(raw**2))),corrected_rmse=float(np.sqrt(np.mean(new**2))),
           correction_quantiles=np.quantile(correction[selected],[.05,.5,.95]).tolist(),
           official_loss_share=float(-reward[whole,0].sum()/-reward[:,0].sum()),
           official_comfort_share=float((reward[whole,1]*weights[0]).sum()/-reward[:,0].sum()),
           note='Fit-profile data only, fitted-model errors are in-sample; exploratory mechanism diagnosis, no predictive qualification.')
    all_rows.append(row)
report=dict(scope='No held profiles or labels opened. Training-only phase partition of frozen model performance. Model used these labels for training, so errors are descriptive/in-sample. Phase energy/loss partition is observational and not attainable saving.',rows=all_rows,model_sha256=sha(V/'models.pkl'),script_sha256=sha(Path(__file__)))
(D/'report.json').write_text(json.dumps(report,indent=2)+'\n')
for r in all_rows:
 print(r['weather'],{k:[round(v['raw_rmse'],4),round(v['corrected_rmse'],4),round(v['official_loss_share'],4)] for k,v in r['parts'].items()},flush=True)
