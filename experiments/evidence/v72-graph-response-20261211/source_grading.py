import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import json
from pathlib import Path
import numpy as np
folder=Path('/tmp/graph-lag-research-gap')
exec((folder/'run.py').read_text().split('models={')[0])
with np.load(folder/'models.npz') as z:
    coef=z['graph']
rows={}
for family,origins in [('v45',[744]),('v35',[564,852,1140,2292,4308])]:
    for origin in origins:
        _,frozen,y=data(family,origin)
        branch_dir=root/(f'experiments/evidence/v45-orthogonal-spatial-20261211/origin-{origin}' if family=='v45' else f'results/v35-controlled-excitation-20261211/origin-{origin}')
        channel=[]
        for branch in ('baseline','excited'):
            with np.load(branch_dir/(branch+'.npz')) as z:
                raw={k:z[k] for k in z.files}
            observations=raw['observations'].astype(float)
            temps=observations[:,p.t_indices]*p._zone_std+p._zone_mean
            startq=[]
            endq=[]
            for t in range(len(y)):
                cmd={'continuous_action':raw['actions'][t],'discrete_action':raw['discrete'][t]}
                g,supply,coil=p._physical(cmd,observations[t],temps[t+1])
                startq.append([coil/1000.,g*(supply-temps[t+1])/1000.])
                endq.append([coil/1000.,g*(supply-temps[t+2])/1000.])
            channel.append([np.asarray(startq),np.asarray(endq)])
        actual_start=channel[1][0]-channel[0][0]
        actual_end=channel[1][1]-channel[0][1]
        row={}
        for label,q in [('frozen',frozen),('oracle_start',actual_start),('oracle_end',actual_end)]:
            pred=predict(coef,q,True)
            row[label]={str(h):{'rmse_k':float(np.sqrt(np.mean((pred[:h]-y[:h])**2))),'source_error_rms_kw_by_channel':np.sqrt(np.mean((q[:h]-actual_end[:h])**2,axis=(0,2))).tolist(),'source_actual_rms_kw_by_channel':np.sqrt(np.mean(actual_end[:h]**2,axis=(0,2))).tolist()} for h in (6,12,36)}
        rows[f'{family}-{origin}']=row
result={'scope':read(folder/'source-grading-protocol.json'),'model_sha256':sha(folder/'models.npz'),'script_sha256':sha(Path(__file__)),'protocol_sha256':sha(folder/'source-grading-protocol.json'),'rows':rows,'no_refit':True}
(folder/'source-grading-report.json').write_text(json.dumps(result,indent=2)+'\n')
for key,row in rows.items():
    print(key,{label:[round(row[label][str(h)]['rmse_k'],5) for h in (6,12,36)] for label in row})
