"""Test whether last openings add room information beyond today's cold debt."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import sys
import numpy as np
from assess_predictive_trials import ROOT,read,write,episode
sys.path.insert(0,str(ROOT))
from smart_buildings.learning.joint_energy_policy import JointEnergyPolicy
D=ROOT/'experiments/evidence/v52-repeated-opening-signal-20261211'


def center(v,groups):
    out=v.copy()
    for idx in groups:
        out[idx]-=np.mean(v[idx])
    return out


def evaluate(b,w,parent):
    folder=ROOT/'results/v32-joint-without-pressure-20261210'/('screen-'+b+'-'+w)
    s,m,obs,_=episode(folder,parent['options'],parent['steps'])
    p=JointEnergyPolicy(m['meta'],None,m['config'],**parent['options'])
    temp=obs[:,p.t_indices].astype(float)*p._zone_std+p._zone_mean
    mask=obs[:,p.comfort_now_idx]>.5
    opens=np.flatnonzero(np.diff(mask.astype(int))==1)+1
    closes=np.flatnonzero(np.diff(mask.astype(int))==-1)+1
    lower_cols=[z['lo_idx'] for z in p.zones]
    by_gap={False:[],True:[]}
    event_rows=[]
    errors=[[],[]]
    amplitudes=[]
    for i,t in enumerate(opens):
        before=closes[closes<t-12]
        if i==0 or not len(before) or t+7>=len(temp) or t<12:
            continue
        # Previous opening clock and public one-hour signal must already
        # forecast this event at the issue time t-12.
        if (t-opens[i-1])%288 or obs[t-12,p.comfort_soon_idx]<=.5 or mask[t-12]:
            continue
        prior=np.flatnonzero(mask[:t-12] & np.r_[False,mask[:t-13]])
        if not len(prior):
            continue
        prior_lower=obs[prior[-1],lower_cols]
        if obs[t-12,p.ahu_controllers[0]['oat_idx']]>=np.median(prior_lower)-4:
            continue
        x=center(np.maximum(prior_lower-temp[t-12],0.),p.groups)
        long_gap=bool(t-before[-1]>36*12)
        history=by_gap[long_gap]
        prediction=None
        if len(history)>=2:
            hx=np.concatenate([v[0] for v in history])
            hy=np.concatenate([v[1] for v in history])
            slope=float(hx@hy/(hx@hx+1))
            base=slope*x
            adjustment=np.median([old_y-slope*old_x for old_x,old_y in history[-2:]],axis=0)
            prediction=(base,base+adjustment)
        # Grade the opening only after the next six room temperatures mature.
        current_lower=obs[t+1:t+7,lower_cols]
        y=center(np.maximum(current_lower-temp[t+1:t+7],0.).mean(axis=0),p.groups)
        if prediction is not None:
            for j,pred in enumerate(prediction):
                errors[j].extend(pred-y)
            amplitudes.extend(abs(y))
        history.append((x,y))
        event_rows.append(dict(opening=int(t),long_gap=long_gap,scored=prediction is not None))
    return dict(pair=[b,w],reference_sha256=s['trajectory_sha256'],events=event_rows),errors,amplitudes


def main():
    parent=read(ROOT/'experiments/evidence/v32-joint-without-pressure-20261210/protocol.json')
    rows=[]
    combined=[[],[]]
    amps=[]
    for b,w in parent['pairs']:
        row,err,a=evaluate(b,w,parent)
        for j in range(2):
            combined[j].extend(err[j])
        amps.extend(a)
        row['n']=len(a)
        row['scored_openings']=sum(i['scored'] for i in row['events'])
        row['rmse_k']=[float(np.sqrt(np.mean(np.square(v)))) for v in err] if a else None
        rows.append(row)
    rmse=[float(np.sqrt(np.mean(np.square(v)))) for v in combined]
    gain=1-rmse[1]/rmse[0]
    coverage=float(np.mean(np.array(amps)>=.25))
    by_weather={r['pair'][1]:r['rmse_k'] for r in rows}
    passes=gain>=.15 and sum(r['scored_openings']>=3 for r in rows)>=2 and all(by_weather[k] and by_weather[k][1]<by_weather[k][0] for k in ('fairbanks_1','denver_2')) and coverage>=.1
    write(D/'report.json',dict(rows=rows,pooled_rmse_k=rmse,relative_gain=gain,material_fraction=coverage,passes=bool(passes)))
    print([(r['pair'][1],r['scored_openings'],r['rmse_k']) for r in rows],gain,coverage,passes)


if __name__=='__main__':
    main()
