"""Pre-opening risk forecasts evaluated on disjoint development geometries."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import hashlib
import sys
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from assess_predictive_trials import ROOT,read,write,episode,sha
sys.path.insert(0,str(ROOT))
from smart_buildings.learning.vacancy_aware_thermal_policy import VacancyAwareThermalPolicy

D=ROOT/'experiments/evidence/v57-opening-risk-20261211'


def features(p,obs,a,d,issue,window,age):
    rows=slice(issue-288,issue)
    temp=obs[issue-288:issue+1,p.t_indices].astype(float)*p._zone_std+p._zone_mean
    oat=obs[issue-288:issue+1,p.ahu_controllers[0]['oat_idx']].astype(float)
    debt=np.maximum(window-temp,0.)
    n=len(window)
    heat=(a[rows][:,p.valve_indices].astype(float)+1)/2*np.sqrt(
        np.maximum(0.,(a[rows,p.water_pressure_idx].astype(float)+1)/2))[:,None]*d[rows,p.water_discrete_idx,None]
    flow=np.zeros_like(heat)
    relative=np.zeros(n)
    coldest=np.zeros(n)
    for ctrl,idx in zip(p.ahu_controllers,p.groups):
        pos=(a[rows][:,[z['damper_idx'] for z in ctrl['zones']]].astype(float)+1)/2
        dp=np.maximum(.1,(a[rows,ctrl['pressure_idx']].astype(float)+1)/2)
        flow[:,idx]=np.maximum(.1,pos)*np.sqrt(dp[:,None])*d[rows,ctrl['run_discrete_idx'],None]
        relative[idx]=debt[-1,idx]-np.median(debt[-1,idx])
        coldest[idx]=debt[-1,idx].max()-debt[-1,idx]
    holding=(abs(temp[1:]-temp[:-1])<.10)&(heat>0)
    cols=[window-temp[-1],temp[-1]-temp[-13],window-oat[-1],np.full(n,age/12.)]
    for length in (12,72,288):
        cols.extend((debt[-length:].mean(0),heat[-length:].mean(0)))
    cols.extend((np.mean(holding[-72:]*heat[-72:],axis=0),flow[-72:].mean(0),
                 relative,coldest,np.full(n,oat[-72:].mean()),np.full(n,oat.min())))
    return np.column_stack(cols)


def collect(folder):
    s=read(folder/'summary.json')
    s,m,obs,_=episode(folder,s['options'],8640)
    p=VacancyAwareThermalPolicy(m['meta'],None,m['config'],**m['options'])
    with np.load(folder/'trajectory.npz',allow_pickle=False) as z:
        a,d=z['actions'],z['discrete']
    mode=obs[:,p.comfort_now_idx]>.5
    # Round the public phase to the nearest five-minute tick.
    tick=np.rint(np.arctan2(obs[:,p.hod_sin_idx],obs[:,p.hod_cos_idx])*288/(2*np.pi)).astype(int)%288
    dow=np.rint((np.arctan2(obs[:,p.dow_sin_idx],obs[:,p.dow_cos_idx])%(2*np.pi))*7/(2*np.pi)).astype(int)%7
    cols=[z['lo_idx'] for z in p.zones]
    phase=last_close=window=None
    events=[]
    predicted=missed=0
    for i in range(1,len(mode)-31):
        if mode[i] and not mode[i-1]:
            phase=tick[i]
        if mode[i] and mode[i-1]:
            window=obs[i,cols].astype(float)
        if not mode[i] and mode[i-1]:
            last_close=i
        if (i<288 or mode[i] or phase is None or window is None or last_close is None
                or (phase-tick[i])%288!=24 or obs[i,p.ahu_controllers[0]['oat_idx']]>=np.median(window)-4):
            continue
        offset=(phase/12-p.morning_start_hour+12)%24-12
        local_day=(dow[i]+int(np.floor((tick[i]/12-offset+2.)/24)))%7
        if local_day>=5:
            continue
        x=features(p,obs,a,d,i,window,i-last_close)
        predicted+=1
        t=i+24
        if mode[t-1] or not mode[t:t+6].all():
            missed+=1
            continue
        actual=obs[t+1:t+7,p.t_indices].astype(float)*p._zone_std+p._zone_mean
        lower=obs[t+1:t+7,cols].astype(float)
        y=np.maximum(lower-actual,0.).mean(0)
        assert np.isfinite(x).all() and np.isfinite(y).all()
        events.append((i,x,y))
    return events,dict(profile=str(folder.relative_to(ROOT)),sha256=s['trajectory_sha256'],predicted_openings=predicted,
                       confirmed=len(events),false_schedule_edges=missed)


def metrics(pred,y,groups):
    chosen=np.zeros(len(y))
    for idx in np.unique(groups):
        use=groups==idx
        k=use.sum()//4
        vals=pred[use]
        cutoff=np.sort(vals)[-k]
        entries=vals>cutoff
        chosen[use]=entries+(vals==cutoff)*((k-entries.sum())/(vals==cutoff).sum())
    material=y>=.5
    return dict(rmse=float(np.sqrt(np.mean((pred-y)**2))),mae=float(np.mean(abs(pred-y))),
                severe=int(material.sum()),recall=float(chosen[material].mean()) if material.any() else None,
                selected_fraction=float(chosen.mean()),events=len(np.unique(groups)),room_calls=len(y))


def main():
    pr=read(D/'protocol.json')
    profiles=list(sorted((ROOT/'results/vacancy-thermal-20261208').glob('full-*/summary.json')))
    extra=read(ROOT/'experiments/evidence/v23-audit-20261209/additional_reference_report.json')
    profiles.extend(ROOT/r['profile']/'summary.json' for r in extra['rows'])
    rows=[]
    xx,yy,bb,ee=[],[],[],[]
    for f in profiles:
        m=read(f)
        building=int(m['building'].split('_')[-1])
        assert building in pr['train_buildings']+pr['test_buildings']
        ev,row=collect(f.parent)
        rows.append(row)
        for issue,x,y in ev:
            gid=len(xx)
            xx.append(x); yy.append(y)
            bb.extend([building]*len(y));ee.extend([gid]*len(y))
    X,y,b,g=np.vstack(xx),np.concatenate(yy),np.array(bb),np.array(ee)
    train=np.isin(b,pr['train_buildings'])
    test=~train
    assert len(np.unique(b[train]))>=2 and set(np.unique(b[test]))==set(pr['test_buildings'])
    weights=1./np.bincount(g)[g[train]]
    predictions=[]
    for width in (4,X.shape[1]):
        model=GradientBoostingRegressor(n_estimators=80,max_depth=2,learning_rate=.05,min_samples_leaf=20,random_state=42)
        model.fit(X[train,:width],y[train],sample_weight=weights)
        predictions.append(np.maximum(0,model.predict(X[test,:width])))
    held=[]
    for build in [None]+pr['test_buildings']:
        use=np.ones(test.sum(),bool) if build is None else b[test]==build
        ref,new=[metrics(pred[use],y[test][use],g[test][use]) for pred in predictions]
        held.append(dict(building=build,baseline=ref,enhanced=new,relative_gain=1-new['rmse']/ref['rmse'] if ref['rmse'] else None))
    pooled=held[0]
    passed=bool(pooled['relative_gain']>=.15 and pooled['enhanced']['recall'] is not None and pooled['enhanced']['recall']>=.5
                and all(r['relative_gain'] is not None and r['relative_gain']>0 and r['enhanced']['events']>=3
                        and r['enhanced']['severe']>=10 for r in held[1:]))
    raw=D/'test_predictions.npz'
    np.savez_compressed(raw,baseline=predictions[0],enhanced=predictions[1],target=y[test],event=g[test],building=b[test])
    write(D/'report.json',dict(sources=rows,training_events=len(np.unique(g[train])),training_room_rows=int(train.sum()),
         test=held,passes=passed,predictions_sha256=sha(raw),script_sha256=sha(__import__('pathlib').Path(__file__))))
    print(held,passed,flush=True)


if __name__=='__main__':
    main()
