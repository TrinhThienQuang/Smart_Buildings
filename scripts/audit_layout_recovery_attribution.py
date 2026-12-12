"""Compare the learned forecast with the measured deficit, holding the rest of V60 fixed."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import sys
from unittest.mock import patch
import numpy as np
from assess_opening_recovery_risk import ROOT,read,write,sha,episode,features
from smart_buildings.learning.layout_recovery_policy import LayoutRecoveryPolicy,layout_inputs,recovery_prediction
from qualify_layout_panel import COLD,P,policy

D=ROOT/'experiments/evidence/v64-recovery-attribution-20261211'


def replay():
    root=ROOT/'results/v32-joint-without-pressure-20261210/screen-building_train_1-fairbanks_1'
    m=read(root/'metadata.json')
    p=policy(m['meta'],m['config'])
    assert read(COLD/'verification.json')['passes'] and sha(COLD/'fairbanks_1.npz')==read(COLD/'report.json')['raw_sha256']
    with np.load(COLD/'fairbanks_1.npz') as z:
        obs,aa,dd=z['observations'],z['actions'],z['discrete']
    first=None
    with patch('smart_buildings.learning.layout_recovery_policy.recovery_prediction',lambda model,x: x[:,0]):
        for t in range(len(aa)):
            if t==4608:
                p.timed_floor=p.enable_recovery=False
            a=p.get_action(obs[t])
            if not np.array_equal(a['continuous_action'],aa[t]) or not np.array_equal(a['discrete_action'],dd[t]):
                first=t
                break
    return dict(steps_checked=len(aa) if first is None else first+1,first_divergence=first,issues=p.risk_issues,
                exact_same_full_reward=first is None)


def selected(value,groups):
    ok=value>=.5
    for inds in groups:
        if np.median(value[inds])<.5:
            ok[inds]=False
    return ok


def issues(folder):
    s=read(folder/'summary.json')
    _,m,obs,_=episode(folder,s['options'],8640)
    p=policy(m['meta'],m['config'])
    with np.load(folder/'trajectory.npz') as z:
        aa,dd=z['actions'],z['discrete']
    mode=obs[:,p.comfort_now_idx]>.5
    count=obs[:,p.occupancy_index]*p.occupancy_std+p.occupancy_mean
    tick=np.rint(np.arctan2(obs[:,p.hod_sin_idx],obs[:,p.hod_cos_idx])*288/(2*np.pi)).astype(int)%288
    dow=np.rint((np.arctan2(obs[:,p.dow_sin_idx],obs[:,p.dow_cos_idx])%(2*np.pi))*7/(2*np.pi)).astype(int)%7
    cols=[z['lo_idx'] for z in p.zones]
    phase=last_seen=closing=window=None
    events=[]
    for t in range(1,len(aa)-31):
        if count[t]>1.e-8:
            last_seen=t
        if mode[t] and not mode[t-1]:
            phase=tick[t]
        if mode[t] and mode[t-1]:
            window=obs[t,cols].astype(float)
        if not mode[t] and mode[t-1]:
            closing=t
        if (t<288 or mode[t] or phase is None or closing is None or window is None or last_seen is None or
                t-last_seen<432 or (phase-tick[t])%288!=24 or obs[t,p.ahu_controllers[0]['oat_idx']]>=np.median(window)-4):
            continue
        offset=(phase/12-p.morning_start_hour+12)%24-12
        if (dow[t]+int(np.floor((tick[t]/12-offset+2)/24)))%7>=5:
            continue
        x=features(p,obs,aa,dd,t,window,t-closing)
        learned=selected(recovery_prediction(p.recovery_model,layout_inputs(x,p.layout)),p.groups)
        simple=selected(x[:,0],p.groups)
        start=t+24
        temp=obs[start+1:start+7,p.t_indices].astype(float)*p._zone_std+p._zone_mean
        severe=(np.maximum(0.,obs[start+1:start+7,cols]-temp).mean(0)>=.5)
        events.append(dict(t=t,rooms=len(severe),learned=int(learned.sum()),simple=int(simple.sum()),
                      difference=int((simple!=learned).sum()),severe=int(severe.sum()),
                      learned_hits=int((learned&severe).sum()),simple_hits=int((simple&severe).sum())))
    return dict(pair=[m['building'],m['weather']],events=events)


def main():
    cold=replay()
    rows=[issues(ROOT/r['profile']) for r in read(ROOT/'experiments/evidence/v57-opening-risk-20261211/report.json')['sources']]
    summary={}
    for k,subset in [('all',rows),('development',[r for r in rows if r['pair'][0] in ('building_train_7','building_train_8')])]:
        es=[e for r in subset for e in r['events']]
        summary[k]=dict(events=len(es),different_events=sum(e['difference']>0 for e in es),
                         **{key:sum(e[key] for e in es) for key in ('rooms','difference','severe','learned_hits','simple_hits','learned','simple')})
    write(D/'report.json',dict(cold=cold,unchanged_v22_history=rows,summary=summary))
    print(cold,summary,flush=True)


if __name__=='__main__':
    main()
