"""Freeze the layout predictor, check participant runtime parity, run and replay the paired cold test."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import sys
import copy
from pathlib import Path
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from assess_layout_recovery import ROOT,V57,layout,collect,read,write,sha,VacancyAwareThermalPolicy
from smart_buildings.learning.layout_recovery_policy import room_layout,layout_inputs,LayoutRecoveryPolicy
from smart_buildings.learning.selective_recovery_policy import recovery_prediction
from assess_predictive_trials import episode,assert_reward_reconstruction
import screen_selective_recovery as harness

D=ROOT/'experiments/evidence/v60-layout-load-recovery-20261211'
V59=ROOT/'experiments/evidence/v59-layout-recovery-20261211'


def freeze():
    pr=read(V59/'report.json')
    assert pr['passes'] and sha(V59/'test_predictions.npz')==pr['raw_sha256']
    train,labels,weights,test=[],[],[],[]
    buildings=set()
    for row in read(V57/'report.json')['sources']:
        folder=ROOT/row['profile']
        events,receipt=collect(folder)
        assert receipt==row
        meta=read(folder/'metadata.json')
        policy=VacancyAwareThermalPolicy(meta['meta'],None,meta['config'],**meta['options'])
        names=[z['vav_id'] for z in policy.zones]
        expected=layout(meta['meta'],names)
        actual=room_layout(meta['meta'],names)
        assert actual is not None
        for a,b in zip(actual,expected):
            np.testing.assert_array_equal(a,b)
        buildings.add(meta['building'])
        for _,x,y in events:
            inputs=layout_inputs(x,actual)
            if int(meta['building'].split('_')[-1]) in (1,2,4,5):
                train.append(inputs)
                labels.append(y)
                weights.extend([1/len(y)]*len(y))
            else:
                test.append(inputs)
    model=GradientBoostingRegressor(n_estimators=80,max_depth=2,learning_rate=.05,min_samples_leaf=20,random_state=42)
    model.fit(np.vstack(train),np.concatenate(labels),sample_weight=weights)
    data={'init':float(model.init_.constant_.ravel()[0]),'trees':[]}
    for estimate in model.estimators_.ravel():
        t=estimate.tree_
        data['trees'].append(dict(left=t.children_left.tolist(),right=t.children_right.tolist(),feature=t.feature.tolist(),
                                  threshold=t.threshold.tolist(),value=t.value.ravel().tolist()))
    ready={'init':data['init'],'trees':[{k:np.array(v) for k,v in tree.items()} for tree in data['trees']]}
    predictions=recovery_prediction(ready,np.vstack(test))
    with np.load(V59/'test_predictions.npz') as z:
        np.testing.assert_array_equal(predictions,z['layout'])
    write(D/'model.json',data)
    write(D/'parity.json',dict(buildings=sorted(buildings),exact_predictions=len(predictions),exact_layouts=True))
    manifest=dict(read(ROOT/'experiments/evidence/v58-selective-recovery-20261211/manifest.json'))
    for f in (Path(__file__),D/'protocol.json',D/'model.json',ROOT/'smart_buildings/learning/layout_recovery_policy.py',
              ROOT/'scripts/assess_layout_recovery.py',V59/'report.json',V59/'test_predictions.npz'):
        manifest[str(f.relative_to(ROOT))]=sha(f)
    write(D/'manifest.json',manifest)
    print(len(predictions),len(buildings),flush=True)


def verify():
    pr=read(harness.V56/'protocol.json')
    parent=read(ROOT/'experiments/evidence/v32-joint-without-pressure-20261210/protocol.json')
    ref=ROOT/'results/v32-joint-without-pressure-20261210'/pr['profile']
    _,m,_,prefix=episode(ref,parent['options'],pr['known_prefix'])
    p=LayoutRecoveryPolicy(m['meta'],None,m['config'],recovery_model=read(D/'model.json'),**parent['options'])
    row=read(D/'report.json')
    assert sha(D/'fairbanks_1.npz')==row['raw_sha256']
    with np.load(D/'fairbanks_1.npz') as z:
        obs,aa,dd,r,changed=[z[k] for k in ('observations','actions','discrete','reward','changed')]
    diff={}
    for t in range(len(r)):
        if t==pr['known_prefix']:
            p.timed_floor=p.enable_recovery=False
        # Compare the candidate and parent from the same causal controller snapshot.
        issue=p.current_issue
        shadow=copy.deepcopy(p) if p.risk_origins and issue not in diff and t-issue<24 else None
        before=p.risk_changes
        cmd=p.get_action(obs[t])
        np.testing.assert_array_equal(cmd['continuous_action'],aa[t])
        np.testing.assert_array_equal(cmd['discrete_action'],dd[t])
        assert changed[t]==p.risk_changes-before
        if shadow is not None:
            shadow.enable_recovery=False
            alt=shadow.get_action(obs[t])
            if any(not np.array_equal(cmd[k],alt[k]) for k in alt):
                diff[issue]=t
    w=np.array([m['weights'][k] for k in ('productivity_weight','energy_cost_weight','carbon_emission_weight')])
    w/=w.sum()
    assert_reward_reconstruction(r,w)
    with np.load(harness.V56/'joint.npz') as z:
        joint=np.concatenate((prefix,z['reward']))
    f54=ROOT/'experiments/evidence/v54-timed-vacant-floor-20261211'
    with np.load(f54/'fairbanks_1.npz') as z,np.load(harness.V56/'timed.npz') as suffix:
        timed=np.concatenate((z['reward'],suffix['reward']))
    v22=ROOT/parent['reference_roots']['v22']/('full-'+m['building']+'-'+m['weather'])
    _,_,_,base=episode(v22,read(v22/'summary.json')['options'],8640)
    gains=[1-r[:,0].mean()/other[:,0].mean() for other in (joint,timed,base[:len(r)])]
    np.testing.assert_allclose(gains,[row['gains'][k] for k in ('v32','v54','v22')],atol=1e-14,rtol=0)
    delta=float((r[:,1]-joint[:,1]).mean()*w[0])
    assert abs(delta-row['comfort_delta_vs_v32'])<1e-14
    passed=bool(gains[0]>=.01 and gains[1]>0 and gains[2]>=.05 and delta<=.00002 and len(diff)>=2)
    write(D/'verification.json',dict(steps=len(r),actual_changed_mornings=diff,passes=passed,
            independent_gains=gains,comfort_delta=delta,issues=p.risk_issues,
            per_day_component_delta_vs_joint=((r[:,1:]-joint[:,1:]).reshape(-1,288,3).mean(1)*w).tolist()))
    print(gains,delta,diff,passed,flush=True)


if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='freeze':
        freeze()
    elif mode=='run':
        harness.D=D
        harness.SelectiveRecoveryPolicy=LayoutRecoveryPolicy
        harness.main()
    elif mode=='verify':
        verify()
    else:
        raise ValueError(mode)
