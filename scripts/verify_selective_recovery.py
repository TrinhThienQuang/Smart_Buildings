"""Check feature parity, timestamp, targeting and causal command replay."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import sys
import copy
import numpy as np
from assess_predictive_trials import ROOT,read,write,sha,episode,assert_reward_reconstruction
sys.path.insert(0,str(ROOT))
from assess_opening_recovery_risk import features
from smart_buildings.learning.selective_recovery_policy import recovery_features,recovery_prediction,SelectiveRecoveryPolicy

D=ROOT/'experiments/evidence/v58-selective-recovery-20261211'


def main():
    official=len(sys.argv)>1 and sys.argv[1]=='official'
    folder=ROOT/'experiments/evidence/v54-timed-vacant-floor-20261211'
    v56=ROOT/'experiments/evidence/v56-attended-repayment-20261211'
    parent=read(ROOT/read(folder/'protocol.json')['parent'])
    j=ROOT/'results/v32-joint-without-pressure-20261210/screen-building_train_1-fairbanks_1'
    _,m,_,jr=episode(j,parent['options'],4608)
    path=(D if official else folder)/'fairbanks_1.npz'
    assert sha(path)==(read(D/'report.json')['raw_sha256'] if official else read(folder/'fairbanks_1.json')['sha256'])
    with np.load(path,allow_pickle=False) as z:
        obs,aa,dd,rr=[z[k] for k in ('observations','actions','discrete','reward')]
        expected_changed=z['changed'] if official else None
    p=SelectiveRecoveryPolicy(m['meta'],None,m['config'],recovery_model=read(D/'model.json'),**parent['options'])
    different={}
    sample_rows=0
    for t in range(len(aa)):
        if t==4608:
            p.timed_floor=p.enable_recovery=False
        old_risk=p.risk_changes
        last_issue=len(p.risk_issues)
        probe=official and 0<=t-(p.current_issue if p.current_issue is not None else -1000)<24 and p.current_issue not in different and bool(p.risk_origins)
        shadow=copy.deepcopy(p) if probe else None
        cmd=p.get_action(obs[t])
        if official:
            np.testing.assert_array_equal(aa[t],cmd['continuous_action'])
            np.testing.assert_array_equal(dd[t],cmd['discrete_action'])
            assert expected_changed[t]==p.risk_changes-old_risk
        if shadow is not None:
            shadow.enable_recovery=False
            alt=shadow.get_action(obs[t])
            if any(not np.array_equal(cmd[k],alt[k]) for k in alt):
                different[p.current_issue if p.current_issue is not None else t]=t
        if len(p.risk_issues)>last_issue:
            issue,selected,rmax=p.risk_issues[-1]
            assert issue==t
            local=recovery_features(p,obs[t-288:t+1],aa[t-288:t],dd[t-288:t],p.recovery_window,t-p.last_closing)
            offline=features(p,obs,aa,dd,t,p.recovery_window,t-p.last_closing)
            np.testing.assert_array_equal(local,offline)
            pred=recovery_prediction(p.recovery_model,offline)
            assert rmax==pred.max() and selected<=len(pred)//4
            sample_rows+=len(pred)
        if not official:
            p.saved_actions[-1]=aa[t].copy()
            p.saved_discrete[-1]=dd[t].copy()
    receipt=dict(issues=p.risk_issues,feature_rows_exact=sample_rows,official=official,
                 fixed_tape_is_reward_evidence=official,actual_action_change_mornings=different,
                 source_hash=sha(__import__('pathlib').Path(__file__)))
    if official:
        r=read(D/'report.json')
        assert [tuple(v) for v in r['issues']]==p.risk_issues
        w=np.array([m['weights'][k] for k in ('productivity_weight','energy_cost_weight','carbon_emission_weight')]);w/=w.sum()
        assert_reward_reconstruction(rr,w)
        with np.load(v56/'joint.npz') as z: joint=np.concatenate((jr,z['reward']))
        with np.load(folder/'fairbanks_1.npz') as z: timed=z['reward']
        with np.load(v56/'timed.npz') as z: timed=np.concatenate((timed,z['reward']))
        with np.load(ROOT/parent['reference_roots']['v22']/'full-building_train_1-fairbanks_1/trajectory.npz') as z:
            v22=z['reward'][:len(rr)]
        gains=[1-rr[:,0].mean()/z[:,0].mean() for z in (joint,timed,v22)]
        np.testing.assert_allclose(gains,[r['gains'][k] for k in ('v32','v54','v22')],rtol=0,atol=1e-12)
        delta=float((rr[:,1]-joint[:,1]).mean()*w[0])
        assert np.isclose(delta,r['comfort_delta_vs_v32'],rtol=0,atol=1e-12)
        passed=bool(gains[0]>=.01 and gains[1]>0 and gains[2]>=.05 and delta<=.00002 and len(different)>=2)
        receipt.update(reward_verified=True,strict_gate_with_actual_changed_commands=passed)
    write(D/('verification.json' if official else 'feature_preflight.json'),receipt)
    print(sample_rows,len(different),receipt.get('strict_gate_with_actual_changed_commands'))


if __name__=='__main__':
    main()
