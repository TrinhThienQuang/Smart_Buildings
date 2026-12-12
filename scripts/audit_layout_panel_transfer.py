"""Check the V63 month by paired building exclusions and two chronological halves."""
from pathlib import Path
import numpy as np
from assess_predictive_trials import ROOT,read,write,sha,episode,assert_reward_reconstruction

D=ROOT/'experiments/evidence/v63-layout-panel-20261211'
P=read(ROOT/'experiments/evidence/v32-joint-without-pressure-20261210/protocol.json')


def main():
    report=read(D/'full-panel.json')
    assert [r['pair'] for r in report['rows']]==P['pairs']
    states=[]
    for row in report['rows']:
        b,w=row['pair']
        folder=ROOT/P['reference_roots']['v22']/f'full-{b}-{w}'
        _,meta,_,base=episode(folder,read(folder/'summary.json')['options'],8640)
        path=ROOT/row['source']
        assert sha(path)==row['source_hash']
        with np.load(path) as z:
            cand=z['reward']
        weights=np.array([meta['weights'][k] for k in ('productivity_weight','energy_cost_weight','carbon_emission_weight')])
        weights/=weights.sum()
        assert_reward_reconstruction(cand,weights)
        states.append((b,w,base,cand,weights))

    def measure(group,start=0,end=8640):
        means=[[-b[start:end,0].mean(),-c[start:end,0].mean()] for _,_,b,c,_ in group]
        base,candidate=np.array(means).mean(0)
        component=np.mean([(c[start:end,1:]-b[start:end,1:]).mean(0)*w for _,_,b,c,w in group],axis=0)
        return dict(baseline=base,candidate=candidate,relative_gain=1-candidate/base,component_deltas=component.tolist())
    month=measure(states)
    np.testing.assert_allclose(month['relative_gain'],report['mean_gain'],atol=1e-14,rtol=0)
    short=measure(states,0,4608)
    np.testing.assert_allclose(short['relative_gain'],read(D/'screen-panel.json')['mean_gain'],atol=1e-14,rtol=0)
    buildings=sorted(set(s[0] for s in states))
    halves=[dict(pair=[b,w],first=measure([s],0,4320),second=measure([s],4320,8640)) for s in states for b,w in [s[:2]]]
    leave={b:measure([s for s in states if s[0]!=b]) for b in buildings}
    gains=np.array([1-s[3][:,0].mean()/s[2][:,0].mean() for s in states])
    result=dict(month=month,first_16_days=short,last_14_days=measure(states,4608,8640),
        first_half=measure(states,0,4320),second_half=measure(states,4320,8640),pairs_by_half=halves,
        omit_building=leave,range_under_arbitrary_reweighting_of_these_five_only=[gains.min(),gains.max()],
        public_relative_reduction_needed=1-.0095/.01028,scope='Sensitivity within these five fixed training cases. These are not random draws from the hidden test.')
    write(D/'month_sensitivity.json',result)
    print(month['relative_gain'],result['last_14_days']['relative_gain'],{b:r['relative_gain'] for b,r in leave.items()},flush=True)


if __name__=='__main__':
    main()
