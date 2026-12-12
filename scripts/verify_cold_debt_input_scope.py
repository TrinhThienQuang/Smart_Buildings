#!/usr/bin/env python3
"""Input scope and disabled-flag parity on the old joint command tape."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from assess_predictive_trials import read,write,sha,episode
from smart_buildings.learning.cold_debt_preparation_policy import ColdDebtPreparationPolicy


def main():
    d=ROOT/'experiments/evidence/v43-cold-debt-preparation-20261211';pr=read(d/'protocol.json')
    old=read(ROOT/pr['joint_protocol']);ref=ROOT/pr['joint_reference']
    _,meta,obs,_=episode(ref,old['options'],pr['steps'])
    with np.load(ref/'trajectory.npz') as z:actions,discrete=z['actions'],z['discrete']
    keep=read(ROOT/pr['observation_scope'])['kept_indices'];unused=[i for i in range(obs.shape[1]) if i not in keep]
    disabled=ColdDebtPreparationPolicy(meta['meta'],None,meta['config'],cold_debt_preparation=False,**old['options'])
    ps=[ColdDebtPreparationPolicy(meta['meta'],None,meta['config'],**pr['options']) for _ in range(3)]
    for t in range(pr['steps']):
        a=disabled.get_action(obs[t]);np.testing.assert_array_equal(a['continuous_action'],actions[t]);np.testing.assert_array_equal(a['discrete_action'],discrete[t])
        expected=None
        for k,p in enumerate(ps):
            row=obs[t].copy()
            if k:row[unused]=(-1234.,1234.)[k-1]
            a=p.get_action(row)
            if expected is None:expected=a
            else:
                for name in a:np.testing.assert_array_equal(a[name],expected[name])
    assert all(sha(ROOT/f)==h for f,h in pr['sources'].items())
    write(d/'input_scope_verification.json',{'verifier_sha256':sha(Path(__file__)),'all4608disabled_actions_exact_v32reference':True,
          'all4608enabled_actions_exact_under_both_unused_fills':True,'unused_fields':len(unused),'enabled_fixed_telemetry_early_zone_calls':ps[0].cold_debt_zone_calls,
          'scope':'Fixedpasttelemetry/parityonly, not actual feedbackreward or qualification of this newcontroller.'})
    print({'disabled4608exact':True,'input_scope_exact':True},flush=True)


if __name__=='__main__':main()
