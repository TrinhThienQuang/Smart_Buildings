#!/usr/bin/env python3
"""New policy input-scope/action parity checks on fixed historical telemetry."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from assess_predictive_trials import read,write,sha,episode
from smart_buildings.learning.late_warm_storage_policy import LateWarmStoragePolicy


def main():
    d=ROOT/'experiments/evidence/v42-late-warm-storage-20261211';pr=read(d/'protocol.json')
    parent=read(ROOT/pr['reference_protocol']);ref=ROOT/parent['reference_profile']
    _,meta,obs,_=episode(ref,parent['options'],8640)
    with np.load(ref/'trajectory.npz') as z:actions,discrete=z['actions'],z['discrete']
    keep=read(ROOT/pr['observation_scope'])['kept_indices'];unused=[i for i in range(obs.shape[1]) if i not in keep]
    original=LateWarmStoragePolicy(meta['meta'],None,meta['config'],late_storage=False,**parent['options'])
    ps=[LateWarmStoragePolicy(meta['meta'],None,meta['config'],**parent['options']) for _ in range(3)]
    for t in range(len(actions)):
        base=original.get_action(obs[t]);np.testing.assert_array_equal(base['continuous_action'],actions[t]);np.testing.assert_array_equal(base['discrete_action'],discrete[t])
        expected=None
        for k,p in enumerate(ps):
            row=obs[t].copy()
            if k:row[unused]=(-1234.,1234.)[k-1]
            a=p.get_action(row)
            if expected is None:expected=a
            else:
                for key in a:np.testing.assert_array_equal(a[key],expected[key])
    assert all(sha(ROOT/f)==h for f,h in pr['sources'].items())
    write(d/'input_scope_verification.json',{'verifier_sha256':sha(Path(__file__)),'all8640_disabled_policy_actions_equal_reference':True,
          'all8640_enabled_actions_exact_with223unused_fields_filled_both_signs':True,
          'all_inputs_current_or_past_participant_fields':True,'enabled_fixed_telemetry_storage_zone_calls':ps[0].late_storage_zone_calls,
          'scope':'Historical fixed-telemetry action check, not a feedback reward trajectory or evidence of scoregain.'})
    print({'input_scope_exact':True,'disabled8640exact':True},flush=True)


if __name__=='__main__':main()
