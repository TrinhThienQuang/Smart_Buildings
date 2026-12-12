"""Reference parity, original ramp origins and monotone preparation advancement."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import sys
import numpy as np
R=Path('/home/sora/Downloads/Smart_Buildings');D=Path(__file__).resolve().parent;V78=R/'experiments/evidence/v78-startup-cooling-guard-20261211'
sys.path[:0]=[str(D),str(V78),str(R/'scripts'),str(R)]
from policy import IntervalEndPreparationPolicy
from startup_cooling_guard_policy import StartupCoolingGuardPolicy
from assess_predictive_trials import read,write,sha
options=read(R/'experiments/evidence/v32-joint-without-pressure-20261210/protocol.json')['options'];options['recovery_model']=read(R/'experiments/evidence/v60-layout-load-recovery-20261211/model.json')


class Probe(IntervalEndPreparationPolicy):
    def _zone_sensor_band(self,obs,zone,lo,hi):
        before=self.remaining_hours
        result=super()._zone_sensor_band(obs,zone,lo,hi)
        assert self.remaining_hours==before
        original=StartupCoolingGuardPolicy._zone_sensor_band(self,obs,zone,lo,hi)
        if self.preparing:
            assert result[0]>=original[0]-1e-12 and result[1]<=original[1]+1e-12
            duration=self.zone_recovery[zone['vav_id']][1]
            assert duration+1e-8>=before
        else:assert result==original
        return result


rows=[]
for b,w in read(D/'protocol.json')['pairs']:
    meta=read(R/f'results/vacancy-thermal-20261208/full-{b}-{w}/metadata.json');receipt=read(V78/f'train/full-{w}.json');source=Path(receipt['source']);assert sha(source)==receipt['source_hash']
    with np.load(source) as z:obs,a,d=[z[k] for k in ('observations','actions','discrete')]
    disabled=IntervalEndPreparationPolicy(meta['meta'],None,meta['config'],interval_end_preparation=False,**options);enabled=Probe(meta['meta'],None,meta['config'],**options)
    first=None
    for t in range(8640):
        cmd=disabled.get_action(obs[t]);np.testing.assert_array_equal(cmd['continuous_action'],a[t]);np.testing.assert_array_equal(cmd['discrete_action'],d[t])
        cmd=enabled.get_action(obs[t]);aa,dd=cmd['continuous_action'],cmd['discrete_action']
        assert np.isfinite(aa).all() and (abs(aa)<=1).all() and np.isin(dd,[0,1]).all()
        if first is None and (not np.array_equal(aa,a[t]) or not np.array_equal(dd,d[t])):first=t
    calls=enabled.interval_end_zone_calls;assert calls>0
    enabled.reset();assert enabled.interval_end_zone_calls==0 and enabled.remaining_hours==0 and enabled.zone_recovery=={}
    row=dict(pair=[b,w],disabled_exact_commands=8640,enabled_valid_commands=8640,original_remaining_exactly_restored=True,original_initial_durations_retained=True,preparation_bands_only_advance=True,first_reference_command_difference=first,changed_zone_calls=calls,reset=True,source_sha256=sha(source))
    rows.append(row);print(row,flush=True)
write(D/'check.json',dict(passes=True,rows=rows,policy_sha256=sha(D/'policy.py'),script_sha256=sha(Path(__file__)),scope='Read-only technical preflight on past reference observations, not physical candidate reward. Probe invokes an extra original band evaluation only for verification; diagnostic counters do not drive decisions.'))
