"""Disabled parity and bounded first-session heating protection checks."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import sys
import numpy as np
R=Path('/home/sora/Downloads/Smart_Buildings');D=Path(__file__).resolve().parent
V78=R/'experiments/evidence/v78-startup-cooling-guard-20261211'
sys.path[:0]=[str(D),str(V78),str(R/'scripts'),str(R)]
from policy import ObservedPresenceHeatingPolicy
from startup_cooling_guard_policy import StartupCoolingGuardPolicy
from assess_predictive_trials import read,write,sha
options=read(R/'experiments/evidence/v32-joint-without-pressure-20261210/protocol.json')['options']
options['recovery_model']=read(R/'experiments/evidence/v60-layout-load-recovery-20261211/model.json')
rows=[]
for building,weather in [('building_train_1','fairbanks_1'),('building_train_7','atlanta_8'),('building_train_7','fairbanks_7')]:
    meta=read(R/f'results/vacancy-thermal-20261208/full-{building}-{weather}/metadata.json')
    receipt=read(V78/f'transfer/dev-{weather}-candidate.json') if weather!='fairbanks_1' else read(V78/'train/full-fairbanks_1.json')
    source=Path(receipt['source']);assert sha(source)==receipt.get('sha256',receipt.get('source_hash'))
    with np.load(source) as z:obs,a,d=[z[k] for k in ('observations','actions','discrete')]
    disabled=ObservedPresenceHeatingPolicy(meta['meta'],None,meta['config'],startup_heating_guard=False,**options)
    enabled=ObservedPresenceHeatingPolicy(meta['meta'],None,meta['config'],**options)
    active=[]
    for t in range(8640):
        cmd=disabled.get_action(obs[t])
        np.testing.assert_array_equal(cmd['continuous_action'],a[t]);np.testing.assert_array_equal(cmd['discrete_action'],d[t])
        before=enabled.heating_guard_zone_calls
        proposed=enabled.get_action(obs[t])
        if enabled.heating_guard_zone_calls>before:
            assert enabled.last_presence is not None and enabled.observed_vacant and 1<=enabled.startup_session_steps<=12
            active.append(t)
        assert np.isfinite(proposed['continuous_action']).all() and (abs(proposed['continuous_action'])<=1).all()
        assert np.isin(proposed['discrete_action'],[0,1]).all()
    enabled.observed_vacant=True;enabled.preparing=False;enabled.startup_session_steps=3
    zone=enabled.zones[0];current=obs[500].copy()
    current[zone['lo_idx']],current[zone['hi_idx']]=294.7,297.7
    original=StartupCoolingGuardPolicy._zone_sensor_band(enabled,current,zone,280.,315.)
    modified=enabled._zone_sensor_band(current,zone,280.,315.)
    assert modified[1]==original[1]
    assert modified[0]==max(original[0],float(current[zone['lo_idx']])-.1+enabled.comfort_margin)
    assert abs(modified[0]+.1-(float(current[zone['lo_idx']])+enabled.comfort_margin))<1e-12
    saved_presence=enabled.last_presence
    enabled.last_presence=None
    assert enabled._zone_sensor_band(current,zone,280.,315.)==StartupCoolingGuardPolicy._zone_sensor_band(enabled,current,zone,280.,315.)
    enabled.last_presence=saved_presence
    enabled.startup_session_steps=13
    assert enabled._zone_sensor_band(current,zone,280.,315.)==StartupCoolingGuardPolicy._zone_sensor_band(enabled,current,zone,280.,315.)
    enabled.reset();assert enabled.heating_guard_zone_calls==0 and enabled.startup_session_steps==0 and enabled.last_presence is None
    rows.append(dict(pair=[building,weather],disabled_exact_commands=8640,enabled_valid_steps=8640,guard_only_first12=True,active_calls=active,upper_preserved=True,offset_and_margin_exact=True,reset_passes=True,source_sha256=sha(source)))
    print(weather,'checks passed',flush=True)
write(D/'check.json',dict(passes=True,rows=rows,policy_sha256=sha(D/'policy.py'),script_sha256=sha(Path(__file__)),scope='Full disabled parity and enabled own-telemetry scope only. Enabled history replay is not physical feedback reward.'))
