"""Disabled command parity and explicit short/long vacancy band checks."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import sys,json,hashlib
import numpy as np
R=Path('/home/sora/Downloads/Smart_Buildings');D=Path(__file__).resolve().parent
V78=R/'experiments/evidence/v78-startup-cooling-guard-20261211'
sys.path[:0]=[str(D),str(V78),str(R)]
from policy import ShortVacancyFloorPolicy
from startup_cooling_guard_policy import StartupCoolingGuardPolicy
read=lambda p:json.loads(Path(p).read_text());sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
options=read(R/'experiments/evidence/v32-joint-without-pressure-20261210/protocol.json')['options']
options['recovery_model']=read(R/'experiments/evidence/v60-layout-load-recovery-20261211/model.json')
rows=[]
for weather in ('fairbanks_1','phoenix_5'):
    meta=read(R/f'results/vacancy-thermal-20261208/full-building_train_1-{weather}/metadata.json')
    receipt=read(V78/f'train/full-{weather}.json');source=Path(receipt['source']);assert sha(source)==receipt['source_hash']
    with np.load(source) as z:obs,actions,discrete=[z[k] for k in ('observations','actions','discrete')]
    p=ShortVacancyFloorPolicy(meta['meta'],None,meta['config'],short_vacancy_floor=False,**options)
    for t in range(8640):
        action=p.get_action(obs[t]);np.testing.assert_array_equal(action['continuous_action'],actions[t]);np.testing.assert_array_equal(action['discrete_action'],discrete[t])
    zone=p.zones[0];p.short_vacancy_floor=True;p.preparing=True;p.remaining_hours=2.;p.last_presence=p.risk_step-100
    current=obs[0].copy();current[p.comfort_now_idx]=current[p.comfort_soon_idx]=0
    original=StartupCoolingGuardPolicy._zone_sensor_band(p,current,zone,270.,310.)
    altered=p._zone_sensor_band(current,zone,270.,310.)
    assert altered==(original[0]-7.5,original[1])
    p.last_presence=p.risk_step-288
    assert p._zone_sensor_band(current,zone,270.,310.)==original
    p.last_presence=None
    assert p._zone_sensor_band(current,zone,270.,310.)==original
    p.last_presence=p.risk_step-100
    for index in (p.comfort_now_idx,p.comfort_soon_idx):
        changed=current.copy();changed[index]=1
        expected=StartupCoolingGuardPolicy._zone_sensor_band(p,changed,zone,270.,310.)
        assert p._zone_sensor_band(changed,zone,270.,310.)==expected
    p.reset();assert p.short_floor_zone_calls==0 and p.last_presence is None
    rows.append(dict(weather=weather,exact_disabled_commands=8640,short_gap_2h_lower_offset=-7.5,long_or_unknown_unchanged=True,authoritative_flags_take_precedence=True,upper_unchanged=True,reset_passes=True,source_sha256=sha(source)))
    print(weather,'checks passed',flush=True)
(D/'check.json').write_text(json.dumps(dict(passes=True,rows=rows,policy_sha256=sha(D/'policy.py'),script_sha256=sha(Path(__file__))),indent=2)+'\n')
