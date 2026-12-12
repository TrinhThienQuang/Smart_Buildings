#!/usr/bin/env python3
"""Compare our thermal model structures on time-held-out train telemetry.

This is one-step prediction diagnosis, not closed-loop policy validation.
No external competition solution code or parameters are used.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import lsq_linear

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from smart_buildings.learning.thermal_load_policy import ThermalLoadPolicy

out=ROOT/'experiments/evidence/economic-thermal-20261208/arx_online_diagnosis.json'
rows=[]
for tag in ('fairbanks1','phoenix5','singapore1','denver2','atlanta6'):
    p=ROOT/'artifacts/thermal-profile'/('load-v2-full-'+tag)
    m=json.loads((p/'metadata.json').read_text());cfg=m['plant_config']
    policy=ThermalLoadPolicy(m,None,cfg,variant='load_v2')
    with np.load(p/'trajectory.npz',allow_pickle=False) as x:
        obs=x['observations'];a=x['actions'];d=x['discrete']
        t=obs[:,policy.t_indices].astype(float)*policy._zone_std+policy._zone_mean
        n=len(a)-1
        start=t[1:n+1];end=t[2:n+2]
        g=np.zeros_like(start,dtype=float);s=g.copy();coil=g.copy();outside=g.copy()
        for i in range(n):
            g[i],s[i],coil[i]=policy._physical({'continuous_action':a[i],'discrete_action':d[i]},obs[i],start[i])
            for ctrl,inds in zip(policy.ahu_controllers,policy.groups):outside[i,inds]=obs[i,ctrl['oat_idx']]
        q=coil+g*(s-end);dt=end-start
        order=[m['diagnostic_vav_order'].index(z['vav_id']) for z in policy.zones]
        alignment=float(abs(end-x['diagnostic_actual_temperature'][:n,order]).max())
    if alignment>3e-5:raise ValueError('Temperature/action alignment failed')
    # Reproduce only the observer on recorded commands. Allocation is not
    # re-run and neither future temperatures nor simulator diagnostics enter
    # any observer update. Future observed temperatures are labels only.
    policy.reset();now_errors=[];next_errors=[]
    for i in range(n):
        observation=obs[i].astype(float)
        now,free=policy._update(t[i])
        action={'continuous_action':a[i],'discrete_action':d[i]}
        pg,ps,pc=policy._physical(action,observation,now)
        response=policy.theta[:,1]/1000
        predicted=(free+response*(pc+pg*ps))/(1+response*pg)
        now_errors.append(now-start[i]);next_errors.append(predicted-end[i])
        policy.history.append(({k:v.copy() for k,v in action.items()},observation.copy()))
    online={}
    for label,error in [('current_state',now_errors),('next_state',next_errors)]:
        error=np.asarray(error)
        online[label]={'rmse_all_k':float(np.sqrt(np.mean(error**2))),
                       'rmse_after_first_week_k':float(np.sqrt(np.mean(error[2016:]**2))),
                       'absolute_error_quantiles_k':np.quantile(abs(error),[.5,.9,.99,1.]).tolist()}
    cut=5760
    errors={'difference_arx':[],'exchange_arx':[]};parameters=[]
    for z in range(len(policy.zones)):
        y=dt[1:,z]
        for name in errors:
            extended=name=='exchange_arx'
            columns=[dt[:-1,z],(q[1:,z]-q[:-1,z])/1000]
            if extended:columns += [q[:-1,z]/1000,(outside[1:,z]-end[1:,z])/20]
            columns += [np.ones(len(y))]
            design=np.column_stack(columns)
            lower=[.05,.01,0.,0.,-.15] if extended else [.05,.01,-.15]
            upper=[.98,3.,.1,.5,.15] if extended else [.98,3.,.15]
            fit=lsq_linear(design[:cut],y[:cut],bounds=(lower,upper),tol=1e-9).x
            aa,bb=fit[:2];dd,ee=(fit[2],fit[3]) if extended else (0.,0.)
            numerator=(aa*dt[:-1,z]+bb*(coil[1:,z]+g[1:,z]*(s[1:,z]-start[1:,z])-q[:-1,z])/1000
                       +dd*q[:-1,z]/1000+ee*(outside[1:,z]-start[1:,z])/20+fit[-1])
            predicted=numerator/(1+bb*g[1:,z]/1000+ee/20)
            errors[name].extend((predicted[cut:]-y[cut:]).tolist())
            if extended:parameters.append(fit.tolist())
    rmse={k:float(np.sqrt(np.mean(np.square(v)))) for k,v in errors.items()}
    row={'profile':tag,'training_steps':cut,'held_out_steps':n-1-cut,'zones':len(policy.zones),
         'sensor_actual_alignment_max_k':alignment,'rmse_k':rmse,
         'relative_rmse_reduction':1-rmse['exchange_arx']/rmse['difference_arx'],
         'online_delayed_observer':online,
         'online_final_parameter_median':np.median(policy.theta,axis=0).tolist(),
         'exchange_parameter_median':np.median(parameters,axis=0).tolist(),
         'trajectory_sha256':hashlib.sha256((p/'trajectory.npz').read_bytes()).hexdigest()}
    rows.append(row);print(json.dumps(row),flush=True)
out.write_text(json.dumps({'scope':'Own train telemetry only. Time-held-out one-step prediction with observed current temperature; not a delayed-observer or closed-loop score test.',
    'hypothesis':'Add persistent HVAC load and current outside-to-room heat exchange to our difference ARX, with positive physical bounds.',
    'parameter_order':['a_delta_temperature','b_delta_hvac','d_persistent_hvac','e_outside_exchange','c_drift'],
    'rows':rows},indent=2)+'\n')
