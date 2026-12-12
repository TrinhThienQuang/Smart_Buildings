"""Bound pure intraday shifting of recorded heating and cooling using official tariffs."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import sys
import numpy as np
import pandas as pd
from assess_predictive_trials import ROOT,read,write,sha
sys.path.insert(0,str(ROOT))
from smart_buildings.evaluate import load_hybrid_environment
from smart_buildings.smart_control.utils.conversion_utils import pandas_to_proto_timestamp,proto_to_pandas_timestamp

D=ROOT/'experiments/evidence/v51-tariff-shift-20261211'


def measure(name,pr):
    folder=ROOT/'results/v23-audit-20261209'/name
    sm,am=read(folder/'summary.json'),read(folder/'metadata.json')
    assert sha(folder/'diagnostics.npz')==sm['diagnostics_sha256'] and sha(folder/'metadata.json')==sm['metadata_sha256']
    ref=ROOT/am['reference_profile']
    m=read(ref/'metadata.json')
    assert all(sha(ROOT/f)==h for f,h in am['sources'].items())
    config=ROOT/'smart_buildings/training_scenarios'/m['building']/m['weather']/'config.gin'
    env=load_hybrid_environment(config)
    env.metrics_path=None
    env.reset(seed=m['seed'])
    r=env.reward_function
    sim=env.building.simulator
    delta=pd.Timedelta(sim.time_step_sec,unit='s')
    first=proto_to_pandas_timestamp(pandas_to_proto_timestamp(sim.current_timestamp+delta))
    rm=r.json_metadata
    assert rm==am['reward_metadata']
    norm=np.array([rm['max_electricity_rate'],rm['max_natural_gas_rate']])
    weights=r.weights
    we=weights['energy_cost_weight']/sum(weights.values())
    wc=weights['carbon_emission_weight']/sum(weights.values())
    with np.load(folder/'diagnostics.npz') as z:
        loss,power,coil=z['loss_components'],z['actual_power_w'],z['heat_balance'][:,0]
        base=float(-z['reward'][:,0].mean())
    cache={}
    rates=[]
    for stamp in pd.date_range(first,periods=len(loss),freq=delta):
        key=stamp.floor('h')
        if key not in cache:
            models=[r._electricity_energy_cost,r._natural_gas_energy_cost]
            cost=np.array([k.cost(stamp,stamp+delta,1.) for k in models])
            carbon=np.array([k.carbon(stamp,stamp+delta,1.) for k in models])
            cache[key]=we*cost/(cost@norm)+wc*carbon/(carbon@norm)
        rates.append(cache[key])
    rates=np.array(rates)
    errors=[abs(rates[:,0]*power[:,1]-loss[:,2]).max(),abs(rates[:,1]*coil-loss[:,4]).max()]
    assert max(errors)<2e-6,errors
    n=pr['lookback_calls']
    cheapest=np.lib.stride_tricks.sliding_window_view(np.pad(rates,((n,0),(0,0)),mode='edge'),n+1,axis=0).min(axis=2)
    credits=((rates-cheapest)*np.column_stack((power[:,1],coil))).mean(0)
    row=dict(weather=m['weather'],baseline=base,ideal_cooling_credit=float(credits[0]),ideal_heating_credit=float(credits[1]),
             optimistic_fraction=float(sum(credits)/base),max_weighted_meter_errors=np.asarray(errors).tolist())
    write(D/(name+'.json'),row)
    print(row,flush=True)


if __name__=='__main__':
    pr=read(D/'protocol.json')
    if len(sys.argv)>1:
        assert sys.argv[1] in pr['pairs']
        measure(sys.argv[1],pr)
    else:
        rows=[read(D/(p+'.json')) for p in pr['pairs']]
        pooled=sum(r['ideal_cooling_credit']+r['ideal_heating_credit'] for r in rows)/sum(r['baseline'] for r in rows)
        write(D/'report.json',dict(rows=rows,pooled_upper_fraction=pooled,pursue_tariff_only=pooled>=.03 or any(r['optimistic_fraction']>=.05 for r in rows)))
        print(pooled)
