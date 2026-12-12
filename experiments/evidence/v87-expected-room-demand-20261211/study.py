"""Forecast relative room comfort weight from causal telemetry only."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import json
import pickle
import sys
import hashlib
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
R=Path('/home/sora/Downloads/Smart_Buildings');D=Path(__file__).resolve().parent
V79=R/'experiments/evidence/v79-action-residual-20261211'
sys.path[:0]=[str(V79),str(R/'scripts'),str(R)]
from engine import FeatureEngine,BASE_FEATURES
from assess_predictive_trials import read,write,sha,episode


def check():
    for source,digest in read(D/'manifest.json').items():
        assert sha(Path(source))==digest,source


def extract(weather):
    folder=R/f'results/vacancy-thermal-20261208/full-building_train_1-{weather}'
    summary,meta,obs,reward=episode(folder,read(folder/'summary.json')['options'],8640)
    audit=R/f'results/v23-audit-20261209/full-{weather}'
    audit_meta=read(audit/'metadata.json');audit_summary=read(audit/'summary.json')
    assert sha(audit/'diagnostics.npz')==audit_summary['diagnostics_sha256']
    assert audit_meta['reference_trajectory_sha256']==summary['trajectory_sha256']
    engine=FeatureEngine(meta['meta'],meta['config']);p=engine.policy
    assert audit_meta['zone_order']==[name.replace('VAV_','room_') for name in engine.names]
    with np.load(folder/'trajectory.npz') as z:actions,discrete=z['actions'],z['discrete']
    with np.load(audit/'diagnostics.npz') as z:counts=z['zone_occupancy']
    assert counts.shape==(8640,len(p.zones))
    n=len(p.zones);rows=[];labels=[];days=[];steps=[]
    for t in range(8640):
        command=dict(continuous_action=actions[t],discrete_action=discrete[t])
        engine.prepare(obs[t]);base=engine.context['base']
        _,raw=engine.candidate(command)
        if t>=288 and obs[t,p.comfort_now_idx]>.5 and obs[t,p.occupancy_index if hasattr(p,'occupancy_index') else p._name_to_idx['num_occupants']]>0 and counts[t].sum()>0:
            clock=np.tile(obs[t,[p.hod_sin_idx,p.hod_cos_idx,p.dow_sin_idx,p.dow_cos_idx]],(n,1))
            count_index=p._name_to_idx['num_occupants']
            movement=np.full((n,1),(obs[t,count_index]-obs[t-1,count_index])/n)
            centered=base[:,[6,8]]-np.median(base[:,[6,8]],axis=0)
            x=np.column_stack((base,clock,movement,centered)).astype(np.float32)
            y=n*counts[t]/counts[t].sum()
            np.testing.assert_allclose(y.mean(),1.,rtol=1e-12,atol=1e-12)
            rows.append(x);labels.append(y);days.extend([t//288]*n);steps.extend([t]*n)
        engine.commit(command,raw)
    x,y,day,step=np.vstack(rows),np.concatenate(labels),np.array(days),np.array(steps)
    np.savez_compressed(D/f'{weather}-features.npz',x=x,y=y,day=day,step=step)
    return dict(weather=weather,x=x,y=y,day=day,step=step,rooms=n,source_sha256=summary['trajectory_sha256'],audit_sha256=sha(audit/'diagnostics.npz'))


def normalize(prediction,rooms):
    weights=np.clip(prediction,.05,5.).reshape(-1,rooms)
    return (weights/weights.mean(1)[:,None]).ravel()


def main():
    check();protocol=read(D/'protocol.json')
    assert not (D/'report.json').exists() and not (D/'models.pkl').exists()
    cases=[extract(weather) for weather in ('fairbanks_1','phoenix_5')]
    train_x=np.vstack([r['x'][r['day']<14] for r in cases]);train_y=np.concatenate([r['y'][r['day']<14] for r in cases])
    models={}
    # Clock and aggregate-count features are identical across rooms, making
    # this ablation a test of global session information alone.
    global_columns=[24,27,28,29,30,31]
    for name,columns in [('global',global_columns),('full',list(range(train_x.shape[1])))]:
        model=HistGradientBoostingRegressor(loss='squared_error',max_iter=100,learning_rate=.08,
            max_leaf_nodes=15,min_samples_leaf=80,l2_regularization=1.,early_stopping=False,random_state=42)
        model.fit(train_x[:,columns],train_y)
        models[name]=(model,columns)
    with (D/'models.pkl').open('wb') as stream:pickle.dump(models,stream)
    rows=[]
    for case in cases:
        mask=case['day']>=21;x,y=case['x'][mask],case['y'][mask]
        errors={'uniform':y-1.};predictions={'uniform':np.ones_like(y)}
        metrics={}
        for name,(model,columns) in models.items():
            predictions[name]=normalize(model.predict(x[:,columns]),case['rooms'])
            errors[name]=predictions[name]-y
        for name,error in errors.items():
            weights=predictions[name]
            metrics[name]=dict(mse=float(np.mean(error**2)),mae=float(np.mean(abs(error))),
                 weight_quantiles=np.quantile(weights,[0,.01,.05,.5,.95,.99,1]).tolist(),
                 low_weight_fraction=float(np.mean(weights<.3)),
                 actual_mean_share_when_weight_below03=float(y[weights<.3].mean()) if (weights<.3).any() else None)
        gain=1-metrics['full']['mse']/metrics['uniform']['mse']
        np.savez_compressed(D/f'{case["weather"]}-test.npz',truth=y,day=case['day'][mask],step=case['step'][mask],**predictions)
        rows.append(dict(weather=case['weather'],test_rows=len(y),metrics=metrics,relative_mse_reduction=gain,source_sha256=case['source_sha256'],audit_sha256=case['audit_sha256']))
    checks=dict(each_climate_mse_reduction_at_least10pct=all(r['relative_mse_reduction']>=.10 for r in rows),
                each_beats_global_ablation=all(r['metrics']['full']['mse']<r['metrics']['global']['mse'] for r in rows))
    check()
    result=dict(rows=rows,checks=checks,qualifies_control_feasibility_study=all(checks.values()),features=34,train_rows=len(train_y),model_sha256=sha(D/'models.pkl'),scope=protocol['scope'],
        limitations='Known one-geometry chronological test from reused research data. Privileged reward occupancy is a supervised label only. Prediction metrics do not qualify a controller, actual totalreward saving, geometry transfer or Kaggle score.',source_sha256=sha(Path(__file__)))
    write(D/'report.json',result)
    print(result,flush=True)


if __name__=='__main__':main()
