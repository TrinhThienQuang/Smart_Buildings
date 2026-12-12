"""Causal recovery of the current room temperature from a delayed instrument."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import sys
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from assess_opening_recovery_risk import ROOT,read,write,sha,episode,VacancyAwareThermalPolicy
from smart_buildings.learning.layout_recovery_policy import room_layout,room_labels

D=ROOT/'experiments/evidence/v68-delayed-state-20261211'
V57=ROOT/'experiments/evidence/v57-opening-risk-20261211'
V63=ROOT/'experiments/evidence/v63-layout-panel-20261211'
V45=ROOT/'experiments/evidence/v45-orthogonal-spatial-20261211'


def adjacency(meta,names):
    z=np.asarray(meta['zone_map'])
    labels=room_labels(z==0)
    order=np.array([int(x[4:]) for x in names])
    n=len(order)
    counts=np.zeros((n+1,n+1))
    for m,l in ((z,labels),(z.T,labels.T)):
        # Each separating wall pixel has a distinct room immediately on either side.
        left,right=l[:,:-2],l[:,2:]
        edge=(m[:,1:-1]==1)&(left>0)&(right>0)&(left!=right)
        np.add.at(counts,(left[edge],right[edge]),1)
        np.add.at(counts,(right[edge],left[edge]),1)
    matrix=counts[np.ix_(order,order)]
    empty=matrix.sum(1)==0
    matrix[empty,empty]=1
    return matrix/matrix.sum(1)[:,None]


def extract(m,obs,a,d,first,stride,check=None):
    p=VacancyAwareThermalPolicy(m['meta'],None,m['config'],**{k:v for k,v in m['options'].items() if k in ORIGINAL_OPTIONS})
    names=[z['vav_id'] for z in p.zones]
    shape,rel=room_layout(m['meta'],names)
    graph=adjacency(m['meta'],names)
    temps=obs[:,p.t_indices].astype(float)*p._zone_std+p._zone_mean
    prev=temps[0]
    errors=[]
    rows=[]
    outcomes=[]
    for t in range(len(a)):
        y=temps[t]
        now,free=p._update(y)
        errors.append(y-prev)
        if check is not None:
            np.testing.assert_array_equal(now,check[t])
        if t>=first and t%stride==0:
            last,old_obs=p.history[-1]
            g,supply,coil=p._physical(last,old_obs,y)
            past=np.stack(errors[-6:])
            oat=obs[t,p.ahu_controllers[0]['oat_idx']]
            local=np.zeros(len(y))
            for group in p.groups:
                local[group]=y[group].mean()-y[group]
            movement=y-temps[t-1]
            columns=(now-y,movement,y-temps[t-6],y-temps[t-24],oat-y,errors[-1],errors[-2],past.mean(0),
                     p.theta[:,0],p.theta[:,1],coil/1000,g*(supply-now)/1000,p.previous_q/1000,local)
            features=np.column_stack((*columns,shape,rel,graph@y-y,graph@movement-movement,shape[:,2]*(oat-y)))
            rows.append(features)
            outcomes.append(temps[t+1]-now)
        p.history.append((dict(continuous_action=a[t],discrete_action=d[t]),obs[t].astype(float)))
        prev=now.copy()
    return np.vstack(rows).astype(np.float32),np.concatenate(outcomes)


ORIGINAL_OPTIONS=set(read(ROOT/'results/vacancy-thermal-20261208/full-building_train_1-fairbanks_1/summary.json')['options'])


def data(name):
    sources=read(V57/'report.json')['sources']
    if name.isdigit():
        row=sources[int(name)]
        folder=ROOT/row['profile']
        s,m,obs,_=episode(folder,read(folder/'summary.json')['options'],8640)
        assert row['sha256']==s['trajectory_sha256']
        first,stride=288,7
        file=folder/'trajectory.npz'
        with np.load(file) as z:
            a,d=z['actions'],z['discrete']
        check=None
        audit=ROOT/'results/v23-audit-20261209'/('full-'+m['weather'])
        if audit.exists():
            assert sha(audit/'diagnostics.npz')==read(audit/'summary.json')['diagnostics_sha256']
            p=VacancyAwareThermalPolicy(m['meta'],None,m['config'],**m['options'])
            reconstructed=obs[1:,p.t_indices].astype(float)*p._zone_std+p._zone_mean
            with np.load(audit/'diagnostics.npz') as z:
                check=z['controller_now']
                assert np.max(abs(z['zone_temperature_start']-reconstructed))<1e-3
    elif name in ('fairbanks_1','phoenix_5'):
        result=read(V63/f'full-{name}.json')
        file=ROOT/result['source']
        assert sha(file)==result['source_hash']
        m=read(ROOT/'results/vacancy-thermal-20261208'/('full-building_train_1-'+name)/'metadata.json')
        with np.load(file) as z:
            obs,a,d=z['observations'],z['actions'],z['discrete']
        first,stride,check=288,1,None
    else:
        assert name in ('baseline','excited')
        parent=read(ROOT/'experiments/evidence/v35-controlled-excitation-20261211/protocol.json')
        orig=ROOT/parent['reference_profile']
        _,m,start,_=episode(orig,parent['options'],8640)
        origin=744
        file=V45/f'origin-{origin}'/(name+'.npz')
        assert sha(file)==read(V45/'report.json')['rows'][str(origin)]['sha256'][file.name]
        with np.load(file) as z,np.load(orig/'trajectory.npz') as ref:
            np.testing.assert_array_equal(start[origin],z['observations'][0])
            obs=np.concatenate((start[:origin],z['observations']))
            a=np.concatenate((ref['actions'][:origin],z['actions']))
            d=np.concatenate((ref['discrete'][:origin],z['discrete']))
        first,stride,check=origin+1,1,None
    x,y=extract(m,obs,a,d,first,stride,check)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    raw=D/f'features-{name}.npz'
    np.savez_compressed(raw,x=x,y=y)
    write(D/f'features-{name}.json',dict(building=m['building'],weather=m['weather'],source_sha256=sha(file),features_sha256=sha(raw),rows=len(y)))
    print(name,len(y),flush=True)


def learn():
    def load(name):
        sm=read(D/f'features-{name}.json')
        f=D/f'features-{name}.npz'
        assert sha(f)==sm['features_sha256']
        with np.load(f) as z:
            return z['x'],z['y'],sm['building']
    n=len(read(V57/'report.json')['sources'])
    train=[]
    test={}
    for i in range(n):
        x,y,b=load(str(i))
        if b in ('building_train_7','building_train_8'):
            test.setdefault(b,[]).append((x,y))
        else:
            train.append((x,y,b))
    X=np.vstack([v[0] for v in train])
    Y=np.concatenate([v[1] for v in train])
    counts={b:sum(len(y) for _,y,other in train if other==b) for _,_,b in train}
    weights=np.concatenate([np.full(len(y),len(Y)/(len(counts)*counts[b])) for _,y,b in train])
    models=[]
    for width in (14,X.shape[1]):
        model=HistGradientBoostingRegressor(loss='squared_error',max_iter=100,learning_rate=.08,max_leaf_nodes=15,
                  min_samples_leaf=80,l2_regularization=1.,early_stopping=False,random_state=42)
        model.fit(X[:,:width],Y,sample_weight=weights)
        models.append((width,model))
    for name in ('fairbanks_1','phoenix_5','baseline','excited'):
        x,y,_=load(name)
        test[name]=[(x,y)]
    test['held_pooled']=test['building_train_7']+test['building_train_8']
    result={}
    def metrics(e):
        return dict(rmse=float(np.sqrt(np.mean(e**2))),mae=float(np.mean(abs(e))),p95=float(np.quantile(abs(e),.95)))
    for key,parts in test.items():
        x=np.vstack([p[0] for p in parts])
        y=np.concatenate([p[1] for p in parts])
        out={'rooms_times':len(y),'raw':metrics(y)}
        for label,(width,model) in zip(('local','layout'),models):
            pred=np.clip(model.predict(x[:,:width]),-2.,2.)
            out[label]=metrics(y-pred)
        out['gain']=1-out['layout']['rmse']/out['raw']['rmse']
        result[key]=out
    pooled=result['held_pooled']
    passed=pooled['gain']>=.20 and pooled['layout']['p95']<=pooled['raw']['p95'] and min(v['gain'] for v in result.values())>0
    write(D/'report.json',dict(train_buildings=counts,test=result,passes=bool(passed),source_sha256=sha(Path(__file__))))
    print({k:v['gain'] for k,v in result.items()},passed,flush=True)


if __name__=='__main__':
    if sys.argv[1]=='learn':
        learn()
    else:
        data(sys.argv[1])
