import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import json,hashlib
import numpy as np
from scipy.optimize import lsq_linear
source=Path('/tmp/variable-physical-graph-v73')
# Prefix defines data loading and fitting without reading original held branches.
exec((source/'run.py').read_text().split('models={')[0])
import ast
helpers=ast.parse((source/'run.py').read_text())
helpers.body=[node for node in helpers.body if isinstance(node,ast.FunctionDef) and node.name in ('radius','metrics')]
exec(compile(helpers,str(source/'run.py'),'exec'))
D=Path('/tmp/physical-forcing-memory-diagnosis')


def design(item,z,lag):
    y,q=item['y'],item['q']
    before=np.vstack((np.zeros((1,n)),y[:-1]))
    older=np.vstack((np.zeros((2,n)),y[:-2]))
    cols=[-before[:,z],before[:,z]-older[:,z],before@G[z]-before[:,z],q[:,0,z],q[:,1,z]]
    if lag:
        oldq=np.concatenate((np.zeros_like(q[:1]),q[:-1]))
        cols.extend([oldq[:,0,z],oldq[:,1,z]])
    return np.column_stack(cols),np.diff(np.r_[0.,y[:,z]])


def fit_memory(items,lag):
    coefs=[]
    correlations=[]
    for z in range(n):
        pairs=[design(item,z,lag) for item in items]
        X=np.vstack([x for x,y in pairs])
        target=np.concatenate([y for x,y in pairs])
        w=np.concatenate([np.full(len(y),1/len(y)) for x,y in pairs])
        scale=np.sqrt(np.average(X**2,weights=w,axis=0))
        scale=np.where(scale>1e-12,scale,1.)
        low=np.array([0.,0.,0.,0.,0.]+([-3.,-3.] if lag else []))*scale
        high=np.array([.5,.95,.25,3.,3.]+([0.,0.] if lag else []))*scale
        matrix=np.vstack((X/scale*np.sqrt(w[:,None]),np.sqrt(.001*w.sum())*np.eye(len(scale))))
        label=np.r_[target*np.sqrt(w),np.zeros(len(scale))]
        sol=lsq_linear(matrix,label,bounds=(low,high),tol=1e-12,max_iter=300)
        assert sol.success
        coef=sol.x/scale
        coefs.append(coef)
        before=[]
        after=[]
        for x,y in pairs:
            residual=y-x@coef
            before.extend(residual[:-1])
            after.extend(residual[1:])
        correlations.append(float(np.corrcoef(before,after)[0,1]))
    return np.stack(coefs),np.asarray(correlations)


def recursive(item,coef,lag):
    prior=np.zeros(n)
    older=np.zeros(n)
    oldq=np.zeros((2,n))
    outputs=[]
    for power in item['q']:
        k,m,c,bc,ba=coef[:,:5].T
        current=(1-k)*prior+m*(prior-older)+c*(G@prior-prior)+bc*power[0]+ba*power[1]
        if lag:
            current+=coef[:,5]*oldq[0]+coef[:,6]*oldq[1]
        outputs.append(current)
        older,prior=prior,current
        oldq=power
    return np.asarray(outputs)

results=[]
residuals={}
models={}
for fold in range(len(train)):
    fitting=[v for j,v in enumerate(train) if j!=fold]
    test=train[fold]
    key=f"{test['family']}-{test['origin']}"
    result={'fold':key,'fit_origins':[f"{v['family']}-{v['origin']}" for v in fitting],'metrics':{}}
    for lag,label in [(False,'current'),(True,'lag')]:
        coef,corr=fit_memory(fitting,lag)
        models[f'{key}-{label}']=coef
        pred=recursive(test,coef,lag)
        y=test['y']
        result['metrics'][label]={'train_residual_lag1_quantiles':np.quantile(corr,[0,.5,1]).tolist(),'passive_spectral_radius':radius(coef[:,:5],True),'errors':{}}
        for h in (6,12,len(y)):
            tag='full' if h==len(y) else str(h)
            err=pred[:h]-y[:h]
            yy=y[:h]
            result['metrics'][label]['errors'][tag]=metrics(err,yy)
            residuals[(test['family'],test['origin'],label,tag)]=(err,yy)
    result['first12_gain']=1-result['metrics']['lag']['errors']['12']['rmse_k']/result['metrics']['current']['errors']['12']['rmse_k']
    results.append(result)
pooled={}
for family in ('v45','v35','all'):
    pooled[family]={}
    for h in ('6','12','full'):
        pooled[family][h]={}
        for label in ('current','lag'):
            selected=[(e,y) for (f,o,l,hh),(e,y) in residuals.items() if l==label and hh==h and (family=='all' or f==family)]
            pooled[family][h][label]=metrics(np.concatenate([e for e,y in selected]),np.concatenate([y for e,y in selected]))
        pooled[family][h]['gain']=1-pooled[family][h]['lag']['rmse_k']/pooled[family][h]['current']['rmse_k']
np.savez_compressed(D/'fold-models.npz',**models)
report=dict(scope=read(D/'protocol.json'),protocol_sha256=sha(D/'protocol.json'),script_sha256=sha(Path(__file__)),source_v73_sha256=sha(source/'run.py'),fold_models_sha256=sha(D/'fold-models.npz'),inputs=inputs,per_origin=results,pooled=pooled,no_original_held_labels_loaded=True)
(D/'report.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({'pooled':pooled,'folds':[{k:v for k,v in row.items() if k!='metrics'} for row in results]},indent=2))
