"""Rebuild V57's train-only predictor and verify its standalone numeric representation."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
import sys
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from assess_predictive_trials import ROOT,read,write,sha
sys.path.insert(0,str(ROOT))
from assess_opening_recovery_risk import collect
from smart_buildings.learning.selective_recovery_policy import recovery_prediction

d=ROOT/'experiments/evidence/v58-selective-recovery-20261211'
parent=ROOT/'experiments/evidence/v57-opening-risk-20261211'
report=read(parent/'report.json')
assert report['passes']
xx,yy,ww=[],[],[]
test=[]
for row in report['sources']:
    folder=ROOT/row['profile']
    ev,actual=collect(folder)
    assert row==actual
    train=int(read(folder/'summary.json')['building'].split('_')[-1]) in (1,2,4,5)
    for _,x,y in ev:
        if train:
            xx.append(x); yy.append(y); ww.extend([1/len(y)]*len(y))
        else:
            test.append(x)
model=GradientBoostingRegressor(n_estimators=80,max_depth=2,learning_rate=.05,min_samples_leaf=20,random_state=42)
model.fit(np.vstack(xx),np.concatenate(yy),sample_weight=ww)
data={'init':float(model.init_.constant_.ravel()[0]),'trees':[]}
for estimate in model.estimators_.ravel():
    tree=estimate.tree_
    data['trees'].append(dict(left=tree.children_left.tolist(),right=tree.children_right.tolist(),feature=tree.feature.tolist(),
                              threshold=tree.threshold.tolist(),value=tree.value.ravel().tolist()))
ready={'init':data['init'],'trees':[{k:np.array(v) for k,v in t.items()} for t in data['trees']]}
X=np.vstack(test)
pred=recovery_prediction(ready,X)
with np.load(parent/'test_predictions.npz') as raw:
    np.testing.assert_array_equal(pred,raw['enhanced'])
write(d/'model.json',data)
write(d/'model_receipt.json',dict(training_events=len(xx),training_rows=len(ww),test_rows_exact=len(pred),model_sha256=sha(d/'model.json')))
print(len(pred),flush=True)
