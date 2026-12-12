"""Independent numerical replay of the frozen share forecasts and test metrics."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import pickle
import sys
import json
import numpy as np
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import study
study.check()
report=study.read(D/'report.json')
with (D/'models.pkl').open('rb') as stream:models=pickle.load(stream)
assert study.sha(D/'models.pkl')==report['model_sha256']
rows=[]
for row in report['rows']:
    weather=row['weather']
    with np.load(D/f'{weather}-features.npz') as z:x,y,days,steps=z['x'],z['y'],z['day'],z['step']
    mask=days>=21
    with np.load(D/f'{weather}-test.npz') as z:
        np.testing.assert_array_equal(z['truth'],y[mask])
        np.testing.assert_array_equal(z['day'],days[mask]);np.testing.assert_array_equal(z['step'],steps[mask])
        for name,(model,columns) in models.items():
            prediction=study.normalize(model.predict(x[mask][:,columns]),39)
            np.testing.assert_array_equal(prediction,z[name])
            mse=float(np.mean((prediction-y[mask])**2))
            assert mse==row['metrics'][name]['mse']
        assert row['metrics']['uniform']['mse']==float(np.mean((1-y[mask])**2))
        np.testing.assert_allclose(y.reshape(-1,39).mean(1),1.,rtol=1e-12,atol=1e-12)
    rows.append(dict(weather=weather,held_rows=int(mask.sum()),test_prediction_exact=True,test_metrics_exact=True))
for model,columns in models.values():
    assert model.max_iter==100 and model.n_iter_==100 and model.max_leaf_nodes==15 and not model.early_stopping
study.check()
result=dict(integrity_passes=True,rows=rows,qualified=report['qualifies_control_feasibility_study'],
    report_sha256=study.sha(D/'report.json'),verifier_sha256=study.sha(Path(__file__)),
    decision='Bothclimates regressinMSE versusuniform. No expectedweightcontroller or furtherphysicaltrial follows this model. Privilegedcounts remainoffline labels only.')
study.write(D/'verification.json',result);print(result)
