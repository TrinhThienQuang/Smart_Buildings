"""Recover only the confirmed-stopped, incomplete Singapore trial without policy changes."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
import sys,json,subprocess,datetime
import numpy as np
R=Path('/home/sora/Downloads/Smart_Buildings');A=Path(__file__).resolve().parent;D=A.parent;V78=R/'experiments/evidence/v78-startup-cooling-guard-20261211'
sys.path[:0]=[str(D),str(V78),str(R/'scripts'),str(R)]
import run as trial
from assess_predictive_trials import read,write,sha,assert_reward_reconstruction

def save(**fields):
 state=read(A/'state.json') if (A/'state.json').exists() else {}
 state.update(fields);state['updated_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();write(A/'state.json',state)

trial.check()
assert not (D/'singapore_1.json').exists() and not (D/'singapore_1.npz').exists()
receipts=[]
for b,w in [('building_train_1','fairbanks_1'),('building_train_1','phoenix_5')]:
 row=read(D/f'{w}.json');src=D/f'{w}.npz';assert sha(src)==row['raw_sha256'] and row['exact_replayed_commands']==8640
 meta=read(R/f'results/vacancy-thermal-20261208/full-{b}-{w}/metadata.json')
 with np.load(src) as z:reward=z['reward'];assert len(reward)==8640
 weights=np.array([meta['weights'][k] for k in ('productivity_weight','energy_cost_weight','carbon_emission_weight')]);weights/=weights.sum();assert_reward_reconstruction(reward,weights)
 assert float(-reward[:,0].mean())==row['score'];receipts.append(dict(pair=[b,w],sha256=sha(src),receipt_sha256=sha(D/f'{w}.json')))
save(status='running_singapore',supervisor_pid=os.getpid(),retained_completed_cases=receipts,manifest_sha256=sha(D/'manifest.json'),qualification_manifest_sha256=sha(D/'qualification/manifest.json'))
with (A/'singapore_1.log').open('x') as log:
 process=subprocess.Popen([str(R/'.venv/bin/python'),str(D/'run.py'),'2'],cwd=R,stdout=log,stderr=subprocess.STDOUT)
 save(singapore_pid=process.pid);code=process.wait()
assert code==0,code
trial.check();save(status='auditing')
subprocess.run([str(R/'.venv/bin/python'),str(D/'audit.py')],cwd=R,check=True)
save(status='qualification_driver')
with (A/'qualification-driver.log').open('x') as log:
 process=subprocess.Popen([str(R/'.venv/bin/python'),str(D/'qualification/driver.py')],cwd=R,stdout=log,stderr=subprocess.STDOUT)
 save(qualification_driver_pid=process.pid);code=process.wait()
assert code==0,code
save(status='completed',screen_passes=read(D/'report.json')['passes_screen'],qualification_status=read(D/'qualification/final-assessment.json')['status'])
