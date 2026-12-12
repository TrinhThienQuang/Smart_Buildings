"""Await the V95 screen, then execute frozen qualification gates in order."""
import os,select,json,subprocess,concurrent.futures,hashlib
from pathlib import Path
Q=Path(__file__).resolve().parent;D=Q.parent;R=D.parents[2]
workers=[]
for path in Path('/proc').iterdir():
 if not path.name.isdigit():continue
 try:args=(path/'cmdline').read_bytes().split(b'\0')
 except (FileNotFoundError,PermissionError,ProcessLookupError):continue
 if len(args)>1 and Path(args[0].decode(errors='ignore')).name.startswith('python') and args[1].endswith(b'v95-preparation-load-calibration-20261211/launch.py'):workers.append(int(path.name))
assert len(workers)<=1
for pid in workers:
 descriptor=os.pidfd_open(pid);print('Waiting for confirmed V95 monthly screen launcher',pid,flush=True)
 while not select.select([descriptor],[],[],30)[0]:pass
 os.close(descriptor)
report=json.loads((D/'report.json').read_text());assert report['integrity_passes']
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
status=dict(screen_passes=report['passes_screen'],notebook_created=False,kaggle_action=False,stages=[],scope='Strict original local qualification; no hidden score inference.')
if not report['passes_screen']:
 status['status']='Rejected unchanged V95 at original three-case feedback screen'
else:
 assert json.loads((D/'forecast-verification.json').read_text())['passes']
 for row in report['rows']:assert sha(Path(row['raw']))==row['raw_sha256']
 def run_case(stage,index):
  path=Q/f'{stage}-{index}.log'
  with path.open('x') as log:
   subprocess.run([str(R/'.venv/bin/python'),str(Q/'worker.py'),'run',stage,str(index)],cwd=R,stdout=log,stderr=subprocess.STDOUT,check=True)
  print('Completed',stage,index,flush=True)
 for stage,size in [('train',5),('stress',8),('dev',10)]:
  with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(lambda index:run_case(stage,index),range(size)))
  subprocess.run([str(R/'.venv/bin/python'),str(Q/'worker.py'),'collect',stage],cwd=R,check=True)
  panel=json.loads((Q/f'{stage}-panel.json').read_text());status['stages'].append(dict(stage=stage,gain=panel['gain'],passes=panel['passes'],panel_sha256=sha(Q/f'{stage}-panel.json')))
  if not panel['passes']:
   status['status']='Rejected unchanged V95 at original '+stage+' gate';break
 else:status['status']='Original local qualification gates passed; separate candidate runtime and notebook verification required';status['notebook_preparation_ready']=True
(Q/'final-assessment.json').write_text(json.dumps(status,indent=2)+'\n');print(status,flush=True)
