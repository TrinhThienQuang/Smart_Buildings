import os,subprocess,json,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent;R=D.parents[2]
manifest=json.loads((D/'manifest.json').read_text())
for name in ['check.py','check_launcher.py']:manifest[str(D/name)]=hashlib.sha256((D/name).read_bytes()).hexdigest()
(D/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
processes=[]
for index in range(3):
 log=(D/f'check-{index}.log').open('x');p=subprocess.Popen([str(R/'.venv/bin/python'),str(D/'check.py'),str(index)],cwd=R,stdout=log,stderr=subprocess.STDOUT);log.close();processes.append(p);print('Launched V95forecast preflight',index,p.pid,flush=True)
assert [p.wait() for p in processes]==[0,0,0]
subprocess.run([str(R/'.venv/bin/python'),str(D/'check.py'),'combine'],cwd=R,check=True)
