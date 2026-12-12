"""Await frozen forecast checks and valid V94 references before V95 feedback."""
import os,select,subprocess,json,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent;R=D.parents[2];V94=R/'experiments/evidence/v94-causal-opening-load-20261211'

def wait_worker(suffix):
 found=[]
 for path in Path('/proc').iterdir():
  if not path.name.isdigit():continue
  try:args=(path/'cmdline').read_bytes().split(b'\0')
  except (FileNotFoundError,PermissionError,ProcessLookupError):continue
  if len(args)>1 and Path(args[0].decode(errors='ignore')).name.startswith('python') and args[1].endswith(suffix.encode()):found.append(int(path.name))
 assert len(found)<=1
 for pid in found:
  handle=os.pidfd_open(pid);print('Waiting confirmed worker',suffix,pid,flush=True)
  while not select.select([handle],[],[],30)[0]:pass
  os.close(handle)
wait_worker('v95-preparation-load-calibration-20261211/check_launcher.py')
check=json.loads((D/'check.json').read_text());assert check['technical_passes']
if not check['forecast_passes']:
 print('Original V95forecast/coverage gate failed; no feedback launch',flush=True)
 raise SystemExit(0)
wait_worker('v94-causal-opening-load-20261211/launch.py')
parent=json.loads((V94/'report.json').read_text());assert parent['integrity_passes']
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
manifest=json.loads((D/'manifest.json').read_text())
for name in ['check.py','check.json','run.py','audit.py','launch.py']:manifest[str(D/name)]=sha(D/name)
manifest[str(V94/'report.json')]=sha(V94/'report.json')
for b,w in json.loads((D/'protocol.json').read_text())['pairs']:
 for suffix in ['.json','.npz']:
  path=V94/f'{w}{suffix}';manifest[str(path)]=sha(path)
(D/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
processes=[]
for index,weather in enumerate(['fairbanks_1','phoenix_5','singapore_1']):
 assert not (D/f'{weather}.json').exists()
 log=(D/f'{weather}.log').open('x');p=subprocess.Popen([str(R/'.venv/bin/python'),str(D/'run.py'),str(index)],cwd=R,stdout=log,stderr=subprocess.STDOUT);log.close();processes.append(p);print('Launched V95monthly',weather,p.pid,flush=True)
assert [p.wait() for p in processes]==[0,0,0]
subprocess.run([str(R/'.venv/bin/python'),str(D/'audit.py')],cwd=R,check=True)
