"""Finish technical preflight before freezing and launching three monthly trials."""
import os,select,json,hashlib,subprocess
from pathlib import Path
D=Path(__file__).resolve().parent;R=D.parents[2]
workers=[]
for path in Path('/proc').iterdir():
    if not path.name.isdigit():continue
    try:args=(path/'cmdline').read_bytes().split(b'\0')
    except (FileNotFoundError,PermissionError,ProcessLookupError):continue
    if len(args)>1 and Path(args[0].decode(errors='ignore')).name.startswith('python') and args[1].endswith(b'v94-causal-opening-load-20261211/check.py'):workers.append(int(path.name))
assert len(workers)<=1
for pid in workers:
    handle=os.pidfd_open(pid)
    print('Waiting confirmed preflight',pid,flush=True)
    while not select.select([handle],[],[],30)[0]:pass
    os.close(handle)
check=json.loads((D/'check.json').read_text())
assert check['technical_passes']
if not check['forecast_passes']:
    print('Original chronological forecast gate failed; no feedback launched',flush=True)
    raise SystemExit(0)
assert check['passes']
assert check['policy_sha256']==hashlib.sha256((D/'policy.py').read_bytes()).hexdigest()
m=json.loads((D/'manifest.json').read_text())
for name in ('check.py','check.json','audit.py','launch.py'):m[str(D/name)]=hashlib.sha256((D/name).read_bytes()).hexdigest()
(D/'manifest.json').write_text(json.dumps(m,indent=2)+'\n')
processes=[]
for index,weather in enumerate(['fairbanks_1','phoenix_5','singapore_1']):
    assert not (D/f'{weather}.json').exists() and not (D/f'{weather}.log').exists()
    log=(D/f'{weather}.log').open('x');p=subprocess.Popen([str(R/'.venv/bin/python'),str(D/'run.py'),str(index)],cwd=R,stdout=log,stderr=subprocess.STDOUT);log.close();processes.append(p)
    print('Launched monthly worker',weather,p.pid,flush=True)
codes=[p.wait() for p in processes]
assert codes==[0,0,0],codes
subprocess.run([str(R/'.venv/bin/python'),str(D/'audit.py')],cwd=R,check=True)
