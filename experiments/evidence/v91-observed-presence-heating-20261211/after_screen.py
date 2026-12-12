import os,select,json,subprocess
from pathlib import Path
D=Path(__file__).resolve().parent;R=D.parents[2]
workers=[]
for path in Path('/proc').iterdir():
 if not path.name.isdigit():continue
 try:args=(path/'cmdline').read_bytes().split(b'\0')
 except (FileNotFoundError,PermissionError,ProcessLookupError):continue
 if len(args)>1 and Path(args[0].decode(errors='ignore')).name.startswith('python') and args[1].endswith(b'v91-observed-presence-heating-20261211/launch.py'):workers.append(int(path.name))
assert len(workers)<=1
for pid in workers:
 handle=os.pidfd_open(pid)
 print('Waiting confirmed V91 screen launcher',pid,flush=True)
 while not select.select([handle],[],[],30)[0]:pass
 os.close(handle)
r=json.loads((D/'report.json').read_text());assert r['integrity_passes']
if r['passes_paired_screen']:subprocess.run([str(R/'.venv/bin/python'),str(D/'qualify_train.py')],cwd=R,check=True)
else:print('V91 paired screen failed; original rule stops promotion',flush=True)
