import os
import select
import subprocess
from pathlib import Path
D=Path(__file__).resolve().parent;R=D.parents[2]
found=[]
for path in Path('/proc').iterdir():
    if not path.name.isdigit():continue
    try:args=(path/'cmdline').read_bytes().split(b'\0')
    except (FileNotFoundError,PermissionError,ProcessLookupError):continue
    if len(args)>1 and Path(args[0].decode(errors='ignore')).name.startswith('python') and args[1].endswith(b'v89-startup-heating-guard-20261211/cold_diagnostic.py'):
        found.append(int(path.name))
assert len(found)<=1
for pid in found:
    descriptor=os.pidfd_open(pid)
    print('Waiting for confirmed cold diagnostic worker',pid,flush=True)
    while not select.select([descriptor],[],[],30)[0]:pass
    os.close(descriptor)
subprocess.run([str(R/'.venv/bin/python'),str(D/'audit_cold.py')],cwd=R,check=True)
