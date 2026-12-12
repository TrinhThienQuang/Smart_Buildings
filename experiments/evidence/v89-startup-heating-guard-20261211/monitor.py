import os
import select
import subprocess
from pathlib import Path
D=Path(__file__).resolve().parent;R=D.parents[2]
for pid in (69023,69349):
    try:
        descriptor=os.pidfd_open(pid)
    except ProcessLookupError:
        continue
    assert b'v89-startup-heating-guard' in (Path('/proc')/str(pid)/'cmdline').read_bytes()
    print('Waiting on confirmed full-month worker',pid,flush=True)
    while not select.select([descriptor],[],[],30)[0]:
        pass
    os.close(descriptor)
for script in ('assess.py','audit.py'):
    subprocess.run([str(R/'.venv/bin/python'),str(D/script)],cwd=R,check=True)
