"""Wait on the confirmed live two-pair trial, then assess and audit it."""
import os
import select
from pathlib import Path
import subprocess
D=Path(__file__).resolve().parent
R=D.parents[2]
for pid in (25903,26189):
    try:
        descriptor=os.pidfd_open(pid)
    except ProcessLookupError:
        continue
    command=(Path('/proc')/str(pid)/'cmdline').read_bytes()
    assert b'v85-transition-target' in command
    print('Waiting on trial process',pid,flush=True)
    while not select.select([descriptor],[],[],30)[0]:
        pass
    os.close(descriptor)
for script in ('assess.py','audit.py'):
    subprocess.run([str(R/'.venv/bin/python'),str(D/script)],cwd=R,check=True)
