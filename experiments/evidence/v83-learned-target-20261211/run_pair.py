"""Wait for specific live evaluation workers and rebuild fixed screen gates."""
import os
import select
import subprocess
from pathlib import Path
D=Path(__file__).resolve().parent
for pid in (10937,11205):
    try:
        descriptor=os.pidfd_open(pid)
    except ProcessLookupError:
        continue
    command=(Path('/proc')/str(pid)/'cmdline').read_bytes()
    assert b'v83-learned-target' in command
    print('Waiting for evaluation worker',pid,flush=True)
    while not select.select([descriptor],[],[],30)[0]:
        pass
    os.close(descriptor)
subprocess.run([str(D.parents[2]/'.venv/bin/python'),str(D/'assess.py')],cwd=D.parents[2],check=True)
