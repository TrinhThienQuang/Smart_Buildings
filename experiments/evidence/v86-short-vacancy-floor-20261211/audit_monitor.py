import os
import select
import subprocess
from pathlib import Path
D=Path(__file__).resolve().parent;R=D.parents[2]
try:
    descriptor=os.pidfd_open(34414)
except ProcessLookupError:
    descriptor=None
if descriptor is not None:
    assert b'v86-short-vacancy-floor' in Path('/proc/34414/cmdline').read_bytes()
    while not select.select([descriptor],[],[],30)[0]:
        pass
    os.close(descriptor)
subprocess.run([str(R/'.venv/bin/python'),str(D/'audit.py')],cwd=R,check=True)
