"""Follow the actual cold evaluation process through final train adjudication."""
import os
import select
import subprocess
from pathlib import Path
D=Path(__file__).resolve().parent
R=D.parents[2]
try:
    descriptor=os.pidfd_open(34414)
except ProcessLookupError:
    descriptor=None
if descriptor is not None:
    assert b'v86-short-vacancy-floor' in (Path('/proc/34414/cmdline')).read_bytes()
    print('Waiting for confirmed cold worker',34414,flush=True)
    while not select.select([descriptor],[],[],30)[0]:
        pass
    os.close(descriptor)
# Four-case parity may still be running. Recheck its specific handle first.
for path in Path('/proc').iterdir():
    if not path.name.isdigit():
        continue
    try:
        command=(path/'cmdline').read_bytes().split(b'\0')
    except (FileNotFoundError,PermissionError,ProcessLookupError):
        continue
    if len(command)>1 and command[1].endswith(b'v86-short-vacancy-floor-20261211/check_transfer.py'):
        try:
            descriptor=os.pidfd_open(int(path.name))
        except ProcessLookupError:
            continue
        while not select.select([descriptor],[],[],30)[0]:
            pass
        os.close(descriptor)
subprocess.run([str(R/'.venv/bin/python'),str(D/'assess_train.py')],cwd=R,check=True)
