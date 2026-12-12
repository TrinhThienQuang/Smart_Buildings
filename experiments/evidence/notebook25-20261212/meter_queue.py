from pathlib import Path
import sys,subprocess,time
D=Path(__file__).resolve().parent
for variant,weather in [('air','denver_6'),('balanced','phoenix_3'),('balanced','singapore_7'),('balanced','singapore_6')]:
    for _ in range(230):
        if (D/variant/(weather+'.json')).exists():break
        time.sleep(5)
    else:raise RuntimeError(weather)
    r=subprocess.run(['nice','-n','18',sys.executable,str(D/'reprice.py'),weather])
    if r.returncode:print('rerun needed',weather,flush=True)
