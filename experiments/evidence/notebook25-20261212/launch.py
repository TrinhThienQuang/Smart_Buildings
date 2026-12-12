from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess,sys,json,os
D=Path(__file__).resolve().parent
name=sys.argv[1]
work=D/name
pairs={row['pair'][1]:row['pair'][0] for row in json.loads((D.parent/'v114-water-closing-20261212/budget.json').read_text())['rows']}
def run(weather):
    b=pairs[weather]
    target=work/(weather+'.json')
    if target.exists():return
    with (work/(weather+'.log')).open('w') as f:
        result=subprocess.run(['nice','-n','8',sys.executable,'scripts/run_submission24_month.py','--controller',str(work/'controller.py'),'--building',b,'--weather',weather,'--output',str(target)],stdout=f,stderr=subprocess.STDOUT)
    print(weather, result.returncode, flush=True)
    if result.returncode: print((work/(weather+'.log')).read_text()[-1500:],flush=True)
with ThreadPoolExecutor(max_workers=int(sys.argv[2])) as pool:
    list(pool.map(run,sys.argv[3:]))
