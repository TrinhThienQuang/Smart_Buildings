"""Run final feedback validation with at most six simultaneous single-thread jobs."""
from pathlib import Path
import sys,subprocess,time
from concurrent.futures import ThreadPoolExecutor
D=Path(__file__).resolve().parent
jobs=[('air/denver_6','fairbanks_8'),('balanced/phoenix_3','atlanta_8'),('balanced/atlanta_1','fairbanks_7'),('balanced/fairbanks_7','atlanta_1'),('balanced/singapore_7','phoenix_4')]
def launch(pair):
    completion,name=pair
    for _ in range(260):
        if (D/(completion+'.json')).exists():break
        time.sleep(5)
    else:raise RuntimeError(completion)
    print('starting',name,flush=True)
    subprocess.run([sys.executable,str(D/'launch.py'),'final','1',name],check=True)
    assert (D/'final'/(name+'.json')).is_file()
with ThreadPoolExecutor(max_workers=5) as pool:list(pool.map(launch,jobs))
