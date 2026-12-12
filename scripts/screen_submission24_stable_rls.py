"""Check bounded covariance before spending physical rollouts on faster RLS."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import json
from pathlib import Path
import sys
import types
import numpy as np
from screen_submission24_adaptation import ROOT, SOURCE, CASES, sha

OUT = ROOT/'experiments/evidence/v97-bounded-adaptation-20261211'


def build(coefficient):
    source = SOURCE.read_text()
    assert source.count('.998') == 2
    source = source.replace('.998', repr(coefficient))
    statement = '        self.previous_delta = delta.copy()'
    # Bound uncertainty in directions without input excitation. The published
    # controller otherwise exponentially inflates those directions forever.
    correction = '''        symmetric = (self.covariance + self.covariance.swapaxes(1, 2)) * .5
        eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
        eigenvalues = np.clip(eigenvalues, 1.e-8, 1000.)
        self.covariance = (eigenvectors * eigenvalues[:, None, :]) @ eigenvectors.swapaxes(1, 2)
'''
    assert source.count(statement) == 1
    source = source.replace(statement, correction+statement)
    name = 'bounded_rls_'+str(coefficient).replace('.', '_')
    mod = types.ModuleType(name)
    sys.modules[name] = mod
    exec(compile(source, name, 'exec'), mod.__dict__)
    return mod, source


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT/'forecast-screen.json'
    if target.exists():
        raise FileExistsError(target)
    protocol = dict(
        motivation='Faster unbounded forgetting failed on the cold month. Test bounded, symmetric positive covariance to avoid runaway uncertainty in unexcited directions.',
        variants=[dict(coefficient=c, min_eigenvalue=1.e-8, max_eigenvalue=1000.) for c in [.998, .99]],
        cases=[list(x[:2]) for x in CASES], primary='Active-context RMSE after first day.',
        selection_rule='5% pooled reduction, at least two cases improve, no case worse by over 10%.',
        limitation='Known local training command tapes; forecast scores only. No change to the submission notebook.',
        source_sha256=sha(SOURCE), script_sha256=sha(Path(__file__)))
    (OUT/'protocol.json').write_text(json.dumps(protocol, indent=2)+'\n')
    baseline = json.loads((ROOT/'experiments/evidence/v96-online-adaptation-20261211/forecast-screen.json').read_text())
    rows = []
    for coefficient in [.998, .99]:
        mod, source = build(coefficient)
        (OUT/f'controller-{coefficient}.py').write_text(source)
        for building, weather, profile in CASES:
            base=ROOT/'experiments/evidence'/profile
            receipt=json.loads(base.with_suffix('.json').read_text())
            assert receipt['raw_sha256']==sha(base.with_suffix('.npz'))
            meta=json.loads((ROOT/f'results/vacancy-thermal-20261208/full-{building}-{weather}/metadata.json').read_text())['meta']
            with np.load(base.with_suffix('.npz'),allow_pickle=False) as z:
                obs,actions,discrete=z['observations'],z['actions'],z['discrete']
            policy=mod.ThermalLoadPolicy(meta,None,mod.FROZEN_CONFIG)
            sse=0.; count=0
            for tick in range(len(actions)):
                current=obs[tick].astype(float)
                temperature=current[policy.t_indices]*policy._zone_std+policy._zone_mean
                now,free=policy._update(temperature)
                command=dict(continuous_action=actions[tick],discrete_action=discrete[tick])
                g,supply,coil=policy._physical(command,current,now)
                b=policy.theta[:,1]/1000.
                prediction=(free+b*(coil+g*supply))/(1+b*g)
                if tick>=288 and tick+2<len(obs) and (current[policy.comfort_now_idx]>.5 or current[policy.comfort_soon_idx]>.5):
                    actual=obs[tick+2,policy.t_indices].astype(float)*policy._zone_std+policy._zone_mean
                    error=actual-prediction
                    sse+=float(error@error); count+=len(error)
                policy.history.append((command,current))
            old=next(r for r in baseline['rows'] if r['pair']==[building,weather] and r['coefficient']==.998)['metrics']['active']
            assert old['count']==count
            rmse=float(np.sqrt(sse/count))
            row=dict(pair=[building,weather],coefficient=coefficient,sse=sse,count=count,rmse=rmse,
                     baseline_sse=old['sse'],baseline_rmse=old['rmse'],gain=1-rmse/old['rmse'])
            rows.append(row); print(json.dumps(row),flush=True)
    comparisons=[]
    for coefficient in [.998,.99]:
        selected=[r for r in rows if r['coefficient']==coefficient]
        gain=1-np.sqrt(sum(r['sse'] for r in selected)/sum(r['baseline_sse'] for r in selected))
        comparisons.append(dict(coefficient=coefficient,pooled_rmse_gain=float(gain),
                                passes=bool(gain>=.05 and sum(r['gain']>0 for r in selected)>=2 and min(r['gain'] for r in selected)>=-.1)))
    target.write_text(json.dumps(dict(rows=rows,comparisons=comparisons,protocol_sha256=sha(OUT/'protocol.json')),indent=2)+'\n')
    print(json.dumps(comparisons),flush=True)


if __name__=='__main__':
    main()
