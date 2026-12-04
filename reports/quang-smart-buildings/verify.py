"""Verify frozen files and recompute reported paired statistics; no simulator needed."""
from pathlib import Path
import csv, hashlib, json, math
P=Path(__file__).resolve().parent

def rows(name):
    with (P/'data'/name).open() as f:
        return list(csv.DictReader(f))

def main():
    manifest=json.loads((P/'provenance.json').read_text())
    for name,key in [('best_config.json','config_sha256'),('adaptive_plant_policy.py','policy_sha256')]:
        assert hashlib.sha256((P/'champion'/name).read_bytes()).hexdigest()==manifest[key], name
    cfg=json.loads((P/'champion/best_config.json').read_text())
    assert len(cfg)==28 and all(math.isfinite(x) for x in cfg.values())
    gen=rows('generalization_paired.csv'); abl=rows('ablation_paired.csv')
    assert len(gen)==12 and len(abl)==10
    for panel in (gen,abl):
        assert len({(r['building'],r['weather']) for r in panel})==len(panel)
    def mean(panel,key): return sum(float(r[key]) for r in panel)/len(panel)
    g=mean(gen,'frozen_optimized'); d=mean(gen,'adaptive_default')
    assert math.isclose(g,.009730924686013482,abs_tol=1e-14)
    assert math.isclose(d,.015497126251126064,abs_tol=1e-14)
    assert all(float(r['frozen_optimized'])<float(r['adaptive_default']) for r in gen)
    print(f'Generalization: frozen={g:.12f}, default={d:.12f}, improvement={(1-g/d)*100:.6f}%, wins=12/12')
    base=mean(abl,'frozen_optimized')
    assert math.isclose(base,.01983718325810784,abs_tol=1e-14)
    components={r['policy']:sum(float(r[k]) for k in ('comfort_loss','energy_loss','carbon_loss')) for r in rows('ablation_components.csv')}
    for key in ('frozen_optimized','no_lookahead','no_damping','coupled_heat_pressure'):
        val=mean(abl,key)
        assert math.isclose(components[key],val,abs_tol=1e-9), (key,components[key],val)
        wins=sum(float(r['frozen_optimized'])<float(r[key]) for r in abl)
        print(f'Ablation {key}: {val:.12f}; delta={(val/base-1)*100:.6f}%; frozen wins={wins}/10')
        if key!='frozen_optimized': assert wins==10
    print('PASS: frozen hashes, paired means, unique pairs, wins and loss components.')
if __name__=='__main__': main()
