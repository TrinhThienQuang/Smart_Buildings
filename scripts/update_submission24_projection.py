"""Keep measured notebook24 rows distinct from the remaining V78 placeholders."""
import copy
import json
from pathlib import Path
import numpy as np
from study_submission24_economics import ROOT,sha,write

OUT=ROOT/'experiments/evidence/v104-notebook24-panel-fill-20261211'


def main():
    prior=ROOT/'experiments/evidence/final24-local-audit-20261211/prediction.json'
    d=json.loads(prior.read_text());panel=copy.deepcopy(d['proxy_development_panel'])
    measured=[]
    for label in ['fairbanks_8','atlanta_8']:
        p=OUT/f'{label}.json';r=json.loads(p.read_text())
        assert r['steps']==8640 and r['seed']==42 and r['identical_initial_and_exogenous']
        assert sha(p.with_suffix('.npz'))==r['raw_sha256']
        with np.load(p.with_suffix('.npz')) as z:assert float(-z['reward'][:,0].mean())==r['score']
        entry=next(row for row in panel if row['pair']==r['pair'])
        entry.update(score=r['score'],kind='Measured unchanged notebook24 full30days, Python3.12 isolated runtime',receipt=str(p.relative_to(ROOT)))
        measured.append(r)
    mean=float(np.mean([row['score'] for row in panel]))
    anchor=d['anchors'];ratio=mean/anchor['local22_development10']
    direct=anchor['public22']*ratio
    attenuated=anchor['public22']*ratio**anchor['historical_log_elasticity']
    result=dict(anchors=anchor,development_panel=panel,measured_month_rows=4,remaining_v78_proxy_rows=6,
                mixed_panel_mean=mean,direct_projection=direct,historical_adjusted_projection=attenuated,
                informal_midpoint=(direct+attenuated)/2,informal_range_retained=[.0093,.0100],
                required_more_relative_reduction_direct=1-.0095/direct,
                required_more_local_reduction_historical=1-(.0095/attenuated)**(1/anchor['historical_log_elasticity']),
                scope='Updated rough unchanged-notebook24 estimate; six rows are still older V78 proxies. Added two actual monthly rows do not make this a statistical confidence interval or a new optimized controller.',
                previous_projection_sha256=sha(prior),added_actual_measurements=measured,submission_modified=False,actual_kaggle_score_verified=False)
    write(OUT/'updated-projection.json',result)
    print(json.dumps({k:result[k] for k in ['mixed_panel_mean','direct_projection','historical_adjusted_projection','informal_midpoint','measured_month_rows','remaining_v78_proxy_rows']}),flush=True)


if __name__=='__main__':main()
