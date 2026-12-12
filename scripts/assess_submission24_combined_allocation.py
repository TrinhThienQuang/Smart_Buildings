"""Compare each completed combined run with its real same-horizon notebook24."""
import copy
import json
from pathlib import Path
import numpy as np
from study_submission24_economics import ROOT,sha,write
from study_submission24_combined_allocation import OUT,CASES

REFERENCES=[
    ROOT/'experiments/evidence/submission28-adaptive-opening-20261211/screen-adaptive-building_train_1-fairbanks_1',
    ROOT/'experiments/evidence/v104-notebook24-panel-fill-20261211/fairbanks_8',
    ROOT/'experiments/evidence/v104-notebook24-panel-fill-20261211/atlanta_8',
    ROOT/'experiments/evidence/submission27-opening-reserve-20261211/screen-reserve-building_train_2-singapore_1',
]


def main():
    plan=json.loads((OUT/'protocol.json').read_text())
    rows=[];pending=[]
    for index,(building,weather,steps) in enumerate(CASES):
        path=OUT/f'combined-{index}.json'
        if not path.exists():pending.append(index);continue
        row=json.loads(path.read_text());ref=REFERENCES[index]
        old=json.loads(ref.with_suffix('.json').read_text())
        assert row['steps']==steps and row['controller_sha256']==plan['controller_sha256']
        assert sha(path.with_suffix('.npz'))==row['raw_sha256']
        assert sha(ref.with_suffix('.npz'))==old['raw_sha256']
        with np.load(path.with_suffix('.npz')) as z:new_rewards=z['reward']
        with np.load(ref.with_suffix('.npz')) as z:old_rewards=z['reward'][:steps]
        assert len(new_rewards)==len(old_rewards)==steps
        assert float(-new_rewards[:,0].mean())==row['score']
        metadata=json.loads((ROOT/f'results/vacancy-thermal-20261208/full-{building}-{weather}/metadata.json').read_text())
        weights=np.array([metadata['weights'][k] for k in ['productivity_weight','energy_cost_weight','carbon_emission_weight']]);weights/=weights.sum()
        baseline=float(-old_rewards[:,0].mean())
        row.update(baseline24=baseline,gain_vs24=1-row['score']/baseline,
                   component_deltas_vs24=((new_rewards[:,1:].mean(0)-old_rewards[:,1:].mean(0))*weights).tolist(),
                   baseline24_raw_sha256=old['raw_sha256'])
        rows.append(row)
    monthly=[r for r in rows if r['steps']==8640]
    gain=1-sum(r['score'] for r in monthly)/sum(r['baseline24'] for r in monthly) if monthly else None
    hot=json.loads((OUT/'hot-replay.json').read_text()) if (OUT/'hot-replay.json').exists() else None
    report=dict(rows=rows,pending_cases=pending,measured_months=len(monthly),measured_month_gain_vs24=gain,
                hot_component_replay=hot,protocol_sha256=sha(OUT/'protocol.json'),
                scope='Monthly cases pooled only with other monthly cases. Tropical/hot weekly cases are separate. This is direct local reward evidence, not a Kaggle score.',
                target_evidence_complete=False,notebook_exported=False)
    if not pending:
        report['useful_for_more_validation']=bool(gain is not None and gain>=.005 and all(r['gain_vs24']>=-.005 and r['component_deltas_vs24'][0]<=.0003 for r in rows))
    write(OUT/'assessment.json',report)
    # An explicitly partial sensitivity calculation: never label borrowed rows
    # as measurements of the combined controller.
    previous=json.loads((ROOT/'experiments/evidence/v104-notebook24-panel-fill-20261211/updated-projection.json').read_text())
    panel=copy.deepcopy(previous['development_panel'])
    for entry in panel:
        entry['kind']='Borrowed placeholder for this candidate: '+entry['kind']
        match=next((r for r in monthly if r['pair']==entry['pair']),None)
        if match:
            entry.update(score=match['score'],kind='Actually measured combined controller full30days',receipt=str((OUT/f'combined-{next(i for i,c in enumerate(CASES) if list(c[:2])==match["pair"])}.json').relative_to(ROOT)))
    mean=float(np.mean([r['score'] for r in panel]));anchor=previous['anchors'];ratio=mean/anchor['local22_development10']
    projection=dict(panel=panel,actually_measured_candidate_rows=sum(r['kind'].startswith('Actually') for r in panel),
                    direct_projection=anchor['public22']*ratio,
                    historical_adjusted_projection=anchor['public22']*ratio**anchor['historical_log_elasticity'],
                    scope='Partial sensitivity only. Unmeasured candidate rows retain explicitly labeled baseline24/V78 placeholders; not evidence for a high-probability handoff.',
                    actual_kaggle_score_verified=False)
    write(OUT/'partial-projection.json',projection)
    print(json.dumps(dict(pending_cases=pending,measured_month_gain_vs24=gain,
                         comparisons=[dict(pair=r['pair'],steps=r['steps'],gain_vs24=r['gain_vs24']) for r in rows],
                         partial_direct_projection=projection['direct_projection'],
                         partial_historical_projection=projection['historical_adjusted_projection'])),flush=True)


if __name__=='__main__':main()
