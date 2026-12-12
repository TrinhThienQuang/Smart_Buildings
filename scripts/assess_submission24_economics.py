"""Summarize completed physical screens without pooling unequal durations."""
import json
from pathlib import Path
import numpy as np
from study_submission24_economics import OUT, ROOT, sha, write


def read_result(path):
    row=json.loads(path.read_text())
    assert sha(path.with_suffix('.npz'))==row['raw_sha256']
    with np.load(path.with_suffix('.npz'),allow_pickle=False) as z:
        assert len(z['reward'])==row['steps']
        assert float(-z['reward'][:,0].mean())==row['score']
    return row


def main():
    comparisons=[]
    for variant in ['half','double']:
        rows=[read_result(OUT/f'{variant}-{i}.json') for i in range(2)]
        assert len({r['steps'] for r in rows})==1
        gain=1-sum(r['score'] for r in rows)/sum(r['baseline24'] for r in rows)
        passed=(gain>=.01 and all(r['gain']>0 for r in rows)
                and all(r['component_deltas'][0]<=.0002 for r in rows))
        comparisons.append(dict(variant=variant,gain=gain,passes=passed,rows=rows))
    result=dict(comparisons=comparisons,scope='Two same-duration training climates, directly measured total physical weighted loss.',
                decision='Promote a passing setting to separate full-duration validation; reject the unchanged setting otherwise.',
                notebook_modified=False,public_target_verified=False)
    write(OUT/'assessment.json',result)
    print(json.dumps([{k:v for k,v in r.items() if k!='rows'} for r in comparisons]),flush=True)
    normal=ROOT/'experiments/evidence/v99-normalized-effort-20261211/scaled-0.json'
    if normal.exists():
        row=read_result(normal)
        passed=row['gain']>=.005 and row['component_deltas'][0]<=.0002
        result=dict(row=row,passes=passed,
              decision='Requires longer separate-layout evaluation' if passed else 'Reject unchanged normalized-price variant; no notebook export.',
              notebook_modified=False,public_target_verified=False)
        correction=normal.parent/'normalization-correction.json'
        if correction.exists():
            result.update(normalization_rationale_corrected=True,
                          correction_receipt=correction.name,
                          decision='Reject naive N/39 candidate. Do not generalize its result to the correct factor4*N/(39*K). No notebook export.')
        write(normal.parent/'assessment.json',result)
        print(json.dumps(dict(normalized_gain=row['gain'],passes=passed)),flush=True)


if __name__=='__main__':
    main()
