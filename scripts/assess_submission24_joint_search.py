"""Assess complete joint-search cases and avoid futile warm follow-ups."""
import json
import numpy as np
from study_submission24_joint_search import OUT, WRAPPER, runner


def result(label,index):
    path=OUT/f'{label}-{index}.json'
    if not path.exists():
        return None
    row=json.loads(path.read_text())
    assert runner.sha(path.with_suffix('.npz'))==row['raw_sha256']
    with np.load(path.with_suffix('.npz'),allow_pickle=False) as raw:
        assert len(raw['reward'])==row['steps']==(4032 if index==0 else 2016)
        assert float(-raw['reward'][:,0].mean())==row['score']
    assert row['joint_search_wrapper_sha256']==runner.sha(WRAPPER)
    assert row['gain']==1-row['score']/row['baseline24']
    return row


def main():
    plan=json.loads((OUT/'protocol.json').read_text())
    rows=[];needs_hot=[];incomplete=[]
    for label in plan['settings']:
        cold=result(label,0)
        if cold is None:
            incomplete.append(label);continue
        cold_eligible=cold['gain']>=-.01 and cold['component_deltas'][0]<=.0003
        if not cold_eligible:
            rows.append(dict(label=label,passes=False,cold=cold,decision='Cold constraint fails; no warm run can satisfy the frozen two-case rule.'))
            continue
        hot=result(label,1)
        if hot is None:
            needs_hot.append(label);continue
        gain=(cold['gain']+hot['gain'])/2
        passes=gain>=.01 and hot['gain']>=-.01 and hot['component_deltas'][0]<=.0003
        rows.append(dict(label=label,mean_relative_gain=gain,passes=passes,cold=cold,hot=hot,
                         decision='Needs independent full-duration validation' if passes else 'Reject unchanged joint setting.'))
    passing=[r for r in rows if r['passes']]
    selected=max(passing,key=lambda r:r['mean_relative_gain'])['label'] if passing and not(incomplete or needs_hot) else None
    report=dict(rows=rows,incomplete_cold=incomplete,needs_hot=needs_hot,selected_for_validation=selected,
                protocol_sha256=runner.sha(OUT/'protocol.json'),submission_modified=False,public_target_verified=False,
                scope='Exploratory training selection only. Relative gains across different horizons are a search criterion, not a Kaggle projection.')
    runner.write(OUT/'assessment.json',report)
    print(json.dumps(dict(incomplete_cold=incomplete,needs_hot=needs_hot,selected_for_validation=selected,
                         results=[{k:v for k,v in r.items() if k not in ['cold','hot']} for r in rows])),flush=True)


if __name__=='__main__':
    main()
