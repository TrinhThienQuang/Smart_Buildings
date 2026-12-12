"""Measure the frozen targeting rule's coverage on development and intervention tapes."""
import numpy as np
from assess_predictive_trials import ROOT, read, write, sha, episode
from assess_opening_recovery_risk import features
from smart_buildings.learning.selective_recovery_policy import SelectiveRecoveryPolicy, recovery_prediction

D = ROOT / 'experiments/evidence/v58-selective-recovery-20261211'
V56 = ROOT / 'experiments/evidence/v56-attended-repayment-20261211'
V54 = ROOT / 'experiments/evidence/v54-timed-vacant-floor-20261211'
V57 = ROOT / 'experiments/evidence/v57-opening-risk-20261211'


def select(prediction):
    eligible = prediction >= .5
    quota = len(prediction)//4
    if eligible.sum() <= quota:
        return eligible
    level = np.sort(prediction)[-quota] if quota else np.inf
    return prediction > level if (prediction >= level).sum() > quota else prediction >= level


def metric(target, selected):
    severe = target >= .5
    hits = int(np.count_nonzero(selected & severe))
    return dict(rooms=len(target),severe=int(severe.sum()),selected=int(selected.sum()),hits=hits,
                recall=hits/int(severe.sum()) if severe.any() else None,
                precision=hits/int(selected.sum()) if selected.any() else None,
                deficit_mass_covered=float(target[selected].sum()/target.sum()) if target.sum() else None)


def main():
    predicted = V57/'test_predictions.npz'
    assert sha(predicted) == read(V57/'report.json')['predictions_sha256']
    held = {}
    with np.load(predicted) as z:
        for name in ('baseline','enhanced'):
            values = z[name]
            selected = np.zeros(len(values),bool)
            for idx in np.unique(z['event']):
                mask = z['event']==idx
                selected[mask] = select(values[mask])
            held[name] = {}
            for group in (0,7,8):
                mask = z['building']==group if group else np.ones(len(values),bool)
                held[name][group] = metric(z['target'][mask],selected[mask])
    protocol = read(V56/'protocol.json')
    parent = read(ROOT/read(V54/'protocol.json')['parent'])
    ref = ROOT/'results/v32-joint-without-pressure-20261210'/protocol['profile']
    _,m,_,_ = episode(ref,parent['options'],protocol['known_prefix'])
    p = SelectiveRecoveryPolicy(m['meta'],None,m['config'],recovery_model=read(D/'model.json'),**parent['options'])
    assert sha(V54/'fairbanks_1.npz') == read(V54/'fairbanks_1.json')['sha256']
    assert sha(V56/'timed.npz') == read(V56/'timed.json')['raw_sha256']
    with np.load(V54/'fairbanks_1.npz') as z, np.load(V56/'timed.npz') as suffix:
        obs = np.concatenate((z['observations'],suffix['observations'][1:]))
        aa,dd = z['actions'],z['discrete']
        counts = suffix['occupancy']
    mode = obs[:,p.comfort_now_idx]>.5
    cols = [z['lo_idx'] for z in p.zones]
    edges = np.diff(mode.astype(int))
    rows = []
    for issue,expected,rmax in read(D/'feature_preflight.json')['issues']:
        start = issue+24
        last_close = int(np.flatnonzero(edges[:issue]==-1)[-1])+1
        learned = obs[last_close-1,cols].astype(float)
        x = features(p,obs,aa,dd,issue,learned,issue-last_close)
        pred = recovery_prediction(p.recovery_model,x)
        selected = select(pred)
        assert int(selected.sum())==expected and pred.max()==rmax
        assert mode[start] and not mode[start-1]
        shortfall = np.maximum(0.,obs[start+1:start+7,cols].astype(float)-
                    (obs[start+1:start+7,p.t_indices].astype(float)*p._zone_std+p._zone_mean)).mean(0)
        sort = np.sort(pred)
        level = sort[-(len(pred)//4)]
        rows.append(dict(issue=issue,selected_metrics=metric(shortfall,selected),mean_predicted_k=float(pred.mean()),
                         mean_actual_k=float(shortfall.mean()),above_threshold=int((pred>=.5).sum()),
                         tied_at_quota=int((pred==level).sum()),session_peak_count=float(counts[start:start+144].max())))
    result=dict(held_development=held,matched_v54=rows,
                scope='Fixed threshold, quota and tie handling from V58. Per-room diagnostic on untreated V54 outcomes. The actual official reward remains the intervention test.')
    write(D/'selection_diagnostic.json',result)
    print(held)
    print([(r['issue'],r['selected_metrics']) for r in rows if r['issue'] in (2280,4584)])


if __name__=='__main__':
    main()
