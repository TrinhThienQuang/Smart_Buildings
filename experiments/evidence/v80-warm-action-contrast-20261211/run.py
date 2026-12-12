"""Independent warm, held-geometry action contrasts for the frozen V79 learner."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key] = '1'
import copy
import json
from pathlib import Path
import pickle
import random
import sys
import numpy as np
ROOT = Path('/home/sora/Downloads/Smart_Buildings')
D = Path(__file__).resolve().parent
V79 = Path('/tmp/v79-action-residual')
sys.path[:0] = [str(V79),str(ROOT/'scripts'),str(ROOT)]
from engine import FeatureEngine, BASE_FEATURES, FEATURES
from assess_predictive_trials import read,write,sha,episode
from oracle_branch_runtime import clone_environment,capture_rng,restore_rng
from smart_buildings.evaluate import load_hybrid_environment,validate_action
PAIRS = [('building_train_7','phoenix_3'),('building_train_8','singapore_7')]


def check_sources():
    for file,digest in read(D/'manifest.json').items():
        assert sha(Path(file)) == digest,file


def run(index):
    check_sources()
    assert read(V79/'report.json')['qualifies_new_counterfactual_branch_study']
    assert read(V79/'verification.json')['held_predictions_replayed_exact']
    b,w = PAIRS[index]
    ref = ROOT/'results/vacancy-thermal-20261208'/f'full-{b}-{w}'
    sm,m,observations,reward = episode(ref,read(ref/'summary.json')['options'],8640)
    with np.load(ref/'trajectory.npz') as z:
        actions,discrete = z['actions'],z['discrete']
    with (V79/'models.pkl').open('rb') as stream:
        models = pickle.load(stream)
    engine = FeatureEngine(m['meta'],m['config'])
    p = engine.policy
    mask = (observations[:,p.comfort_now_idx]>.5)&(observations[:,p._name_to_idx['num_occupants']]>0)
    origins = [int(np.flatnonzero(mask & (np.arange(len(mask))>=threshold))[0]) for threshold in (300,900)]
    assert len(set(origins)) == 2
    random.seed(42)
    np.random.seed(42)
    env = load_hybrid_environment(ROOT/'smart_buildings/training_scenarios'/b/w/'config.gin')
    env.metrics_path = None
    current,_ = env.reset(seed=42)
    rows = []
    for t in range(max(origins)+1):
        np.testing.assert_array_equal(current,observations[t])
        command = dict(continuous_action=actions[t].copy(),discrete_action=discrete[t].copy())
        engine.prepare(current)
        if t in origins:
            rng = capture_rng()
            results = {}
            for scale in (.8,1.,1.2):
                candidate = copy.deepcopy(command)
                indices = [zone['damper_idx'] for zone in p.zones]
                opening = (candidate['continuous_action'][indices].astype(float)+1)/2
                candidate['continuous_action'][indices] = 2*np.clip(opening*scale,.1,1)-1
                if scale == 1.:
                    candidate = copy.deepcopy(command)
                x,raw = engine.candidate(candidate)
                predicted = dict(raw=raw)
                for label,width in [('full',len(FEATURES)),('ablation',len(BASE_FEATURES))]:
                    predicted[label] = raw+np.clip(models[label].predict(x[:,:width]),-2,2)
                restore_rng(rng)
                branch = clone_environment(env)
                first,r1,term,trunc,_ = branch.step(validate_action(candidate,branch.action_spec()))
                assert not term and not trunc
                second,r2,term,trunc,_ = branch.step(validate_action(dict(continuous_action=actions[t+1],discrete_action=discrete[t+1]),branch.action_spec()))
                assert not term and not trunc
                if scale == 1.:
                    np.testing.assert_array_equal(first,observations[t+1])
                    np.testing.assert_array_equal(second,observations[t+2])
                    assert r1 == reward[t,0] and r2 == reward[t+1,0]
                truth = second[p.t_indices].astype(float)*p._zone_std+p._zone_mean
                results[str(scale)] = dict(truth=truth,**predicted)
                del branch
            restore_rng(rng)
            for scale in (.8,1.2):
                contrast = results[str(scale)]['truth']-results['1.0']['truth']
                errors = {label:(results[str(scale)][label]-results['1.0'][label])-contrast for label in ('raw','full','ablation')}
                rows.append(dict(origin=t,scale=scale,response_rms=float(np.sqrt(np.mean(contrast**2))),
                                 metrics={label:float(np.sqrt(np.mean(e**2))) for label,e in errors.items()}))
                np.savez_compressed(D/f'{w}-{t}-{scale}.npz',contrast=contrast,**errors)
            print(w,'verified contrast origin',t,flush=True)
        _,raw = engine.candidate(command)
        engine.commit(command,raw)
        current,r,term,trunc,_ = env.step(validate_action(command,env.action_spec()))
        assert not term and not trunc and r == reward[t,0]
        np.testing.assert_array_equal(current,observations[t+1])
        if (t+1)%288 == 0:
            print(w,'root',t+1,flush=True)
    check_sources()
    write(D/f'{w}.json',dict(pair=[b,w],origins=origins,rows=rows,verified_baseline_branches=True,scope='Local paired action contrast, no control or Kaggle score claim'))


if __name__ == '__main__':
    run(int(sys.argv[1]))
