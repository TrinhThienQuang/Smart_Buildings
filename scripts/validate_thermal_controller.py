#!/usr/bin/env python3
"""Finish train5, freeze selection, then run paired development10 locally.

Attaches only to explicitly listed profile jobs. Archived Kaggle scores are
not mixed with local runs: their Python/NumPy/Numba versions differ.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key] = '1'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    import numpy as np
    from smart_buildings.learning.thermal_load_policy import ThermalLoadPolicy
    from smart_buildings.learning.efficiency_experiment import TRAIN_PANEL, summarize
    from smart_buildings.learning.mlp_ablation import HOLDOUT_PAIRS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--prefetch-baselines', action='store_true',
                        help='Use spare train-stage slots for champion-only development episodes; do not read their scores before selection')
    parser.add_argument('--attach', action='append', default=[], help='relative profile folder:PID')
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    source_paths = [ROOT/p for p in ('scripts/profile_controller.py',
                    'smart_buildings/learning/thermal_load_policy.py',
                    'smart_buildings/learning/adaptive_plant_policy.py',
                    'configs/frozen_adaptive_champion.json')]
    frozen = {str(p.relative_to(ROOT)): digest(p) for p in source_paths}
    manifest = args.output/'manifest.json'
    identity = {'schema':'thermal-paired-v1','candidate':'load_v2','seed':42,'steps':8640,
                'sources':frozen,'train':TRAIN_PANEL,'development':HOLDOUT_PAIRS,
                'development_is_previously_seen':True}
    encoded = json.dumps(identity, sort_keys=True, indent=2)
    if manifest.exists() and manifest.read_text() != encoded:
        raise ValueError('Source or protocol changed; use a new output folder')
    manifest.write_text(encoded)
    cfg = json.loads((ROOT/'configs/frozen_adaptive_champion.json').read_text())
    attached, running, receipts = {}, {}, {}
    for value in args.attach:
        name, pid = value.rsplit(':',1)
        attached[ROOT/name] = int(pid)
    prefetch_jobs=[(b,w,'champion',args.output/'episodes'/f'{b}__{w}__champion') for b,w in HOLDOUT_PAIRS]
    prefetch_paths={job[-1] for job in prefetch_jobs}
    if args.prefetch_baselines:
        (args.output/'prefetch_protocol.json').write_text(json.dumps({
            'scope':'Champion-only baseline computation may fill spare train-stage slots. No development result is read until the candidate is fixed by train gate.',
            'candidate_source_unchanged':True,'workers_total':args.workers,
            'orchestrator_sha256':digest(__file__)},indent=2))

    def read_profile(folder, b, w, policy, *, legacy=False):
        if folder in receipts: return receipts[folder]
        if not (folder/'trajectory.npz').exists(): return None
        if not legacy and not (folder/'summary.json').exists(): return None
        meta = json.loads((folder/'metadata.json').read_text())
        with np.load(folder/'trajectory.npz', allow_pickle=False) as arrays:
            if len(arrays['actions']) != 8640: return None
            reward = arrays['reward']
            if (reward.shape != (8640,4) or not np.isfinite(reward).all()
                or (meta['building'],meta['weather'],meta['policy'],meta['seed']) != (b,w,policy,42)):
                raise ValueError('Bad episode identity or reward array')
            weights = meta['weights']
            terms = reward[:,1:].mean(0)*[weights['productivity_weight'],weights['energy_cost_weight'],weights['carbon_emission_weight']]/sum(weights.values())
            score = abs(reward[:,0].mean())
            if not np.isclose(terms.sum(),score,rtol=1e-6,atol=1e-9):
                raise ValueError('Reward breakdown mismatch')
            replay = None
            old_sha = meta['source_sha256']['smart_buildings/learning/thermal_load_policy.py'] if policy=='load_v2' else None
            current_sha = frozen['smart_buildings/learning/thermal_load_policy.py']
            if policy=='load_v2' and old_sha != current_sha:
                # Earlier profiles have the same active v2 branch plus a
                # default-argument change or an inactive v3 prototype. Verify
                # EVERY action against the final frozen source before reuse.
                saved_path=args.output/(folder.name+'.receipt.json')
                saved=json.loads(saved_path.read_text()) if saved_path.exists() else {}
                proof=saved.get('frozen_source_replay')
                expected_proof={'steps':8640,'all_actions_exact':True,'final_source_sha256':current_sha}
                if (proof==expected_proof and saved.get('trajectory_sha256')==digest(folder/'trajectory.npz')
                    and saved.get('metadata_sha256')==digest(folder/'metadata.json')):
                    replay=proof
                else:
                    controller = ThermalLoadPolicy(meta,None,cfg,variant='load_v2')
                    for i,obs in enumerate(arrays['observations'][:-1]):
                        actual = controller.get_action(obs)
                        if (not np.array_equal(actual['continuous_action'],arrays['actions'][i])
                            or not np.array_equal(actual['discrete_action'],arrays['discrete'][i])):
                            raise ValueError(f'Frozen-source replay differs at step {i}: {folder}')
                    replay = expected_proof
        row = {'building':b,'weather':w,'policy':policy,'seed':42,'steps':8640,
               'score':float(score),'comfort_loss':float(terms[0]),
               'energy_loss':float(terms[1]),'carbon_loss':float(terms[2])}
        receipt = {'result':row,'trajectory_sha256':digest(folder/'trajectory.npz'),
                   'metadata_sha256':digest(folder/'metadata.json'),
                   'legacy_profile_without_final_summary':legacy,'frozen_source_replay':replay,
                   'origin':str(folder.relative_to(ROOT))}
        (args.output/(folder.name+'.receipt.json')).write_text(json.dumps(receipt,indent=2))
        receipts[folder]=row
        return row

    def start_profile(b,w,policy,folder,stage_name):
        if folder.exists() and any(folder.iterdir()):
            raise ValueError(f'Incomplete profile not explicitly attached: {folder}')
        folder.mkdir(parents=True,exist_ok=True)
        log=open(folder/'run.log','w')
        process=subprocess.Popen([sys.executable,str(ROOT/'scripts/profile_controller.py'),
               '--building',b,'--weather',w,'--policy',policy,'--output',str(folder)],
               cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        running[folder]=(process,log)
        print(json.dumps({'started':stage_name,'building':b,'weather':w,'policy':policy,'pid':process.pid}),flush=True)

    def stage(panel, stage_name):
        jobs=[]
        for b,w in panel:
            for policy in ('champion','load_v2'):
                folder=args.output/'episodes'/f'{b}__{w}__{policy}'
                legacy=False
                if stage_name=='train':
                    tag={'fairbanks_1':'fairbanks1','phoenix_5':'phoenix5','singapore_1':'singapore1','denver_2':'denver2','atlanta_6':'atlanta6'}[w]
                    if policy=='load_v2':folder=ROOT/'artifacts/thermal-profile'/('load-v2-full-'+tag)
                    elif w in ('fairbanks_1','phoenix_5'):
                        folder=ROOT/'artifacts/thermal-profile'/('champion-'+tag)
                        legacy=True
                jobs.append((b,w,policy,folder,legacy))
        rows={}
        while len(rows)<len(jobs):
            if frozen != {str(p.relative_to(ROOT)):digest(p) for p in source_paths}:
                raise ValueError('Frozen policy/runner/config was edited during validation')
            # Reap prefetched jobs without opening their metadata or scores.
            # Candidate selection remains entirely a function of train rows.
            if stage_name=='train' and args.prefetch_baselines:
                for folder in list(running):
                    if folder not in prefetch_paths:continue
                    process,log=running[folder]
                    if process.poll() is None:continue
                    if process.returncode or not (folder/'summary.json').exists():
                        raise RuntimeError(f'Prefetched baseline failed: {folder}')
                    log.close();running.pop(folder)
                    print(json.dumps({'baseline_prefetch_finished':folder.name,'score_not_read':True}),flush=True)
            for b,w,policy,folder,legacy in jobs:
                key=(b,w,policy)
                if key in rows:continue
                row=read_profile(folder,b,w,policy,legacy=legacy)
                if row is not None:
                    rows[key]=row
                    if folder in running:
                        process,log=running.pop(folder)
                        process.wait();log.close()
                    attached.pop(folder,None)
                    print(json.dumps({'completed':stage_name,**row}),flush=True)
                    continue
                if folder in running:
                    process,log=running[folder]
                    if process.poll() is not None:
                        raise RuntimeError(f'Profile failed: {folder}; inspect its log')
                    continue
                if folder in attached:
                    try:os.kill(attached[folder],0)
                    except ProcessLookupError:raise RuntimeError(f'Attached profile ended without summary: {folder}')
                    continue
                if len(running)+len(attached)>=args.workers:continue
                start_profile(b,w,policy,folder,stage_name)
            if stage_name=='train' and args.prefetch_baselines:
                for b,w,policy,folder in prefetch_jobs:
                    if len(running)+len(attached)>=args.workers:break
                    if folder in running or folder in attached or (folder/'summary.json').exists():continue
                    start_profile(b,w,policy,folder,'baseline_prefetch_no_selection')
            if len(rows)<len(jobs):time.sleep(5)
        values=list(rows.values())
        report=summarize(values,panel,('champion','load_v2'),8640)
        report['rows']=values
        (args.output/(stage_name+'_report.json')).write_text(json.dumps(report,indent=2))
        return report

    train=stage(TRAIN_PANEL,'train')
    if not train['comparisons']['load_v2']['passes_gate']:
        print('TRAIN_GATE_FAILED; no development or submission',flush=True)
        return
    (args.output/'selected.json').write_text(json.dumps({'candidate':'load_v2','sources':frozen,
                    'selected_only_on_train':True,'train_report_sha256':digest(args.output/'train_report.json')},indent=2))
    development=stage(HOLDOUT_PAIRS,'development')
    print(json.dumps({'development':development['comparisons']}),flush=True)


if __name__=='__main__':main()
