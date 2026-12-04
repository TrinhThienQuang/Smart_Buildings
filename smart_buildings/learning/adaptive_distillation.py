"""Frozen adaptive teacher -> causal zone-only MLP; no tuning or submission.

Collection, temporal imitation and closed-loop evaluation are distinct stages.
Only buildings 1/2/4/5 enter fitting. The former audit12 panel becomes training
once these rollouts are used; it must not be reused as independent confirmation.
"""
from __future__ import annotations
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random

import numpy as np

from smart_buildings.learning import adaptive_audit as audit
from smart_buildings.learning.mlp_ablation import HOLDOUT_PAIRS, sha256_file, write_json
from smart_buildings.learning.rollout_dataset import _load_validated_episode, temporal_indices
from smart_buildings.learning.zone_mlp import MLPNumpyModel, ZoneMLPFeatureEncoder, train_mlp_torch

CONFIG_SHA = 'a4b5ef33f5b47b46d17a6f600cb80337f65184960e97aeab285d361957607038'
POLICY_SHA = '1b243673f716b37349b70fc7e34cb866c4e21f31284236d689ef7eca28644cb7'
TEACHER = 'adaptive_teacher'
SCHEMA = 'adaptive-zone-distillation-v1'


def check_teacher(artifact):
    if (artifact['config_sha256'] != CONFIG_SHA or artifact['source_sha256'] != POLICY_SHA
        or hashlib.sha256(artifact['config_bytes']).hexdigest() != CONFIG_SHA
        or hashlib.sha256(artifact['source'].encode()).hexdigest() != POLICY_SHA):
        raise ValueError('Wrong frozen champion; use original notebook11 run376954461')


def save_teacher(output, artifact):
    check_teacher(artifact)
    folder = Path(output) / 'teacher'
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'best_config.json').write_bytes(artifact['config_bytes'])
    (folder / 'adaptive_plant_policy.py').write_text(artifact['source'])


def load_teacher(root):
    root = Path(root)
    raw = (root / 'teacher/best_config.json').read_bytes()
    source = (root / 'teacher/adaptive_plant_policy.py').read_text()
    artifact = {'config_bytes': raw, 'source': source, 'config_sha256': hashlib.sha256(raw).hexdigest(),
                'source_sha256': hashlib.sha256(source.encode()).hexdigest()}
    check_teacher(artifact)
    module = audit.load_module(source, 'distillation_teacher_' + POLICY_SHA[:12])
    artifact.update(module=module, config=module.AdaptivePlantConfig(**json.loads(raw)))
    return artifact


def find_root(input_root, marker, explicit=None):
    roots = [Path(explicit)] if explicit is not None else sorted(p.parent for p in Path(input_root).rglob(marker))
    if len(roots) != 1 or not (roots[0] / marker).is_file():
        raise ValueError(f'Attach exactly one {marker} output or set explicit path; found {len(roots)}')
    return roots[0]


def environment_identity(comp_dir, pairs):
    comp_dir = Path(comp_dir)
    files = set((comp_dir / 'smart_buildings').rglob('*.py'))
    files.update((comp_dir / 'smart_buildings/weather').rglob('*.csv'))
    for b, w in pairs:
        folder = comp_dir / 'smart_buildings/training_scenarios' / b / w
        if not (folder / 'config.gin').is_file(): raise FileNotFoundError(folder)
        files.update(p for p in folder.iterdir() if p.is_file())
    return {'python': platform.python_version(),
            'packages': {p: importlib.metadata.version(p) for p in ('numpy','numba','pandas','scipy','gin-config','gymnasium')},
            'files': {str(p.relative_to(comp_dir)): sha256_file(p) for p in sorted(files)}}


def prepare_output(output, identity):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    path = output / 'manifest.json'
    if path.exists():
        if json.loads(path.read_text()) != identity: raise ValueError('Manifest changed; choose a new output directory')
    elif any(output.iterdir()): raise ValueError('Nonempty output without manifest')
    else: write_json(path, identity)
    return sha256_file(path)


def file_hashes(folder):
    return {name: sha256_file(Path(folder)/name) for name in ('rollout.npz','rollout_metadata.json','summary.json','timeseries.csv')}


def collect(comp_dir, artifact, output, *, mode='smoke', evaluator=None):
    check_teacher(artifact)
    if mode not in ('smoke','full'): raise ValueError('Use smoke or full')
    pairs = audit.TRAIN_PAIRS if mode == 'full' else (audit.TRAIN_PAIRS[0], audit.TRAIN_PAIRS[2])
    steps = 8640 if mode == 'full' else 288
    comp_dir, output = Path(comp_dir).resolve(), Path(output).resolve()
    if evaluator is None:
        from smart_buildings.evaluate import evaluate_policy_for_config
        evaluator = evaluate_policy_for_config
    identity = {'schema': SCHEMA, 'stage':'collection','mode':mode,'steps':steps,'seed':42,
                'pairs':list(map(list,pairs)), 'teacher_config_sha256':CONFIG_SHA,'teacher_source_sha256':POLICY_SHA,
                'runner_sha256':sha256_file(__file__), 'evaluator_sha256':sha256_file(__import__('inspect').getfile(evaluator)),
                'environment':environment_identity(comp_dir,pairs)}
    manifest_sha = prepare_output(output, identity)
    save_teacher(output, artifact)
    cls = audit.build_policies(artifact, ('frozen_optimized',))['frozen_optimized']
    cls.name = TEACHER
    entries=[]; cwd=Path.cwd()
    try:
        os.chdir(comp_dir)
        for b,w in pairs:
            result=output/b/w; folder=result/TEACHER; receipt=folder/'collection_receipt.json'
            if receipt.exists():
                cached=json.loads(receipt.read_text())
                if cached['manifest_sha256']!=manifest_sha or cached['files']!=file_hashes(folder):
                    raise ValueError('Corrupt/mixed rollout receipt')
            else:
                random.seed(42);np.random.seed(42)
                summary=evaluator(result,comp_dir/'smart_buildings/training_scenarios'/b/w,TEACHER,cls,steps,save_rollouts=True)
                if summary['total_steps']!=steps or cls.last_instance.action_calls!=steps:
                    raise ValueError('Incomplete teacher episode')
            entry={'building':b,'weather':w,'steps':steps,'relative_directory':f'{b}/{w}/{TEACHER}'}
            episode=_load_validated_episode(folder,b,w,steps,entry,expected_policy=TEACHER)
            hashes=file_hashes(folder)
            write_json(receipt,{'manifest_sha256':manifest_sha,'files':hashes})
            entries.append({**entry,'files':hashes})
            write_json(output/'collection_progress.json',entries)
            del episode
            print('COLLECTED',b,w,len(entries),'/',len(pairs),flush=True)
    finally: os.chdir(cwd)
    report={'schema':SCHEMA,'status':'complete_train_20' if mode=='full' else 'smoke_only',
            'manifest_sha256':manifest_sha,'steps':steps,'teacher_config_sha256':CONFIG_SHA,
            'teacher_source_sha256':POLICY_SHA,'episodes':entries}
    write_json(output/'distillation_collection.json',report)
    return report


def iter_episodes(root, *, smoke=False):
    root=Path(root); report=json.loads((root/'distillation_collection.json').read_text())
    steps=288 if smoke else 8640
    expected_pairs=(audit.TRAIN_PAIRS[0],audit.TRAIN_PAIRS[2]) if smoke else audit.TRAIN_PAIRS
    expected_status='smoke_only' if smoke else 'complete_train_20'
    load_teacher(root)
    if (report.get('schema')!=SCHEMA or report.get('status')!=expected_status or report.get('steps')!=steps
        or report.get('teacher_config_sha256')!=CONFIG_SHA or report.get('teacher_source_sha256')!=POLICY_SHA
        or report.get('manifest_sha256')!=sha256_file(root/'manifest.json')):
        raise ValueError('Training requires complete frozen adaptive20 collection; smoke/PID not accepted')
    entries=report['episodes']
    if len(entries)!=len(expected_pairs) or {(r['building'],r['weather']) for r in entries}!=set(expected_pairs):
        raise ValueError('Exactly 20 train pairs required; no holdout or duplicate pairs')
    for r in entries:
        relative=f"{r['building']}/{r['weather']}/{TEACHER}"
        if r['relative_directory']!=relative or r['steps']!=steps: raise ValueError('Invalid episode path/horizon')
        folder=root/relative
        if file_hashes(folder)!=r['files']: raise ValueError('Rollout content changed')
        ep=_load_validated_episode(folder,r['building'],r['weather'],steps,r,expected_policy=TEACHER)
        yield ep


def sample_episode(ep, *, seed=42, purge=288):
    encoder=ZoneMLPFeatureEncoder(ep['metadata']['building_metadata'],'zone-v2')
    x=encoder.transform(ep['observations']).astype(np.float32)
    y=ep['continuous_actions'][:,encoder.action_indices].astype(np.float32)
    fit,valid=temporal_indices(len(x),.8,purge,2)
    rng=np.random.default_rng(seed); count=min(16,x.shape[1])
    def take(indices):
        zones=np.stack([rng.choice(x.shape[1],count,replace=False) for _ in indices])
        return x[indices[:,None],zones].reshape(-1,26),y[indices[:,None],zones].reshape(-1,2)
    return take(fit),take(valid)


def train(root, output, *, epochs=12, seed=42, device=None, mode="full"):
    root, output=Path(root),Path(output)
    if mode not in ('smoke','full'):raise ValueError('Use smoke or full')
    if output.exists() and any(output.iterdir()): raise ValueError('Use a fresh training output')
    artifact=load_teacher(root); fit=[]; valid=[]; evidence=[]
    # Load one episode at a time: never keep all building observations in RAM.
    for i,ep in enumerate(iter_episodes(root,smoke=mode=="smoke")):
        a,b=sample_episode(ep,seed=seed+i,purge=24 if mode=="smoke" else 288); fit.append(a); valid.append(b)
        evidence.append({'entry':ep['entry'],'fit_rows':len(a[0]),'valid_rows':len(b[0])})
        del ep
    x,y=(np.concatenate([p[i] for p in fit]) for i in range(2))
    xv,yv=(np.concatenate([p[i] for p in valid]) for i in range(2))
    del fit,valid
    model,info=train_mlp_torch(x,y,xv,yv,hidden_dim=96,num_blocks=2,epochs=epochs,batch_size=4096,
                             lr=.001,weight_decay=.001,seed=seed,device=device,min_feature_scale=.1)
    output.mkdir(parents=True,exist_ok=True); save_teacher(output,artifact)
    model.save(output/'zone_mlp.npz')
    loaded=MLPNumpyModel.load(output/'zone_mlp.npz')
    np.testing.assert_array_equal(model.predict(xv[:512]),loaded.predict(xv[:512]))
    report={'schema':SCHEMA,'status':'smoke_training_only' if mode=='smoke' else 'trained_not_closed_loop_validated','epochs':epochs,'seed':seed,
            'teacher_config_sha256':CONFIG_SHA,'teacher_source_sha256':POLICY_SHA,
            'model_sha256':sha256_file(output/'zone_mlp.npz'),'collection_report_sha256':sha256_file(root/'distillation_collection.json'),
            'runner_sha256':sha256_file(__file__),'feature_source_sha256':sha256_file(__import__('inspect').getfile(ZoneMLPFeatureEncoder)),
            'train_rows':len(x),'valid_rows':len(xv),'split':{'train_fraction':.8,'purge':24 if mode=='smoke' else 288,'stride':2,'zones_per_step':16},
            'episodes':evidence,'training':info,'warning':'Temporal imitation MAE is not reward. Former12 audit pairs now enter training. No new Public score.'}
    write_json(output/'distillation_training.json',report)
    return report


def policy_classes(artifact, model):
    check_teacher(artifact)
    base=artifact['module'].AdaptivePlantPolicy
    def make(student):
        class Hybrid(base):
            name='mlp_zone' if student else TEACHER
            last_instance=None
            def __init__(self,metadata,action_spec):
                super().__init__(metadata,action_spec,config=artifact['config'])
                self.encoder=ZoneMLPFeatureEncoder(metadata,'zone-v2') if student else None
                self.action_calls=0;type(self).last_instance=self
            def reset(self):
                super().reset()
                if getattr(self,'encoder',None) is not None:self.encoder.reset()
            def get_action(self,obs):
                action=super().get_action(obs)
                if student:
                    pred=model.predict(self.encoder.transform_step(obs))
                    if pred.shape!=(len(self.encoder.zones),2) or not np.isfinite(pred).all():raise ValueError('Invalid student output')
                    action['continuous_action'][self.encoder.action_indices]=pred
                self.action_calls+=1
                if not np.isfinite(action['continuous_action']).all() or np.any(np.abs(action['continuous_action'])>1):raise ValueError('Invalid action')
                return action
        return Hybrid
    return {TEACHER:make(False),'mlp_zone':make(True)}


def summarize(rows, pairs, steps):
    if (len(rows)!=2*len(pairs) or {(r['building'],r['weather'],r['policy']) for r in rows}
        !={(b,w,k) for b,w in pairs for k in (TEACHER,'mlp_zone')}
        or any(r['steps']!=steps or r['calls']!=steps or not np.isfinite(r['score']) for r in rows)):
        raise ValueError('Missing/duplicate/incomplete validation')
    paired=[]
    for b,w in pairs:
        scores={r['policy']:r['score'] for r in rows if (r['building'],r['weather'])==(b,w)}
        paired.append({'building':b,'weather':w,**scores,'student_minus_teacher':scores['mlp_zone']-scores[TEACHER]})
    teacher=float(np.mean([r[TEACHER] for r in paired]));student=float(np.mean([r['mlp_zone'] for r in paired]))
    acceptable=(student<=teacher*1.05 and all(r['mlp_zone']<=r[TEACHER]*1.10 for r in paired))
    return {'status':'complete_development_10' if steps==8640 and len(pairs)==10 else 'smoke_only',
            'teacher_mean':teacher,'student_mean':student,'wins':sum(r['student_minus_teacher']<0 for r in paired),
            'retention_gate':bool(acceptable and steps==8640 and len(pairs)==10),
            'gate':'student mean <= teacher *1.05 and every scenario <= teacher *1.10; retention, not improvement',
            'paired':paired,'warning':'No Public prediction or auto-submit. Development panel already used in past design.'}


def validate(comp_dir, bundle, output, *, mode='smoke', evaluator=None):
    import pandas as pd
    comp_dir,bundle,output=map(lambda p:Path(p).resolve(),(comp_dir,bundle,output))
    artifact=load_teacher(bundle); report=json.loads((bundle/'distillation_training.json').read_text())
    if (report.get('schema')!=SCHEMA or report.get('status') not in (('trained_not_closed_loop_validated','smoke_training_only') if mode=='smoke' else ('trained_not_closed_loop_validated',))
        or report['model_sha256']!=sha256_file(bundle/'zone_mlp.npz')
        or report.get('teacher_config_sha256')!=CONFIG_SHA or report.get('teacher_source_sha256')!=POLICY_SHA
        or report.get('feature_source_sha256')!=sha256_file(__import__('inspect').getfile(ZoneMLPFeatureEncoder))):
        raise ValueError('Wrong/tampered trained model or feature source')
    if mode not in ('smoke','full'):raise ValueError('Use smoke or full')
    pairs=HOLDOUT_PAIRS if mode=='full' else (HOLDOUT_PAIRS[7],HOLDOUT_PAIRS[8]);steps=8640 if mode=='full' else 288
    if evaluator is None:
        from smart_buildings.evaluate import evaluate_policy_for_config
        evaluator=evaluate_policy_for_config
    identity={'schema':SCHEMA,'stage':'validation','mode':mode,'steps':steps,'seed':42,
              'model_sha256':report['model_sha256'],'training_report_sha256':sha256_file(bundle/'distillation_training.json'),
              'config_sha256':CONFIG_SHA,'policy_sha256':POLICY_SHA,'runner_sha256':sha256_file(__file__),
              'evaluator_sha256':sha256_file(__import__('inspect').getfile(evaluator)),
              'environment':environment_identity(comp_dir,pairs)}
    manifest_sha=prepare_output(output,identity);classes=policy_classes(artifact,MLPNumpyModel.load(bundle/'zone_mlp.npz'))
    rows=[];cwd=Path.cwd()
    try:
        os.chdir(comp_dir)
        for b,w in pairs:
            for key,cls in classes.items():
                folder=output/b/w/key;receipt=folder/'validation_receipt.json'
                if receipt.exists():
                    cached=json.loads(receipt.read_text())
                    if cached['manifest_sha256']!=manifest_sha or cached['summary_sha256']!=sha256_file(folder/'summary.json'):
                        raise ValueError('Corrupt validation receipt')
                    row=cached['row']
                    if (row['building'],row['weather'],row['policy'])!=(b,w,key):raise ValueError('Wrong cached scenario')
                else:
                    random.seed(42);np.random.seed(42)
                    summary=evaluator(output/b/w,comp_dir/'smart_buildings/training_scenarios'/b/w,key,cls,steps)
                    row={'building':b,'weather':w,'policy':key,'steps':summary['total_steps'],
                         'calls':cls.last_instance.action_calls,'score':abs(summary['total_reward']/steps),
                         **{k:summary[k] for k in audit.COMPONENTS if k in summary}}
                    if row['steps']!=steps or row['calls']!=steps:raise ValueError('Incomplete evaluation')
                    write_json(receipt,{'manifest_sha256':manifest_sha,'summary_sha256':sha256_file(folder/'summary.json'),'row':row})
                rows.append(row);pd.DataFrame(rows).to_csv(output/'progress.csv',index=False)
    finally:os.chdir(cwd)
    result=summarize(rows,pairs,steps)
    write_json(output/'distillation_validation.json',result)
    pd.DataFrame(rows).to_csv(output/'per_scenario.csv',index=False)
    pd.DataFrame(result['paired']).to_csv(output/'paired_comparison.csv',index=False)
    return result
