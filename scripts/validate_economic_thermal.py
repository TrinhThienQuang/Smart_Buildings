#!/usr/bin/env python3
"""Finish train5 before selecting and evaluating the previously seen dev10."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from smart_buildings.learning.efficiency_experiment import TRAIN_PANEL
from smart_buildings.learning.mlp_ablation import HOLDOUT_PAIRS

OUT=ROOT/'results/economic-thermal-20261208'
EVIDENCE=ROOT/'experiments/evidence/economic-thermal-20261208'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,value):
    temp=Path(str(path)+'.tmp');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)


def main():
    global OUT,EVIDENCE
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUT)
    parser.add_argument('--evidence',type=Path,default=EVIDENCE)
    parser.add_argument('--train-only',action='store_true')
    parser.add_argument('--workers',type=int,choices=range(1,9),default=4)
    args=parser.parse_args();OUT=args.output.resolve();EVIDENCE=args.evidence.resolve()
    OUT.mkdir(parents=True,exist_ok=True);EVIDENCE.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((EVIDENCE/'train_candidate.json').read_text())
    runner=manifest.get('runner','scripts/run_economic_thermal.py')
    def frozen():
        for p,d in manifest['sources'].items():
            if sha(ROOT/p)!=d:raise ValueError('Frozen source changed: '+p)
    frozen()
    index_path=ROOT/'experiments/evidence/thermal-controller/fast_equivalence_index.json'
    index=json.loads(index_path.read_text())
    for p,d in index['sources'].items():
        if sha(ROOT/p)!=d:raise ValueError('V2 equivalence source changed')
    baselines={}
    # Lookup receipts without opening development scores before train gate.
    origins={}
    for path,proof in index['profiles'].items():
        p=Path(path)
        meta=json.loads((p/'metadata.json').read_text())
        origins[(meta['building'],meta['weather'])]=(p,Path(proof))
    def baseline(b,w):
        if (b,w) in baselines:return baselines[b,w]
        p,proof_path=origins[b,w]
        m=json.loads((p/'metadata.json').read_text());proof=json.loads(proof_path.read_text())
        exact=proof['rows'][0]
        if (not exact['exact_all_actions'] or exact['steps']!=8640
            or exact['trajectory_sha256']!=sha(p/'trajectory.npz')
            or exact['metadata_sha256']!=sha(p/'metadata.json')):raise ValueError('Bad baseline action proof')
        for path,d in m['simulator_sha256'].items():
            if sha(ROOT/path)!=d:raise ValueError('Baseline simulator changed: '+path)
        for package,version in m['packages'].items():
            if importlib.metadata.version(package)!=version:raise ValueError('Baseline package differs')
        if m['python']!=sys.version or m['seed']!=42:raise ValueError('Baseline runtime/seed differs')
        scenario=ROOT/'smart_buildings/training_scenarios'/b/w/'config.gin'
        if sha(scenario)!=m['config_sha256']:raise ValueError('Baseline scenario changed')
        with np.load(p/'trajectory.npz',allow_pickle=False) as x:
            r=x['reward'];assert r.shape==(8640,4) and np.isfinite(r).all()
            terms=r[:,1:].mean(0)*[.6,.2,.2]
            score=float(abs(r[:,0].mean()));assert np.isclose(terms.sum(),score)
        row={'building':b,'weather':w,'score':score,'comfort_loss':float(terms[0]),
             'energy_loss':float(terms[1]),'carbon_loss':float(terms[2]),'steps':8640,
             'origin':str(p.relative_to(ROOT)),'trajectory_sha256':sha(p/'trajectory.npz'),
             'metadata_sha256':sha(p/'metadata.json'),'action_proof_sha256':sha(proof_path)}
        baselines[b,w]=row
        return row
    def folder(b,w):return OUT/f'full-{b}-{w}'
    owned={};logs={}
    def alive_process(b,w):
        wanted=str(folder(b,w).relative_to(ROOT))
        hits=[]
        for p in Path('/proc').iterdir():
            if not p.name.isdigit():continue
            try:args=(p/'cmdline').read_bytes().split(b'\0')
            except (FileNotFoundError,PermissionError,ProcessLookupError):continue
            if runner.encode() in args and wanted.encode() in args:
                hits.append(int(p.name))
        if len(hits)>1:raise ValueError('Duplicate simulation '+wanted)
        return hits[0] if hits else None
    def active_simulations():
        scripts={b'scripts/run_economic_thermal.py',b'scripts/run_night_band_thermal.py',
                 b'scripts/run_precool_thermal.py',b'scripts/run_predictive_thermal.py',
                 b'scripts/run_ramped_thermal.py',b'scripts/run_stored_cooling.py',
                 b'scripts/run_vacancy_thermal.py',b'scripts/run_two_step_thermal.py'}
        count=0
        for p in Path('/proc').iterdir():
            if not p.name.isdigit():continue
            try:
                args=set((p/'cmdline').read_bytes().split(b'\0'))
                state=(p/'stat').read_text().split(') ',1)[1].split()[0]
                if scripts.intersection(args) and state not in ('T','t','Z') and (p/'cwd').resolve()==ROOT:count+=1
            except (FileNotFoundError,PermissionError,ProcessLookupError):continue
        return count
    def finish(p):
        s=json.loads((p/'summary.json').read_text())
        if (s['steps']!=8640 or s['seed']!=42 or s['baseline']
            or s['options']!=manifest['options']):raise ValueError('Candidate protocol differs')
        if s['trajectory_sha256']!=sha(p/'trajectory.npz') or s['metadata_sha256']!=sha(p/'metadata.json'):
            raise ValueError('Candidate file digest differs')
        m=json.loads((p/'metadata.json').read_text())
        for f,d in manifest['sources'].items():
            if m['sources'][f]!=d:raise ValueError('Candidate source differs')
        with np.load(p/'trajectory.npz',allow_pickle=False) as x:
            r=x['reward'];a=x['actions'];discrete=x['discrete']
            if r.shape!=(8640,4) or not np.isfinite(r).all() or not np.isfinite(a).all() or np.max(abs(a))>1 or not np.isin(discrete,[0,1]).all():
                raise ValueError('Invalid trajectory')
            if abs(abs(r[:,0].mean())-s['score'])>1e-12:raise ValueError('Score differs from actual reward')
        return s
    def compare(rows,stage_name):
        old=np.array([r['baseline']['score'] for r in rows]);new=np.array([r['candidate']['score'] for r in rows]);d=new-old
        result={'pairs':len(rows),'baseline_mean':float(old.mean()),'candidate_mean':float(new.mean()),
                'relative_reduction':float(1-new.mean()/old.mean()),'wins':int((new<old).sum()),
                'worst_relative_regression':float(np.max(new/old-1)),
                'worst_leave_one_out_delta':float(max(np.delete(d,i).mean() for i in range(len(d))))}
        g=manifest['gate']
        if stage_name=='development':
            export=json.loads((EVIDENCE/'export_gate.json').read_text())
            g={'minimum_mean_reduction':export['submission_gate_development_mean_reduction'],
               'minimum_wins_fraction':export['minimum_development_wins']/len(rows),
               'maximum_relative_pair_regression':export['maximum_pair_regression']}
        result['gate_stage']=stage_name
        result['required_mean_reduction']=g['minimum_mean_reduction']
        result['passes_gate']=(result['relative_reduction']>=g['minimum_mean_reduction']
            and result['wins']/len(rows)>=g['minimum_wins_fraction']
            and result['worst_relative_regression']<=g['maximum_relative_pair_regression']
            and result['worst_leave_one_out_delta']<0)
        return result
    def stage(pairs,name):
        rows={}
        while len(rows)<len(pairs):
            frozen();running=[]
            for b,w in pairs:
                if (b,w) in rows:continue
                p=folder(b,w)
                if (p/'summary.json').exists():
                    candidate=finish(p)
                    rows[b,w]={'baseline':baseline(b,w),'candidate':candidate}
                    print(json.dumps({'completed':name,'building':b,'weather':w,'score':candidate['score']}),flush=True)
                    continue
                pid=alive_process(b,w)
                if pid is not None:running.append((b,w,pid));continue
                if p.exists() and any(p.iterdir()):raise RuntimeError('Stopped without summary: '+str(p))
            slots=max(0,args.workers-active_simulations())
            for b,w in pairs:
                if len(running)>=args.workers or slots<=0:break
                if (b,w) in rows or any((b,w)==r[:2] for r in running):continue
                p=folder(b,w);log=open(OUT/(p.name+'.log'),'a');logs[b,w]=log
                proc=subprocess.Popen([str(ROOT/'.venv/bin/python'),runner,
                    '--building',b,'--weather',w,'--output',str(p.relative_to(ROOT)),
                    '--options',json.dumps(manifest['options'])],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                owned[b,w]=proc;running.append((b,w,proc.pid))
                slots-=1
                print(json.dumps({'started':name,'building':b,'weather':w,'pid':proc.pid}),flush=True)
            write(EVIDENCE/'progress.json',{'stage':name,'completed':len(rows),'total':len(pairs),'workers':args.workers,
                  'running':[{'building':b,'weather':w,'pid':pid} for b,w,pid in running]})
            if len(rows)<len(pairs):time.sleep(5)
        ordered=[rows[pair] for pair in pairs];report={'comparison':compare(ordered,name),'rows':ordered}
        write(EVIDENCE/(name+'_report.json'),report)
        print(json.dumps({name:report['comparison']}),flush=True)
        return report
    train=stage(TRAIN_PANEL,'train')
    if not train['comparison']['passes_gate']:
        print('TRAIN_GATE_FAILED: no development and no submission',flush=True);return
    if args.train_only:
        print('TRAIN_ONLY: full train gate passed; no development scheduled',flush=True);return
    selected={**manifest,'train_report_sha256':sha(EVIDENCE/'train_report.json'),
              'selected_only_on_train':True,'development_role':'Previously seen development panel; not independent hidden test'}
    write(EVIDENCE/'selected.json',selected)
    stage(HOLDOUT_PAIRS,'development')


if __name__=='__main__':main()
