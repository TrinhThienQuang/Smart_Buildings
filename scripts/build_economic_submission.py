#!/usr/bin/env python3
"""Export a gated submission or an explicitly uncertified research candidate."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from build_thermal_submission import standalone_source
from build_mlp_notebooks import _code_cell,_md_cell,_notebook

EVIDENCE=ROOT/'experiments/evidence/economic-thermal-20261208'
RUNS=ROOT/'results/economic-thermal-20261208'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def economic_source(controller='EconomicThermalPolicy'):
    derived=(ROOT/'smart_buildings/learning/economic_thermal_policy.py').read_text()
    derived=derived.replace('from __future__ import annotations\n','')
    derived=derived.replace('from smart_buildings.learning.thermal_fast_policy import FastThermalLoadPolicy\n','')
    source=standalone_source(include_fast=True)+'\n'+derived
    if controller in ('NightBandThermalPolicy','RampedThermalPolicy','StoredCoolingPolicy','VacancyAwareThermalPolicy'):
        extra=(ROOT/'smart_buildings/learning/night_band_thermal_policy.py').read_text()
        extra=extra.replace('from __future__ import annotations\n','').replace('from smart_buildings.learning.economic_thermal_policy import EconomicThermalPolicy\n','')
        source+='\n'+extra
        if controller in ('RampedThermalPolicy','StoredCoolingPolicy','VacancyAwareThermalPolicy'):
            ramp=(ROOT/'smart_buildings/learning/ramped_thermal_policy.py').read_text()
            ramp=ramp.replace('from __future__ import annotations\n','').replace('from smart_buildings.learning.night_band_thermal_policy import NightBandThermalPolicy\n','')
            source+='\n'+ramp
            if controller in ('StoredCoolingPolicy','VacancyAwareThermalPolicy'):
                stored=(ROOT/'smart_buildings/learning/stored_cooling_policy.py').read_text()
                stored=stored.replace('from __future__ import annotations\n','').replace('from smart_buildings.learning.ramped_thermal_policy import RampedThermalPolicy\n','')
                source+='\n'+stored
                if controller=='VacancyAwareThermalPolicy':
                    vacancy=(ROOT/'smart_buildings/learning/vacancy_aware_thermal_policy.py').read_text()
                    vacancy=vacancy.replace('from __future__ import annotations\n','').replace('from smart_buildings.learning.stored_cooling_policy import StoredCoolingPolicy\n','')
                    source+='\n'+vacancy
    elif controller!='EconomicThermalPolicy':raise ValueError('Unsupported controller')
    return source


def transfer_source(config,options,controller='EconomicThermalPolicy'):
    if controller not in ('EconomicThermalPolicy','NightBandThermalPolicy','RampedThermalPolicy','StoredCoolingPolicy','VacancyAwareThermalPolicy'):raise ValueError('Unsupported controller')
    return f'''FROZEN_CONFIG = {config!r}
ECONOMIC_OPTIONS = {options!r}
import sys
for path in ('/kaggle/input/competitions/neurips-2026-smart-buildings',
             '/kaggle/input/competitions/neurips-2026-smart-buildings/kaggle_evaluation'):
    if path not in sys.path: sys.path.insert(0,path)
from kaggle_evaluation import smart_buildings_inference_server

class TransferPolicy(smart_buildings_inference_server.Policy):
    def __init__(self,building_meta_data,action_spec):
        super().__init__(building_meta_data,action_spec)
        self.controller={controller}(building_meta_data,action_spec,FROZEN_CONFIG,**ECONOMIC_OPTIONS)
    def get_action(self,obs):
        return self.controller.get_action(obs)

smart_buildings_inference_server.SmartBuildingsInferenceServer(TransferPolicy).run(
    competition_data_folder='/kaggle/input/competitions/neurips-2026-smart-buildings/')
'''


def check_evidence(*,candidate_only=False):
    import numpy as np
    from smart_buildings.learning.efficiency_experiment import TRAIN_PANEL
    from smart_buildings.learning.mlp_ablation import HOLDOUT_PAIRS
    selected=json.loads((EVIDENCE/'selected.json').read_text())
    gate=json.loads((EVIDENCE/'export_gate.json').read_text())
    if not selected['selected_only_on_train']:raise ValueError('Train-only selection required')
    if sha(EVIDENCE/'train_report.json')!=selected['train_report_sha256']:raise ValueError('Selection report differs')
    for p,d in selected['sources'].items():
        if sha(ROOT/p)!=d:raise ValueError('Frozen source differs: '+p)
    reports={}
    for stage,panel in [('train',TRAIN_PANEL),('development',HOLDOUT_PAIRS)]:
        size=len(panel)
        report=json.loads((EVIDENCE/(stage+'_report.json')).read_text());rows=report['rows']
        if len(rows)!=size:raise ValueError('Full paired panel required')
        if not report['comparison']['passes_gate'] and not (candidate_only and stage=='development'):
            raise ValueError('Full paired gate failed')
        actual_pairs=[(r['candidate']['building'],r['candidate']['weather']) for r in rows]
        if len(set(actual_pairs))!=size or set(actual_pairs)!=set(panel):raise ValueError('Wrong scenario panel')
        for row in rows:
            environment=None
            for role in ('baseline','candidate'):
                r=row[role]
                p=(ROOT/r['origin'] if role=='baseline' else RUNS/f"full-{r['building']}-{r['weather']}")
                if r['steps']!=8640:raise ValueError('Full month required')
                for n in ('trajectory','metadata'):
                    path=p/(n+('.npz' if n=='trajectory' else '.json'))
                    if sha(path)!=r[n+'_sha256']:raise ValueError('Changed evidence')
                m=json.loads((p/'metadata.json').read_text())
                runtime={k:m[k] for k in ('python','packages')}
                if role=='baseline':environment=runtime
                elif runtime['python']!=environment['python'] or any(environment['packages'].get(k)!=v for k,v in runtime['packages'].items()):raise ValueError('Mixed paired core environments')
                if role=='candidate':
                    if m['options']!=selected['options'] or r['options']!=selected['options'] or m['seed']!=42:raise ValueError('Candidate config differs')
                    for f,digest in selected['sources'].items():
                        if m['sources'][f]!=digest:raise ValueError('Candidate source identity differs')
                with np.load(p/'trajectory.npz',allow_pickle=False) as arrays:
                    reward=arrays['reward'];a=arrays['actions'];d=arrays['discrete']
                    if reward.shape!=(8640,4) or not np.isfinite(reward).all() or not np.isfinite(a).all() or abs(a).max()>1 or not np.isin(d,[0,1]).all():raise ValueError('Invalid recorded trajectory')
                    if abs(abs(reward[:,0].mean())-r['score'])>1e-12:raise ValueError('Reported score differs')
                    if not np.allclose(reward[:,1:].mean(0)*[.6,.2,.2],[r[k] for k in ('comfort_loss','energy_loss','carbon_loss')],rtol=0,atol=1e-12):raise ValueError('Reported reward breakdown differs')
            if (row['baseline']['building'],row['baseline']['weather'])!=(row['candidate']['building'],row['candidate']['weather']):raise ValueError('Unpaired scenario')
        old=np.array([r['baseline']['score'] for r in rows]);new=np.array([r['candidate']['score'] for r in rows])
        if not np.isclose(new.mean(),report['comparison']['candidate_mean'],rtol=0,atol=1e-12):raise ValueError('Reported mean differs')
        threshold=gate['submission_gate_development_mean_reduction'] if stage=='development' else gate['train_gate_mean_reduction']
        strict_pass=(1-new.mean()/old.mean()>=threshold and np.max(new/old-1)<=gate['maximum_pair_regression'] and (new<old).sum()>=.8*size)
        if not strict_pass:
            # This mode exports a review/measurement artifact. It does not
            # certify the declared25% gate or the hidden Public target.
            if not (candidate_only and stage=='development' and np.all(new<old)):
                raise ValueError('Export gate failed')
        reports[stage]=report
    return selected,reports


def main():
    global EVIDENCE,RUNS
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence',type=Path,default=EVIDENCE)
    parser.add_argument('--runs',type=Path,default=RUNS)
    parser.add_argument('--candidate-only',action='store_true',help='Export an explicitly uncertified candidate; still require full raw evidence and10/10 development wins')
    args=parser.parse_args();EVIDENCE=args.evidence.resolve();RUNS=args.runs.resolve()
    selected,reports=check_evidence(candidate_only=args.candidate_only)
    cfg=json.loads((ROOT/'configs/frozen_adaptive_champion.json').read_text())
    controller=selected.get('controller_class','EconomicThermalPolicy')
    source=economic_source(controller);gateway=transfer_source(cfg,selected['options'],controller)
    compile(source,'<controller>','exec');compile(gateway,'<gateway>','exec')
    c=reports['development']['comparison']
    instructions=f'''# 22 — Ứng viên controller tiết kiệm theo tải nhiệt

Bản mới so với notebook21 (Public đã thấy **0,01269**). Chứa toàn bộ controller;
không cần train hoặc gắn Output notebook khác.

1. Tạo notebook Kaggle mới và **File → Import Notebook** file này.
2. Gắn **Smart Buildings Competition**. **Accelerator: None (CPU)**, **Internet: Off**.
3. **Save Version → Save & Run All**. Khi chạy thành công, chọn **Submit to Competition**.

Kiểm tra local development10, mỗi episode8640 bước/30 ngày, seed42:
mean **{c['baseline_mean']:.9f} → {c['candidate_mean']:.9f}**, giảm **{c['relative_reduction']:.1%}**,
thắng **{c['wins']}/10**. Panel đã dùng nghiên cứu trước; đây không phải test ẩn độc lập.
Điểm Public dưới0,01 chưa được xác nhận. Run All mẫu không thay cho Submit.

Controller học tải online riêng từng episode, giảm áp suất bơm theo nhu cầu và
giảm điều hòa ngoài giờ; không đọc simulator state hoặc weather tương lai.
'''
    if args.candidate_only:
        instructions+='''
## Trạng thái của ứng viên

Đã kiểm tra đủ5 ca train và10 ca development, mỗi ca8640 bước. Bản này
**chưa vượt ngưỡng giảm25% development** đặt cho bản xuất chính thức.
File được cung cấp để kiểm tra/chấm tiếp; không phải chứng nhận Public dưới0,01.
Giảm tải khi count0 liên tục một giờ trong giờ comfort; phục hồi ngay khi có người.
Chỉ dùng metadata và quan sát hợp lệ. Không ghép solution code bên ngoài.
'''
    cells=[_md_cell('economic-instructions',instructions),_code_cell('economic-controller',source),_code_cell('economic-server',gateway)]
    target=ROOT/'notebooks'/'thermal_control'/('22_candidate_vacancy_thermal.ipynb' if args.candidate_only else '22_submit_economic_thermal.ipynb')
    target.write_text(json.dumps(_notebook(cells),ensure_ascii=False,indent=1)+'\n')
    evidence={'notebook_sha256':sha(target),'source_sha256':hashlib.sha256(source.encode()).hexdigest(),
              'selected_sha256':sha(EVIDENCE/'selected.json'),'options':selected['options'],
              'reports':{k:sha(EVIDENCE/(k+'_report.json')) for k in reports},
              'public_target_verified':False,'candidate_only':args.candidate_only,
              'development_report_passes_declared_gate':c['passes_gate']}
    evidence_name='candidate_evidence.json' if args.candidate_only else 'submission_evidence.json'
    (EVIDENCE/evidence_name).write_text(json.dumps(evidence,indent=2)+'\n')
    print(target)


if __name__=='__main__':main()
