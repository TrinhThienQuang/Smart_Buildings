#!/usr/bin/env python3
"""Build a self-contained NumPy submission only after full paired validation."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'scripts'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def standalone_source(*,include_fast=False):
    base=(ROOT/'smart_buildings/learning/adaptive_plant_policy.py').read_text()
    derived=(ROOT/'smart_buildings/learning/thermal_load_policy.py').read_text()
    derived=derived.replace('from __future__ import annotations\n','')
    derived=derived.replace('from smart_buildings.learning.adaptive_plant_policy import AdaptivePlantPolicy\n','')
    source=base+'\n'+derived
    if include_fast:
        fast=(ROOT/'smart_buildings/learning/thermal_fast_policy.py').read_text()
        fast=fast.replace('from __future__ import annotations\n','')
        fast=fast.replace('from smart_buildings.learning.thermal_load_policy import ThermalLoadPolicy\n','')
        source+='\n'+fast
    return source


def transfer_source(config,*,optimized=False):
    controller='FastThermalLoadPolicy' if optimized else 'ThermalLoadPolicy'
    return f'''FROZEN_CONFIG = {config!r}
import sys
for path in ('/kaggle/input/competitions/neurips-2026-smart-buildings',
             '/kaggle/input/competitions/neurips-2026-smart-buildings/kaggle_evaluation'):
    if path not in sys.path:sys.path.insert(0,path)
from kaggle_evaluation import smart_buildings_inference_server

class TransferPolicy(smart_buildings_inference_server.Policy):
    def __init__(self,building_meta_data,action_spec):
        super().__init__(building_meta_data,action_spec)
        self.controller={controller}(building_meta_data,action_spec,FROZEN_CONFIG,variant='load_v2')
    def get_action(self,obs):
        return self.controller.get_action(obs)

smart_buildings_inference_server.SmartBuildingsInferenceServer(TransferPolicy).run(
    competition_data_folder='/kaggle/input/competitions/neurips-2026-smart-buildings/')
'''


def check_evidence(folder):
    import numpy as np
    from smart_buildings.learning.efficiency_experiment import TRAIN_PANEL,summarize
    from smart_buildings.learning.mlp_ablation import HOLDOUT_PAIRS
    folder=Path(folder)
    manifest=json.loads((folder/'manifest.json').read_text())
    selected=json.loads((folder/'selected.json').read_text())
    if (manifest['candidate']!='load_v2' or manifest['steps']!=8640 or manifest['seed']!=42
        or selected['candidate']!='load_v2' or not selected['selected_only_on_train']
        or selected['sources']!=manifest['sources']):
        raise ValueError('Wrong frozen selection or protocol')
    for path,expected in manifest['sources'].items():
        if sha(ROOT/path)!=expected:raise ValueError(f'Changed frozen file: {path}')
    reports={}
    for stage,pairs in (('train',TRAIN_PANEL),('development',HOLDOUT_PAIRS)):
        path=folder/(stage+'_report.json')
        report=json.loads(path.read_text())
        recomputed=summarize(report['rows'],pairs,('champion','load_v2'),8640)
        if recomputed!={k:v for k,v in report.items() if k!='rows'}:
            raise ValueError('Reported comparisons differ from paired rows')
        if not recomputed['comparisons']['load_v2']['passes_gate']:
            raise ValueError(f'{stage} gate failed; refuse submission export')
        if stage=='train' and selected['train_report_sha256']!=sha(path):
            raise ValueError('Train selection receipt differs')
        reports[stage]=report
    receipts={}
    for path in folder.glob('*.receipt.json'):
        receipt=json.loads(path.read_text());row=receipt['result']
        receipts[(row['building'],row['weather'],row['policy'])]=receipt
    common_environment=None
    for row in reports['development']['rows']:
        receipt=receipts[(row['building'],row['weather'],row['policy'])]
        origin=(ROOT/receipt['origin']).resolve()
        if not origin.is_relative_to(ROOT):raise ValueError('Receipt path escapes workspace')
        if receipt['result']!=row or row['seed']!=42:raise ValueError('Episode receipt differs')
        for name,key in (('trajectory.npz','trajectory_sha256'),('metadata.json','metadata_sha256')):
            if sha(origin/name)!=receipt[key]:raise ValueError('Altered profile output')
        meta=json.loads((origin/'metadata.json').read_text())
        environment={key:meta[key] for key in ('python','packages','simulator_sha256')}
        if common_environment is None:common_environment=environment
        elif environment!=common_environment:raise ValueError('Mixed development environments')
        config_path=ROOT/'smart_buildings/training_scenarios'/row['building']/row['weather']/'config.gin'
        if meta['config_sha256']!=sha(config_path):raise ValueError('Scenario config changed')
        if meta['plant_config']!=json.loads((ROOT/'configs/frozen_adaptive_champion.json').read_text()):
            raise ValueError('Profile config differs')
        if meta['source_sha256']['smart_buildings/learning/thermal_load_policy.py']!=manifest['sources']['smart_buildings/learning/thermal_load_policy.py']:
            raise ValueError('Development policy source differs')
        for name,expected in meta['simulator_sha256'].items():
            if sha(ROOT/name)!=expected:raise ValueError('Simulator changed during validation')
        if sha(origin/'source/profile_controller.py')!=manifest['sources']['scripts/profile_controller.py']:
            raise ValueError('Development runner source differs')
        with np.load(origin/'trajectory.npz',allow_pickle=False) as arrays:
            rewards=arrays['reward'];actions=arrays['actions'];discrete=arrays['discrete']
            if (len(rewards)!=8640 or not np.isfinite(rewards).all()
                or not np.isfinite(actions).all() or np.max(np.abs(actions))>1
                or not np.isin(discrete,[0,1]).all()
                or not np.isclose(abs(rewards[:,0].mean()),row['score'],rtol=1e-12,atol=1e-12)):
                raise ValueError('Invalid full episode arrays or score')
            weights=meta['weights']
            components=rewards[:,1:].mean(axis=0)*[weights['productivity_weight'],weights['energy_cost_weight'],weights['carbon_emission_weight']]/sum(weights.values())
            if not np.allclose(components,[row[k] for k in ('comfort_loss','energy_loss','carbon_loss')],rtol=1e-12,atol=1e-12):
                raise ValueError('Reported weighted components differ from actual reward responses')
    return manifest,reports


def check_fast_evidence(folder,reports):
    index_path=ROOT/'experiments/evidence/thermal-controller/fast_equivalence_index.json'
    index=json.loads(index_path.read_text())
    for path,expected in index['sources'].items():
        if sha(ROOT/path)!=expected:raise ValueError('Changed equivalence implementation')
    receipts={}
    for path in Path(folder).glob('*.receipt.json'):
        item=json.loads(path.read_text());row=item['result']
        receipts[(row['building'],row['weather'],row['policy'])]=item
    verified=0
    for stage in ('train','development'):
        for row in reports[stage]['rows']:
            if row['policy']!='load_v2':continue
            receipt=receipts[(row['building'],row['weather'],row['policy'])]
            origin=(ROOT/receipt['origin']).resolve()
            proof_path=Path(index['profiles'][str(origin)]).resolve()
            if not proof_path.is_relative_to(ROOT):raise ValueError('Equivalence proof escapes workspace')
            proof=json.loads(proof_path.read_text())
            if (proof['reference_sha256']!=sha(ROOT/'smart_buildings/learning/thermal_load_policy.py')
                or proof['optimized_sha256']!=sha(ROOT/'smart_buildings/learning/thermal_fast_policy.py')
                or len(proof['rows'])!=1):raise ValueError('Wrong equivalence source')
            actual=proof['rows'][0]
            if (actual['steps']!=8640 or not actual['exact_all_actions']
                or actual['trajectory_sha256']!=receipt['trajectory_sha256']
                or actual['metadata_sha256']!=receipt['metadata_sha256']):
                raise ValueError('Full exact action equivalence required')
            verified+=1
    if verified!=15:raise ValueError('All15 train/development candidate trajectories required')
    return {'index_sha256':sha(index_path),'verified_full_trajectories':verified,
            'optimized_source_sha256':sha(ROOT/'smart_buildings/learning/thermal_fast_policy.py')}


def build(folder,*,optimized=False):
    from build_mlp_notebooks import _code_cell,_md_cell,_notebook
    manifest,reports=check_evidence(folder)
    equivalence=check_fast_evidence(folder,reports) if optimized else None
    source=standalone_source(include_fast=optimized)
    cfg=json.loads((ROOT/'configs/frozen_adaptive_champion.json').read_text())
    comparison=reports['development']['comparisons']['load_v2']
    evidence={'schema':'thermal-submission-v1','variant':'load_v2','sources':manifest['sources'],
              'standalone_source_sha256':hashlib.sha256(source.encode()).hexdigest(),
              'config':cfg,'validation':reports,'public_score_verified':False,
              'implementation':'vectorized exact-equivalent allocation' if optimized else 'reference',
              'equivalence':equivalence}
    target=ROOT/'notebooks/thermal_control/21_submit_thermal_load.ipynb'
    cells=[_md_cell('thermal-instructions',f'''# 21 — Nộp controller nhận dạng tải nhiệt

Đây là **notebook submission mới**, đã chứa controller và cấu hình cố định.
Không có bước train offline.

1. Trên Kaggle, tạo New Notebook rồi chọn **File → Import Notebook** để nhập file này.
2. Gắn Input **Smart Buildings Competition**; chọn **Accelerator: None (CPU)**,
   **Internet: Off**. Không cần Output notebook18/20, rollout hoặc model MLP.
3. Chọn **Save Version → Save & Run All**. Khi phiên bản chạy thành công,
   chọn **Submit to Competition** để Kaggle chấm điểm.

Run All thông thường kiểm tra scenario mẫu; chưa tạo điểm Public mới.
Controller cập nhật mô hình nhiệt online trong từng episode và tự reset khi đổi scenario.

Development10 đủ 30 ngày: mean **{comparison['mean_score']:.9f}**,
giảm **{comparison['relative_improvement']:.1%}** so với champion,
thắng **{comparison['wins']}/10**. Đây là panel đã dùng trong nghiên cứu trước,
không phải điểm Public mới. Mục tiêu Public khoảng 0,01 chỉ được xác nhận sau khi chấm.
'''),_code_cell('thermal-controller',source),_code_cell('thermal-gateway',transfer_source(cfg,optimized=optimized))]
    notebook=_notebook(cells)
    target.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+'\n')
    (ROOT/'experiments/evidence/thermal-controller/submission_evidence.json').write_text(json.dumps(evidence,indent=2))
    print(target)
    return target


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validation',type=Path,required=True)
    parser.add_argument('--optimized',action='store_true',help='Require exact action replay on all15 full candidate trajectories')
    args=parser.parse_args()
    build(args.validation,optimized=args.optimized)
