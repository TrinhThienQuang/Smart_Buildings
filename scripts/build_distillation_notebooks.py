#!/usr/bin/env python3
"""Build three self-contained Kaggle experiments; never submit or optimize teacher."""
import json
from build_mlp_notebooks import ROOT,_notebook,_md_cell,_code_cell
from build_anchored_notebooks import reference_source

FILES=['learning/zone_mlp.py','learning/rollout_dataset.py','learning/mlp_ablation.py','learning/adaptive_audit.py','learning/adaptive_distillation.py']

def setup(simulator):
    sources={'smart_buildings/'+name:(ROOT/'smart_buildings'/name).read_text() for name in FILES}
    code='''from pathlib import Path
import os, sys, json, importlib.util
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
os.environ['MPLBACKEND']='Agg'
INPUT_ROOT=Path('/kaggle/input')
WORK_ROOT=Path('/kaggle/working')
RUNTIME=WORK_ROOT/'distillation_runtime'
'''+f'SOURCES={sources!r}\n'
    code+='''for relative, source in SOURCES.items():
    path=RUNTIME/relative
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(source,encoding='utf-8')
for relative in ('smart_buildings/__init__.py','smart_buildings/learning/__init__.py'):
    (RUNTIME/relative).write_text('')
'''
    if simulator:
        code+='''COMP_DIR=INPUT_ROOT/'competitions/neurips-2026-smart-buildings'
assert (COMP_DIR/'smart_buildings/evaluate.py').is_file(), 'Add competition Input'
sys.path.insert(0,str(COMP_DIR))
import smart_buildings
assert Path(smart_buildings.__file__).resolve()==(COMP_DIR/'smart_buildings/__init__.py').resolve(), 'Use a fresh session'
smart_buildings.__path__.append(str(RUNTIME/'smart_buildings'))
'''
        code+=f"EVALUATOR_SOURCE={(ROOT/'smart_buildings/evaluate.py').read_text()!r}\n"
        code+='''# Preserve simulator dynamics; this evaluator adds aligned rollout export.
eval_path=RUNTIME/'evaluate_distillation.py'
eval_path.write_text(EVALUATOR_SOURCE)
spec=importlib.util.spec_from_file_location('distillation_evaluator',eval_path)
evaluator_module=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=evaluator_module
spec.loader.exec_module(evaluator_module)
EVALUATOR=evaluator_module.evaluate_policy_for_config
'''
    else: code+='sys.path.insert(0,str(RUNTIME))\n'
    code+='from smart_buildings.learning import adaptive_distillation as distill\n'
    return code

def build(stage):
    if stage==14:
        title='14 — Thu rollout từ adaptive champion (không tối ưu lại)'
        intro='Input: **Smart Buildings Competition** + **toàn bộ Output exp-quang-adaptive-plant-opt V1, run376954461** đã dùng cho submission0.02128. CPU/None, Internet Off. Không gắn PID rollout cũ. Không submit notebook này.'
        run=f'REFERENCE_SOURCE={reference_source()!r}\n'+'''MODE='smoke'  # after success change to 'full' and Save & Run All once
CONFIG_PATH=None  # exact adaptive-opt-full/best_config.json if multiple artifacts
artifact=distill.audit.load_artifact(INPUT_ROOT,REFERENCE_SOURCE,explicit_config=CONFIG_PATH)
distill.check_teacher(artifact)
OUTPUT_DIR=WORK_ROOT/('adaptive-distill-rollouts-'+MODE)
report=distill.collect(COMP_DIR,artifact,OUTPUT_DIR,mode=MODE,evaluator=EVALUATOR)
print(json.dumps(report,indent=2))
'''
        usage='Smoke: 2 train pairs ×288 bước, không dùng train bản đầy đủ. Full:20 cặp buildings1/2/4/5 ×8640 bước. Chạy tuần tự để tránh OOM; có receipt để resume trong cùng working directory nếu mọi hash khớp. Sau Succeeded kiểm tra distillation_collection.json: status=complete_train_20,20 episodes. Lưu đúng version Output để gắn notebook15. Dự trù nhiều giờ CPU; dừng sau thu đủ20, không tự khởi động train. Panel12 generalization cũ sẽ trở thành dữ liệu train khi dùng output này, không gọi là independent test của student nữa.'
    elif stage==15:
        title='15 — Train zone MLP từ adaptive rollout'
        intro='Input: **toàn bộ Output full của notebook14**. GPU T4 hoặc CPU, Internet Off; không cần Input cuộc thi/PID/Ridge. Chỉ train imitation, không submit.'
        run='''DATASET_INPUT=None  # exact adaptive-distill-rollouts-full directory if ambiguous
EPOCHS=12
SEED=42
root=distill.find_root(INPUT_ROOT,'distillation_collection.json',DATASET_INPUT)
OUTPUT_DIR=WORK_ROOT/'adaptive-zone-mlp-v1'
report=distill.train(root,OUTPUT_DIR,epochs=EPOCHS,seed=SEED)
print(json.dumps(report,indent=2))
'''
        usage='Model:26 causal features zone-v2,hidden96,2 residual blocks. Split80/20 theo thời gian, purge288,stride2,tối đa16 zone/timestep; scaler chỉ fit train, scale sàn0.1 để tránh khuếch đại feature gần hằng. Target: lệnh damper/reheat adaptive, không phải PID và không học cả Plant. Load từng episode để giảm RAM. Có kiểm tra PyTorch→NumPy và save/load parity. Status=trained_not_closed_loop_validated chỉ có nghĩa train xong, MAE không phải reward. Save & Run All; khi Succeeded gắn toàn bộ Output vào notebook16. Nếu output đã có, dùng session mới hoặc đổi OUTPUT_DIR; không ghi đè model cũ.'
    else:
        title='16 — Đối chứng adaptive gốc và adaptive Plant + MLP Zone'
        intro='Input: **Smart Buildings Competition** + **toàn bộ Output notebook15**. CPU/None, Internet Off. Không rollout/PID/Ridge. Không submit; giữ nguyên champion0.02128.'
        run='''MODE='smoke'  # after success change to 'full', Save & Run All
MODEL_INPUT=None  # exact adaptive-zone-mlp-v1 directory if ambiguous
bundle=distill.find_root(INPUT_ROOT,'distillation_training.json',MODEL_INPUT)
OUTPUT_DIR=WORK_ROOT/('adaptive-distill-validation-'+MODE)
report=distill.validate(COMP_DIR,bundle,OUTPUT_DIR,mode=MODE,evaluator=EVALUATOR)
print(json.dumps(report,indent=2))
'''
        usage='Smoke:2 cặp ×2 controller ×288 bước. Full:10 cặp buildings7/8 ×2 controller ×8640 bước. Khoảng3–5 giờ CPU là ước lượng từ các audit trước, không cam kết runtime. Chỉ đổi hai lệnh zone, giữ adaptive Plant+config nguyên; teacher vẫn cập nhật trạng thái nội bộ từ observation mỗi bước. Không pha alpha hoặc thêm smoothing để tránh đổi thêm biến. Model lỗi thì dừng, không fallback âm thầm. Gate giữ chất lượng: mean student≤1.05×teacher và mọi scenario≤1.10×teacher (đề xuất đặt trước); đây không phải gate cải thiện hoặc dự báo Public. Đọc distillation_validation.json,per_scenario.csv,paired_comparison.csv và term comfort/energy/carbon. Nếu teacher tái lập khác0.019837183258 đáng kể, đối chiếu môi trường trước khi kết luận. Panel7/8 là development đã dùng trước, không gọi test độc lập. Chưa có điểm model mới; không submit tự động.'
    return _notebook([_md_cell('intro','# '+title+'\n\n'+intro),_code_cell('runtime',setup(stage!=15)),_code_cell('run',run),_md_cell('interpretation','## Cách đọc kết quả và bước tiếp\n\n'+usage)])

if __name__=='__main__':
    for n,name in [(14,'collect_adaptive_rollouts'),(15,'train_adaptive_zone_mlp'),(16,'validate_adaptive_zone_mlp')]:
        path=ROOT/'notebooks'/'mlp'/f'{n}_{name}.ipynb'
        path.write_text(json.dumps(build(n),indent=1,ensure_ascii=False)+'\n')
        print(path)
