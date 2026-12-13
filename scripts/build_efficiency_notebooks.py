#!/usr/bin/env python3
"""Package full-horizon efficiency research and a strictly gated NumPy submission."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

from build_mlp_notebooks import ROOT, _code_cell, _md_cell, _notebook

CHAMPION_SHA = "a4b5ef33f5b47b46d17a6f600cb80337f65184960e97aeab285d361957607038"
BASE_SHA = "1b243673f716b37349b70fc7e34cb866c4e21f31284236d689ef7eca28644cb7"
FILES = ("adaptive_plant_policy.py", "efficient_adaptive_policy.py", "efficiency_experiment.py", "mlp_ablation.py")


def standalone_source():
    base = (ROOT / "smart_buildings/learning/adaptive_plant_policy.py").read_text()
    assert hashlib.sha256(base.encode()).hexdigest() == BASE_SHA
    wrapper = (ROOT / "smart_buildings/learning/efficient_adaptive_policy.py").read_text()
    wrapper = wrapper.replace("from __future__ import annotations\n", "")
    wrapper = wrapper.replace("from smart_buildings.learning.adaptive_plant_policy import AdaptivePlantPolicy\n", "")
    return base + "\n" + wrapper


def bundle_loader(source_sha):
    # Same checks run before export and when loading a submission input.
    runtime_hashes = {name: hashlib.sha256((ROOT / "smart_buildings/learning" / name).read_bytes()).hexdigest()
                      for name in ("adaptive_plant_policy.py", "efficient_adaptive_policy.py")}
    champion_config = json.loads((ROOT / "configs/frozen_adaptive_champion.json").read_text())
    runner_sha = hashlib.sha256((ROOT / "smart_buildings/learning/efficiency_experiment.py").read_bytes()).hexdigest()
    return f'''import hashlib
import json
from pathlib import Path
EXPECTED_SOURCE_SHA = {source_sha!r}
EXPECTED_CHAMPION_SHA = {CHAMPION_SHA!r}
EXPECTED_RUNTIME_HASHES = {runtime_hashes!r}
EXPECTED_CHAMPION_CONFIG = {champion_config!r}
EXPECTED_RUNNER_SHA = {runner_sha!r}
EXPECTED_PAIRS = tuple(("building_train_" + str(b), w) for b, w in (
    (7,"atlanta_8"),(7,"denver_5"),(7,"fairbanks_7"),(7,"phoenix_3"),(7,"singapore_6"),
    (8,"atlanta_1"),(8,"denver_6"),(8,"fairbanks_8"),(8,"phoenix_4"),(8,"singapore_7")))

def validate_bundle(bundle):
    if (bundle.get("schema") != "efficient-adaptive-submission-v1"
        or bundle.get("source_sha256") != EXPECTED_SOURCE_SHA
        or bundle.get("champion_sha256") != EXPECTED_CHAMPION_SHA):
        raise ValueError("Wrong bundle/source/champion")
    selected = bundle["selected"]
    if selected == "champion": raise ValueError("Candidate required")
    rows = bundle["validation_rows"]
    expected = {{(b,w,k) for b,w in EXPECTED_PAIRS for k in ("champion",selected)}}
    if (len(rows) != 20 or {{(r["building"],r["weather"],r["policy"]) for r in rows}} != expected
        or any(r["steps"] != 8640 or not np.isfinite(r["score"]) or r["score"] < 0 for r in rows)):
        raise ValueError("Complete 10-scenario paired validation required")
    config = bundle["candidate"]
    if not isinstance(config.get("plant"), dict) or config.get("efficiency") is None:
        raise ValueError("Missing candidate parameters")
    AdaptivePlantConfig(**config["plant"])
    EfficiencyConfig(**config["efficiency"])
    if (set(config["plant"]) != set(AdaptivePlantConfig().to_dict())
        or not all(np.isfinite(v) for v in config["plant"].values())):
        raise ValueError("Complete finite plant parameters required")
    manifest = bundle["validation_manifest"]
    if (manifest.get("steps") != 8640 or set(map(tuple,manifest.get("panel",[]))) != set(EXPECTED_PAIRS)
        or manifest.get("configs",{{}}).get(selected) != config
        or manifest.get("configs",{{}}).get("champion") != {{"plant":EXPECTED_CHAMPION_CONFIG,"efficiency":None}}
        or manifest.get("runtime_sources") != EXPECTED_RUNTIME_HASHES
        or manifest.get("runner_sha256") != EXPECTED_RUNNER_SHA):
        raise ValueError("Candidate differs from validated configuration")
    reference = np.array([next(r["score"] for r in rows if (r["building"],r["weather"],r["policy"]) == (b,w,"champion")) for b,w in EXPECTED_PAIRS])
    candidate = np.array([next(r["score"] for r in rows if (r["building"],r["weather"],r["policy"]) == (b,w,selected)) for b,w in EXPECTED_PAIRS])
    delta = candidate-reference
    if not (reference.mean() > 0 and candidate.mean() <= reference.mean()*.95
            and (delta < 0).sum() >= 7 and np.all(candidate <= reference*1.10)
            and max((delta.sum()-d)/9 for d in delta) < 0):
        raise ValueError("Candidate failed the full-horizon improvement gate")
    return config

def load_bundle(input_root, explicit=None):
    paths = [Path(explicit)] if explicit is not None else sorted(Path(input_root).rglob("efficiency_submission.json"))
    if len(paths) != 1: raise ValueError("Attach exactly one validated efficiency output or set BUNDLE_PATH")
    bundle = json.loads(paths[0].read_text())
    return validate_bundle(bundle)
'''


def build():
    policy = standalone_source()
    source_sha = hashlib.sha256(policy.encode()).hexdigest()
    loader = bundle_loader(source_sha)
    champion = (ROOT / "configs/frozen_adaptive_champion.json").read_text()
    assert hashlib.sha256(champion.encode()).hexdigest() == CHAMPION_SHA
    sources = {f"smart_buildings/learning/{name}": (ROOT / "smart_buildings/learning" / name).read_text() for name in FILES}
    setup = f'''from pathlib import Path
import hashlib, json, os, subprocess, sys
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
COMP_DIR = Path("/kaggle/input/competitions/neurips-2026-smart-buildings")
assert (COMP_DIR/"smart_buildings/evaluate.py").is_file(), "Attach Smart Buildings Competition"
RUNTIME = Path("/kaggle/working/efficiency_runtime")
SOURCES = {sources!r}
CHAMPION = {champion!r}
assert hashlib.sha256(CHAMPION.encode()).hexdigest() == {CHAMPION_SHA!r}
for relative, source in SOURCES.items():
    path=RUNTIME/relative;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(source)
(RUNTIME/"smart_buildings/learning/__init__.py").write_text("")
(RUNTIME/"champion.json").write_text(CHAMPION)
'''
    entry = '''from pathlib import Path
import json, os, sys
COMP_DIR=Path(os.environ["EFFICIENCY_COMP_DIR"])
RUNTIME=Path(__file__).resolve().parent
sys.path.insert(0,str(COMP_DIR))
import smart_buildings
smart_buildings.__path__.insert(0,str(RUNTIME/"smart_buildings"))
from smart_buildings.learning.efficiency_experiment import run, candidates
from smart_buildings.learning.adaptive_plant_policy import AdaptivePlantConfig
from smart_buildings.learning.mlp_ablation import HOLDOUT_PAIRS

if __name__ == "__main__":
    params=json.loads((RUNTIME/"params.json").read_text())
    report=run(COMP_DIR,Path(params["output"]),tuple(map(tuple,params["panel"])),
               params["configs"],steps=params["steps"],workers=params["workers"])
    print(json.dumps(report,indent=2),flush=True)
'''
    setup += f'\n(RUNTIME/"run.py").write_text({entry!r})\n'
    run_code = '''# smoke checks plumbing only. full compares all four candidates on five train pairs,
# then freezes the selected candidate before running the development panel 7/8.
MODE = "smoke"  # "full" after smoke succeeds
WORKERS = 4
assert MODE in ("smoke", "full")
sys.path.insert(0,str(COMP_DIR))
import smart_buildings
smart_buildings.__path__.insert(0,str(RUNTIME/"smart_buildings"))
from smart_buildings.learning.efficiency_experiment import TRAIN_PANEL, candidates
from smart_buildings.learning.adaptive_plant_policy import AdaptivePlantConfig
from smart_buildings.learning.mlp_ablation import HOLDOUT_PAIRS
configs=candidates(AdaptivePlantConfig.from_json(RUNTIME/"champion.json"))
OUT=Path("/kaggle/working")/("efficiency-full" if MODE=="full" else "efficiency-smoke")

def execute(folder,panel,configurations,steps):
    params={"output":str(folder),"panel":panel,"configs":configurations,"steps":steps,"workers":WORKERS}
    (RUNTIME/"params.json").write_text(json.dumps(params))
    env=os.environ.copy();env["EFFICIENCY_COMP_DIR"]=str(COMP_DIR)
    subprocess.run([sys.executable,"-u",str(RUNTIME/"run.py")],env=env,check=True)
    return json.loads((folder/"report.json").read_text())

screen=execute(OUT/"screen",TRAIN_PANEL if MODE=="full" else TRAIN_PANEL[:1],configs,8640 if MODE=="full" else 288)
eligible=[k for k,v in screen["comparisons"].items() if v["passes_gate"]]
if MODE=="full" and eligible:
    selected=min(eligible,key=lambda k:screen["comparisons"][k]["mean_score"])
    # The chosen parameters enter the validation manifest before its first episode.
    report=execute(OUT/"validation",HOLDOUT_PAIRS,{k:configs[k] for k in ("champion",selected)},8640)
    if report["comparisons"][selected]["passes_gate"]:
        folder=OUT/"validation"
        bundle={"schema":"efficient-adaptive-submission-v1","selected":selected,"candidate":configs[selected],
                "source_sha256":EXPECTED_SOURCE_SHA,"champion_sha256":EXPECTED_CHAMPION_SHA,
                "validation_rows":json.loads((folder/"results.json").read_text()),
                "validation_manifest":json.loads((folder/"manifest.json").read_text())}
        validate_bundle(bundle)
        (OUT/"efficiency_submission.json").write_text(json.dumps(bundle,indent=2)+"\\n")
        print("VALIDATED BUNDLE",selected,report["comparisons"][selected])
    else:
        print("Candidate failed validation; no submission bundle exported.")
else:
    print("Smoke only or no train improvement gate passed; no submission bundle exported.")
'''
    notebook = _notebook([
        _md_cell("intro", "# 18 — Tối ưu controller theo score đủ 30 ngày\n\n"
                 "Input: **Smart Buildings Competition**. CPU/None, Internet Off. Không cần rollout, Ridge hoặc model MLP. "
                 "Champion đúng hash được nhúng sẵn. Chạy smoke rồi MODE=full trong session mới. "
                 "So bốn cấu hình trên 5 train pairs đủ 8.640 bước, chọn trên train, rồi đối chứng trên 10 pairs buildings7/8. "
                 "Các pair7/8 đã được xem trước đây: đây là development validation. Chỉ xuất bundle khi giảm mean>=5%, "
                 "thắng>=7/10, từng pair không thua quá10%, và mọi mean leave-one-out đều cải thiện. "
                 "Chưa có bảo đảm đạt Public0,01. Output có receipt từng episode để resume trong cùng môi trường/source."),
        _code_cell("setup", setup),
        _code_cell("bundle-gate", policy + "\n" + loader),
        _code_cell("experiment", run_code),
    ])
    server = '''BUNDLE_PATH = None
config=load_bundle(Path("/kaggle/input"),BUNDLE_PATH)
import sys
sys.path.append('/kaggle/input/competitions/neurips-2026-smart-buildings/kaggle_evaluation')
from kaggle_evaluation import smart_buildings_inference_server

class TransferPolicy(smart_buildings_inference_server.Policy):
    def __init__(self,building_meta_data,action_spec):
        super().__init__(building_meta_data,action_spec)
        self.controller=EfficientAdaptivePolicy(building_meta_data,action_spec,
                                                config=config["plant"],efficiency=config["efficiency"])
    def get_action(self,obs):
        return self.controller.get_action(obs)

smart_buildings_inference_server.SmartBuildingsInferenceServer(TransferPolicy).run(
    competition_data_folder='/kaggle/input/competitions/neurips-2026-smart-buildings/')
'''
    submission = _notebook([
        _md_cell("intro", "# 19 — Nộp efficiency controller đã qua đối chứng\n\n"
                 "Input: Competition + Output notebook18 hoặc20 đã qua gate, có **efficiency_submission.json**. CPU/None, Internet Off. "
                 "Không có fallback sang tham số mặc định. Notebook từ chối bundle smoke, thiếu kết quả hoặc không đạt gate. "
                 "Chỉ có điểm Public mới sau khi Kaggle chấm submission."),
        _code_cell("policy", policy + "\n" + loader),
        _code_cell("server", server),
    ])
    return notebook, submission


def main():
    for name, notebook in zip(("18_optimize_efficiency.ipynb", "19_submit_efficiency.ipynb"), build()):
        path=ROOT/"notebooks"/"thermal_control"/name
        path.write_text(json.dumps(notebook,indent=1,ensure_ascii=False)+"\n")
        print(path)


if __name__ == "__main__":
    main()
