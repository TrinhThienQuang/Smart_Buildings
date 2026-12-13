#!/usr/bin/env python3
"""Build notebook20: budgeted full-horizon parameter search after failed lead tests."""
from __future__ import annotations
import json
from pathlib import Path

from build_mlp_notebooks import ROOT, _code_cell, _md_cell, _notebook
import build_efficiency_notebooks as efficiency_builder


def build():
    notebook18, _ = efficiency_builder.build()
    setup = "".join(next(c for c in notebook18["cells"] if c["id"] == "setup")["source"])
    setup = setup.replace('/kaggle/working/efficiency_runtime', '/kaggle/working/reward_search_runtime')
    source = (ROOT / "smart_buildings/learning/full_reward_search.py").read_text()
    setup += f'''\nSEARCH_SOURCE = {source!r}
(RUNTIME/"smart_buildings/learning/full_reward_search.py").write_text(SEARCH_SOURCE)
'''
    entry = '''from pathlib import Path
import json,os,sys
COMP_DIR=Path(os.environ["EFFICIENCY_COMP_DIR"])
RUNTIME=Path(__file__).resolve().parent
sys.path.insert(0,str(COMP_DIR))
import smart_buildings
smart_buildings.__path__.insert(0,str(RUNTIME/"smart_buildings"))
from smart_buildings.learning.full_reward_search import run_search
from smart_buildings.learning.adaptive_plant_policy import AdaptivePlantConfig
if __name__ == "__main__":
    params=json.loads((RUNTIME/"search_params.json").read_text())
    report=run_search(COMP_DIR,Path(params["output"]),AdaptivePlantConfig.from_json(RUNTIME/"champion.json"),
                      evidence_root=params["evidence_root"],mode=params["mode"],trials=params["trials"],
                      workers=params["workers"])
    print(json.dumps(report,indent=2),flush=True)
'''
    setup += f'\n(RUNTIME/"run_search.py").write_text({entry!r})\n'
    gate = "".join(next(c for c in notebook18["cells"] if c["id"] == "bundle-gate")["source"])
    parameters = '''# Settings for the new search. Keep all evaluated episodes at 8640 in full mode.
MODE = "smoke"  # Use "full" in a fresh session after smoke succeeds.
N_TRIALS = 8
WORKERS = 4
EVIDENCE_ROOT = None  # Folder containing efficiency-full/ from notebook18; auto-find exactly one.
assert MODE in ("smoke","full")

sys.path.insert(0,str(COMP_DIR))
import smart_buildings
smart_buildings.__path__.insert(0,str(RUNTIME/"smart_buildings"))
from smart_buildings.learning.full_reward_search import find_evidence
from smart_buildings.learning.mlp_ablation import HOLDOUT_PAIRS
evidence=find_evidence(Path("/kaggle/input"),EVIDENCE_ROOT)
OUT=Path("/kaggle/working")/("reward-search-full" if MODE=="full" else "reward-search-smoke")
params={"output":str(OUT),"evidence_root":str(evidence),"mode":MODE,"trials":N_TRIALS,"workers":WORKERS}
(RUNTIME/"search_params.json").write_text(json.dumps(params))
env=os.environ.copy();env["EFFICIENCY_COMP_DIR"]=str(COMP_DIR)
subprocess.run([sys.executable,"-u",str(RUNTIME/"run_search.py")],env=env,check=True)
search=json.loads((OUT/"search_report.json").read_text())
print(json.dumps(search,indent=2))
'''
    validation = '''# Selection is frozen on train5 before any development10 episode is requested.
if MODE=="full" and search["selected"] is not None:
    chosen=json.loads((OUT/"chosen_candidate.json").read_text())
    selected=chosen["selected"]
    assert selected==search["selected"]
    configs={"champion":{"plant":EXPECTED_CHAMPION_CONFIG,"efficiency":None},selected:chosen["candidate"]}
    folder=OUT/"validation"
    params={"output":str(folder),"panel":HOLDOUT_PAIRS,"configs":configs,"steps":8640,"workers":WORKERS}
    (RUNTIME/"params.json").write_text(json.dumps(params))
    subprocess.run([sys.executable,"-u",str(RUNTIME/"run.py")],env=env,check=True)
    report=json.loads((folder/"report.json").read_text())
    if report["comparisons"][selected]["passes_gate"]:
        bundle={"schema":"efficient-adaptive-submission-v1","selected":selected,"candidate":chosen["candidate"],
                "source_sha256":EXPECTED_SOURCE_SHA,"champion_sha256":EXPECTED_CHAMPION_SHA,
                "validation_rows":json.loads((folder/"results.json").read_text()),
                "validation_manifest":json.loads((folder/"manifest.json").read_text())}
        validate_bundle(bundle)
        (OUT/"efficiency_submission.json").write_text(json.dumps(bundle,indent=2)+"\\n")
        print("VALIDATED BUNDLE:",selected,report["comparisons"][selected])
    else:
        print("Candidate failed development10. No bundle exported. Keep existing Public0.02122.")
else:
    print("Smoke only or no train5 gate passed. No development10 or submission bundle.")
'''
    return _notebook([
        _md_cell("intro", "# 20 — Tìm tham số theo reward đủ30 ngày, bỏ temperature lead\n\n"
                 "**Input:** Competition + toàn bộ Output `exp_quang_optimize` V1/run378309374 (notebook18). "
                 "**CPU/None, Internet Off, session mới.** Không cần Output MLP hoặc rollout.\n\n"
                 "Tám cấu hình tham số mới, tất cả giữ pressure reset và lead=0. Tìm trên sáu biến: comfort margin, "
                 "preheat, cooling gain, integral gain, reheat scale và water-effort weight. "
                 "Mọi episode full đủ8640 bước; giảm chi phí bằng cách sàng lọc trên2 train pairs, "
                 "rồi đo3 ứng viên tốt nhất trên đủ5 train pairs. "
                 "Chỉ sau train gate mới cố định candidate và so với champion trên development10. "
                 "Gate vẫn mean giảm≥5%, thắng≥70%, không pair nào thua>10%, và mọi leave-one-out mean đều cải thiện.\n\n"
                 "Tái dùng10 episode champion/pressure của notebook18 khi source,config,Python,package và simulator khớp. "
                 "Nếu môi trường khác thì tính lại, không trộn cache. Với8 trials và cache khớp, tối đa25 episode train mới; "
                 "nếu đạt gate, thêm20 validation. Lượt Kaggle trước mất2h09m cho20 episode; dự trù vài giờ cho vòng này, "
                 "không cam kết runtime hoặc Public0,01. Panel7/8 đã dùng trước đây nên là development validation.\n\n"
                 "Chạy smoke, rồi đổi MODE=full trong session mới và Save & Run All. "
                 "Nếu có `reward-search-full/efficiency_submission.json`, dùng notebook19 với Output notebook20. "
                 "Không có bundle thì chưa nộp."),
        _code_cell("setup", setup),
        _code_cell("policy-and-gate", gate),
        _code_cell("search", parameters),
        _code_cell("frozen-validation", validation),
    ])


if __name__ == "__main__":
    path=ROOT/"notebooks/thermal_control/20_search_full_reward.ipynb"
    path.write_text(json.dumps(build(),indent=1,ensure_ascii=False)+"\n")
    print(path)
