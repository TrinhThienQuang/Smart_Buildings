#!/usr/bin/env python3
"""Build a standalone Kaggle notebook for frozen MLP v2 factorial validation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from build_mlp_notebooks import ROOT, ZONE_MLP_SRC, _code_cell, _md_cell, _notebook


def build_notebook():
    # Reuse exactly the inference implementation used by submission notebook 06.
    inference = ZONE_MLP_SRC.split("def train_mlp_torch(", 1)[0]
    inference += ZONE_MLP_SRC[ZONE_MLP_SRC.index("_UPGRADED_TEACHER_CLS"):]
    runner = (ROOT / "smart_buildings/learning/mlp_ablation.py").read_text(encoding="utf-8")
    setup = '''import os
from pathlib import Path
import sys

# Simulation and NumPy inference run on CPU; GPU is unnecessary here.
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["MPLBACKEND"] = "Agg"

COMP_DIR = Path("/kaggle/input/competitions/neurips-2026-smart-buildings")
INPUT_ROOT = Path("/kaggle/input")
MODEL_PATH = None  # Auto-find the exact v4 model using SHA-256.
MODE = "full"  # "smoke": 288 steps x 2 scenarios; "full": 8640 x 10.
SEED = 42
WORK_ROOT = Path("/kaggle/working")
OUTPUT_DIR = WORK_ROOT / ("mlp-v2-ablation-10" if MODE == "full" else "mlp-v2-ablation-smoke")

assert MODE in {"smoke", "full"}
assert (COMP_DIR / "smart_buildings/evaluate.py").is_file(), "Add competition Input first"
sys.path.insert(0, str(COMP_DIR))
'''
    embedded = (
        "# Embedded sources: no GitHub download, pip install, or retraining required.\n"
        f"POLICY_SOURCE = {inference!r}\n"
        f"RUNNER_SOURCE = {runner!r}\n"
        f"POLICY_SOURCE_SHA256 = {hashlib.sha256(inference.encode()).hexdigest()!r}\n"
        "RUNTIME_DIR = WORK_ROOT / 'mlp_ablation_runtime'\n"
        "RUNTIME_DIR.mkdir(parents=True, exist_ok=True)\n"
        "(RUNTIME_DIR / 'zone_mlp_runtime.py').write_text(POLICY_SOURCE, encoding='utf-8')\n"
        "(RUNTIME_DIR / 'mlp_validation_runtime.py').write_text(RUNNER_SOURCE, encoding='utf-8')\n"
        "sys.path.insert(0, str(RUNTIME_DIR))\n"
        "import zone_mlp_runtime as mlp\n"
        "import mlp_validation_runtime as validation\n"
    )
    preflight = '''from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy
from smart_buildings import evaluate as sb_evaluate
assert Path(sb_evaluate.__file__).resolve() == (COMP_DIR / "smart_buildings/evaluate.py").resolve(), "Restart session: wrong simulator source imported"

model_path = validation.find_frozen_model(INPUT_ROOT, explicit=MODEL_PATH)
model = mlp.MLPNumpyModel.load(model_path)
assert model.feature_version == "zone-v2"
policies = validation.build_policy_classes(
    model_path, mlp.LearnedZoneMLPPolicy, mlp._get_upgraded_teacher_class(), PIDWaterResetPolicy
)
pairs = validation.HOLDOUT_PAIRS if MODE == "full" else (
    validation.HOLDOUT_PAIRS[2], validation.HOLDOUT_PAIRS[8]
)
steps = 8640 if MODE == "full" else 288
print("Frozen model:", model_path)
print("SHA-256:", validation.sha256_file(model_path))
print(f"Mode={MODE} | {len(pairs)} scenarios x 4 controllers x {steps} steps")
print("No model/scaler fitting on buildings 7 or 8.")
'''
    run = '''report = validation.run_ablation(
    COMP_DIR, model_path, OUTPUT_DIR, policies,
    policy_source_sha256=POLICY_SOURCE_SHA256,
    steps=steps, pairs=pairs, seed=SEED,
)
'''
    display = '''import json
import pandas as pd
from IPython.display import display, FileLink

comparison = pd.read_csv(OUTPUT_DIR / "paired_comparison.csv")
display(comparison)
print("Status:", report["status"])
if report["status"] == "complete_holdout_10":
    means = pd.Series(report["mean_score"], name="mean_score").sort_values()
    display(means.to_frame())
    print("Negative paired effects mean improvement; inspect each climate before selecting a policy.")
else:
    print("SMOKE / SUBSET ONLY — these scores cannot support claims about full holdout performance.")
for name in ("manifest.json", "ablation_report.json", "per_scenario.csv", "paired_comparison.csv"):
    display(FileLink(str(OUTPUT_DIR / name)))
'''
    return _notebook([
        _md_cell("intro", "# 07 — Kiểm chứng MLP v2: 10 kịch bản × 4 controller\n\n"
                 "Gắn **Smart Buildings Competition** và **Output exp-quang-mlp Version 4**. "
                 "Chọn **Accelerator: None**, **Internet: Off**. Không cần rollout dataset.\n\n"
                 "Giữ nguyên trọng số v2. So sánh PID gốc, PID nâng cấp, MLP với Plant gốc, MLP với Plant nâng cấp. "
                 "Chỉ số là trung bình `abs(total_reward / actual_steps)` theo kịch bản; thấp hơn tốt hơn. "
                 "Chạy `MODE='smoke'` trước để kiểm tra, sau đó `MODE='full'` trong phiên mới. "
                 "Một ngày smoke có thể không có người; chỉ dùng kiểm tra pipeline.\n\n"
                 "Full gồm 40 episode CPU, dự trù vài giờ. Mỗi episode hoàn tất có receipt để tiếp tục "
                 "trong cùng thư mục output; không có receipt thì chạy lại episode đó. "
                 "Sau khi Kaggle xóa session, cần khôi phục **toàn bộ thư mục kết quả** từ output đã lưu "
                 "vào đúng OUTPUT_DIR mới tiếp tục được. Chỉ gắn output làm Input chưa tự khôi phục cache."),
        _code_cell("parameters", setup),
        _code_cell("embedded-runtime", embedded),
        _code_cell("preflight", preflight),
        _md_cell("protocol", "## Giao thức\n\n"
                 "Model được khóa theo SHA-256 từ v4. Manifest giữ hash source simulator, code policy, runner, "
                 "scenario và weather, cùng phiên bản môi trường và seed. Không thay đổi seed trong Gin. "
                 "Mỗi episode tạo controller và bộ đệm lịch sử mới; mọi controller dùng cùng scenario. "
                 "Không chấp nhận episode thiếu bước hoặc MLP fallback.\n\n"
                 "Plant nâng cấp là **gói** sensor band + worst zone + pump fix, chưa tách riêng từng yếu tố. "
                 "Thí nghiệm này không so sánh riêng zone-v1 với zone-v2. Buildings 7/8 là validation "
                 "phục vụ chọn model, không phải test cuối độc lập."),
        _code_cell("run-validation", run),
        _code_cell("read-results", display),
        _md_cell("interpretation", "## Đọc kết quả\n\n"
                 "Chỉ nhận kết quả đầy đủ khi `status='complete_holdout_10'`. "
                 "`mlp_effect_upgraded_plant = mlp_upgraded - pid_upgraded`: âm là MLP cải thiện "
                 "khi giữ cùng Plant. `plant_effect_with_pid` đo gói nâng cấp với PID. "
                 "Xem cả 10 hàng và CSV thành phần reward, không kết luận tiết kiệm năng lượng chỉ từ tổng điểm. "
                 "Giữ kết quả bất lợi để phân tích trong report.\n\n"
                 "Save Version → Save & Run All để lưu CSV, manifest, biểu đồ, timeseries và report. "
                 "Đây là notebook validation; không dùng Submit to Competition. "
                 "Điểm public 0.06927 thuộc submission v2 đã có, không phải điểm sinh bởi notebook này."),
    ])


def build_browser_cell(notebook):
    """Same code as notebook 07, for pasting through the Kaggle editor UI."""
    parts = [
        "# MLP v2 validation: Inputs = competition + output exp-quang-mlp v4.\n"
        "# MODE=smoke checks the pipeline; MODE=full runs all 40 episodes.\n"
    ]
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            if cell["id"] == "parameters":
                source = source.replace('MODE = "full"', 'MODE = "smoke"')
            parts.append("# ---- " + cell["id"] + " ----\n" + source)
    return "\n\n".join(parts)


if __name__ == "__main__":
    notebook = build_notebook()
    destination = ROOT / "notebooks/mlp/07_validate_mlp_ablation.ipynb"
    destination.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (ROOT / "notebooks/mlp/07_validation_browser_cell.py").write_text(build_browser_cell(notebook), encoding="utf-8")
    print(destination)
