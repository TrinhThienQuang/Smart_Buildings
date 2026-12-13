#!/usr/bin/env python3
"""Build notebook13: confirm a frozen notebook11 artifact; never tune or submit."""
from __future__ import annotations

import json

from build_anchored_notebooks import reference_source
from build_mlp_notebooks import ROOT, _code_cell, _md_cell, _notebook


def build_notebook():
    sources = {"smart_buildings/learning/" + name: (ROOT / "smart_buildings/learning" / name).read_text()
               for name in ("mlp_ablation.py", "adaptive_audit.py")}
    setup = '''from pathlib import Path
import os
import sys

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["MPLBACKEND"] = "Agg"
INPUT_ROOT = Path("/kaggle/input")
WORK_ROOT = Path("/kaggle/working")
COMP_DIR = INPUT_ROOT / "competitions/neurips-2026-smart-buildings"
RUNTIME_DIR = WORK_ROOT / "adaptive_audit_runtime"
''' + f"SOURCES = {sources!r}\nREFERENCE_SOURCE = {reference_source()!r}\n" + '''for relative, source in SOURCES.items():
    path = RUNTIME_DIR / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
for relative in ("smart_buildings/__init__.py", "smart_buildings/learning/__init__.py"):
    (RUNTIME_DIR / relative).write_text("")
assert (COMP_DIR / "smart_buildings/evaluate.py").is_file(), "Attach competition Input"
sys.path.insert(0, str(COMP_DIR))
import smart_buildings
assert Path(smart_buildings.__file__).resolve() == (COMP_DIR / "smart_buildings/__init__.py").resolve(), "Use a fresh session"
smart_buildings.__path__.append(str(RUNTIME_DIR / "smart_buildings"))
'''
    parameters = '''from smart_buildings.learning import adaptive_audit as audit

MODE = "smoke"  # Then "generalization" first; "ablation" is a separate saved run.
CONFIG_PATH = None  # Auto-find one adaptive-opt-full/best_config.json from notebook11.
artifact = audit.load_artifact(INPUT_ROOT, REFERENCE_SOURCE, explicit_config=CONFIG_PATH)
pairs, policies, steps = audit.plan(artifact, MODE)
OUTPUT_DIR = WORK_ROOT / ("adaptive-audit-" + MODE)
print("Frozen config SHA-256:", artifact["config_sha256"])
print("Frozen policy SHA-256:", artifact["source_sha256"])
print("Previously measured validation mean:", artifact["prior_validation_mean"])
print(f"Mode={MODE}; {len(pairs)} scenarios x {len(policies)} controllers x {steps} steps")
print("No optimization, retraining, or submission in notebook13.")
print("Generalization pairs are excluded from notebook11's optimization panel; they are not new buildings.")
'''
    return _notebook([
        _md_cell("intro", "# 13 — Kiểm chứng adaptive: cấu hình cố định và ablation\n\n"
                 "**Input:** Smart Buildings Competition + **toàn bộ Output phiên notebook11 đã dùng cho bản12 đạt0.02128**. "
                 "CPU (Accelerator None), Internet Off. Không cần rollout, MLP hoặc Ridge.\n\n"
                 "Dùng đúng version Output, giữ bản12 hiện có. Không chạy lại tối ưu11 chỉ để tạo Input. "
                 "Notebook này nạp policy/config từ Output11, đối chiếu với manifest validation cũ và lưu bản sao có hash. "
                 "Nó không thay policy champion bằng code mới trong repo, không train lại và không submit."),
        _code_cell("runtime", setup),
        _code_cell("parameters", parameters),
        _code_cell("run", '''report = audit.run(COMP_DIR, artifact, OUTPUT_DIR, mode=MODE)
'''),
        _md_cell("usage", "## Thứ tự chạy\n\n"
                 "1. MODE=smoke: kiểm tra2 kịch bản ×4 controller ×288 bước; không kết luận chất lượng.\n"
                 "2. Đổi MODE=generalization rồi Save & Run All: cấu hình cố định so với adaptive mặc định trên các cặp "
                 "không thuộc panel tối ưu11. Với panel8 cặp hiện tại, có12 cặp ×2 controller ×8640 bước; "
                 "ước tính3–4 giờ CPU, tùy tốc độ máy. Không tuning trên panel này.\n"
                 "3. Lần chạy riêng MODE=ablation:10 kịch bản ×4 controller ×8640 bước, ước tính5–7 giờ CPU. "
                 "Các controller: bản tối ưu cố định; không dùng lookahead; bỏ EMA/slew; dùng áp suất quạt ghép với effort cả khi sưởi. "
                 "Chỉ khởi động một saved run tại một thời điểm.\n\n"
                 "Output: audit_report.json, per_scenario.csv, paired_comparison.csv, manifest.json và frozen_artifact/. "
                 "Receipt cho phép tiếp tục trong cùng thư mục khi mọi hash khớp; gắn output làm Input không tự khôi phục cache. "
                 "Giá trị variant_minus_frozen dương nghĩa là loại cơ chế đó làm điểm kém đi. "
                 "Đây là ablation tại cùng tham số, chưa re-optimize từng phiên bản; các hiệu ứng tương tác nên không cộng lại.\n\n"
                 "Generalization xác nhận trên cặp chưa dùng ở optimizer này, **không phải building mới hoặc hidden test độc lập**. "
                 "Điểm local không thay thế Public0.02128. Bản thắng là adaptive control với tối ưu tham số theo reward, "
                 "không ghi là MLP tạo ra mức điểm này. Không cần ghi thao tác UI vào nhật ký."),
    ])


if __name__ == "__main__":
    path = ROOT / "notebooks/thermal_control/13_audit_frozen_adaptive.ipynb"
    path.write_text(json.dumps(build_notebook(), indent=1, ensure_ascii=False) + "\n")
    print(path)
