#!/usr/bin/env python3
"""Generate standalone Kaggle training/validation for Ridge-anchored MLP."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from build_mlp_notebooks import ROOT, _code_cell, _md_cell, _notebook
from build_submission_policy import build_submission_policy_source, DEFAULT_RIDGE_V1_SHA256


def runtime_sources(training):
    # Validation must use the competition's baselines package. A bundled
    # __init__.py would otherwise shadow its namespace package (all_off, etc.).
    files = ["learning/zone_baseline.py", "learning/zone_mlp.py", "learning/anchored_mlp.py"]
    if training:
        files += ["baselines/pid.py", "baselines/pid_plus.py"]
    files += (["learning/rollout_dataset.py", "learning/train_anchored_mlp.py"] if training
              else ["learning/mlp_ablation.py", "learning/anchored_validation.py"])
    sources = {}
    for name in files:
        text = (ROOT / "smart_buildings" / name).read_text()
        if name == "learning/zone_mlp.py" and not training:
            text = text.split("def train_mlp_torch(", 1)[0] + text[text.index("_UPGRADED_TEACHER_CLS"):]
        sources["smart_buildings/" + name] = text
    return sources


def embedded_setup(training):
    sources = runtime_sources(training)
    hashes = {k: hashlib.sha256(v.encode()).hexdigest() for k, v in sources.items()}
    initializers = ["smart_buildings/__init__.py", "smart_buildings/learning/__init__.py"]
    if training:
        initializers.append("smart_buildings/baselines/__init__.py")
    return '''from pathlib import Path
import os
import sys
import json
import hashlib

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["MPLBACKEND"] = "Agg"
INPUT_ROOT = Path("/kaggle/input")
WORK_ROOT = Path("/kaggle/working")
''' + f"SOURCES = {sources!r}\nSOURCE_HASHES = {hashes!r}\nINITIALIZERS = {initializers!r}\n" + ('RUNTIME_DIR = WORK_ROOT / "anchored_mlp_training_runtime"\n' if training else 'RUNTIME_DIR = WORK_ROOT / "anchored_mlp_validation_runtime"\n') + '''
for relative, source in SOURCES.items():
    path = RUNTIME_DIR / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
for relative in INITIALIZERS:
    (RUNTIME_DIR / relative).write_text("")
POLICY_SOURCE_SHA256 = hashlib.sha256(json.dumps(SOURCE_HASHES, sort_keys=True).encode()).hexdigest()
''' + ('''sys.path.insert(0, str(RUNTIME_DIR))
''' if training else '''COMP_DIR = INPUT_ROOT / "competitions/neurips-2026-smart-buildings"
assert (COMP_DIR / "smart_buildings/evaluate.py").is_file(), "Attach Smart Buildings Competition"
sys.path.insert(0, str(COMP_DIR))
import smart_buildings
assert Path(smart_buildings.__file__).resolve() == (COMP_DIR / "smart_buildings/__init__.py").resolve(), "Restart session: wrong simulator imported"
smart_buildings.__path__.append(str(RUNTIME_DIR / "smart_buildings"))
''')


def build_train():
    return _notebook([
        _md_cell("intro", "# 09 — Train MLP hiệu chỉnh Ridge\n\n"
                 "**Input:** output `exp-quang-collect-rollouts` (đủ 20 episode) và output "
                 "`Ridge v2 - 20 scenerios` chứa đúng model Ridge của submission V5. "
                 "Hash Ridge bắt buộc `ed7584e04ac015b4e4ed8192cecd0cffa38dc1010821c51253e3ca5693b0a458`. "
                 "Không dùng bản refit mới. GPU T4 hoặc CPU đều được; PyTorch có sẵn trong Kaggle. Internet Off.\n\n"
                 "Ridge giữ nguyên. MLP 64 hidden / 1 residual block, khởi tạo output bằng 0, "
                 "regularize output và giới hạn hiệu chỉnh ở 0.15 action chuẩn hóa. Alpha=0 giữ nguyên Ridge; "
                 "alpha được kiểm chứng trong notebook10. Các target vẫn là hành động PID, không phải tối ưu reward trực tiếp. "
                 "Đây là giả thuyết cải tiến cần đo, chưa phải model đạt Public <0.05."),
        _code_cell("runtime", embedded_setup(True)),
        _code_cell("train", '''from smart_buildings.learning.train_anchored_mlp import train

EXPERIMENT_ID = "ridge-anchored-mlp-v1"
DATASET_INPUT = None  # Auto-detect exactly one rollout collection.
EPOCHS = 12
SEED = 42
OUTPUT_DIR = WORK_ROOT / EXPERIMENT_ID
report = train(INPUT_ROOT, OUTPUT_DIR, dataset_input=DATASET_INPUT, epochs=EPOCHS, seed=SEED)
(OUTPUT_DIR / "code_provenance.json").write_text(json.dumps(SOURCE_HASHES, indent=2) + "\\n")
print("Ready for notebook10:", OUTPUT_DIR)
'''),
        _md_cell("interpretation", "## Đầu ra và bước tiếp\n\n"
                 "Output có `zone_ridge.npz`, `zone_mlp_residual.npz`, `anchor_config.json`, "
                 "`training_report.json`, `code_provenance.json`. Model và scaler chỉ fit trên phần train, "
                 "bỏ 288 bước trước mốc 80/20; không refit và không dùng buildings7/8 để train. "
                 "Mỗi timestep lấy tối đa 16 zone ngẫu nhiên để hạn chế bộ nhớ. Checkpoint chọn theo MAE target hiệu chỉnh, "
                 "chưa phải điểm simulator. Ridge frozen đã học các building train nên split này chỉ đo bắt chước theo thời gian.\n\n"
                 "Save Version → Save & Run All. Khi Succeeded, gắn output vào notebook10. "
                 "Không Submit notebook09; không so MAE của nó với Public score."),
    ])


def reference_source():
    source = build_submission_policy_source()
    return (source.replace(DEFAULT_RIDGE_V1_SHA256,
                           "ed7584e04ac015b4e4ed8192cecd0cffa38dc1010821c51253e3ca5693b0a458")
            .replace("USE_SENSOR_BAND = False", "USE_SENSOR_BAND = True")
            .replace("USE_WORST_ZONE = False", "USE_WORST_ZONE = True"))


def build_validation():
    reference = reference_source()
    run = '''from smart_buildings.learning.anchored_mlp import find_bundle
from smart_buildings.learning import anchored_validation as validation
from smart_buildings.learning.mlp_ablation import HOLDOUT_PAIRS

MODE = "smoke"  # Change to "full" only after smoke succeeds.
assert MODE in {"smoke", "full"}
bundle = find_bundle(INPUT_ROOT)
steps = 8640 if MODE == "full" else 288
pairs = HOLDOUT_PAIRS if MODE == "full" else (HOLDOUT_PAIRS[2], HOLDOUT_PAIRS[8])
OUTPUT_DIR = WORK_ROOT / ("anchored-mlp-full" if MODE == "full" else "anchored-mlp-smoke")
print("Bundle:", bundle)
print(f"Mode={MODE}; {len(pairs)} scenarios x 5 controllers x {steps} steps")
report = validation.run(COMP_DIR, bundle, OUTPUT_DIR, policy_source_sha256=POLICY_SOURCE_SHA256,
                        steps=steps, pairs=pairs, reference_cls=reference.StandaloneRidgePolicy)
print(json.dumps(report, indent=2))
'''
    return _notebook([
        _md_cell("intro", "# 10 — Đối chứng Ridge và MLP hiệu chỉnh\n\n"
                 "**Input:** Smart Buildings Competition + output notebook09. CPU (None), Internet Off. "
                 "Không cần rollout hoặc output MLP cũ. Đây là notebook đánh giá, không dùng Submit.\n\n"
                 "Năm controller: Ridge tham chiếu; cùng Ridge + MLP alpha0.25/0.50/1.00; Ridge + pump fix. "
                 "Cả ba MLP dùng cùng model/Plant sensor band + worst zone, không pump fix. "
                 "Đối chứng Ridge được kiểm tra bằng nhau từng action với implementation standalone của submission V5. "
                 "Hash trọng số Ridge khóa theo model V5. Không train hoặc fit scaler trong notebook này."),
        _code_cell("runtime", embedded_setup(False)),
        _code_cell("reference", f"REFERENCE_SOURCE = {reference!r}\n" + '''import types
reference = types.ModuleType("trusted_ridge_reference")
exec(compile(REFERENCE_SOURCE, "trusted_ridge_reference.py", "exec"), reference.__dict__)
POLICY_SOURCE_SHA256 = hashlib.sha256((POLICY_SOURCE_SHA256 + REFERENCE_SOURCE).encode()).hexdigest()
'''),
        _code_cell("evaluate", run),
        _md_cell("read-results", "## Cách đọc kết quả\n\n"
                 "Smoke: 2 kịch bản × 5 controller × 288 bước, chỉ kiểm tra pipeline. "
                 "Sau smoke thành công, đổi MODE sang full, Save & Run All. Full có 50 episode đủ 8.640 bước, "
                 "dự trù khoảng 6–8 giờ CPU dựa trên runtime thí nghiệm trước, có thể khác theo máy Kaggle. "
                 "Mỗi episode có receipt; chỉ tiếp tục cache khi toàn bộ manifest khớp.\n\n"
                 "Chỉ đọc kết luận khi status `complete_holdout_10`. Các file chính: `ablation_report.json`, "
                 "`per_scenario.csv`, `paired_comparison.csv`, `manifest.json`. Cổng đánh giá khai báo trước: "
                 "mean giảm ít nhất 5%, thắng ít nhất7/10, không kịch bản nào xấu hơn quá10%, "
                 "và bỏ bất kỳ một kịch bản nào vẫn cải thiện trung bình. Nếu không đạt, giữ Ridge, "
                 "không nộp MLP chỉ vì action MAE thấp. Đây là tiêu chí phát triển, không bảo đảm Public <0.05. "
                 "Buildings7/8 đã dùng chọn cấu hình nên không phải test cuối độc lập.\n\n"
                 "Không cần ghi thao tác UI vào nhật ký. Chỉ ghi cấu hình, kết quả và diễn giải khi đã có số liệu."),
    ])


if __name__ == "__main__":
    for name, notebook in (("09_train_anchored_mlp", build_train()),
                           ("10_validate_anchored_mlp", build_validation())):
        path = ROOT / "notebooks" / "mlp" / (name + ".ipynb")
        path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n")
        print(path)
