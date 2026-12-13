#!/usr/bin/env python3
"""Generate Kaggle direct-reward optimization/validation (11) and submission (12) notebooks."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from build_anchored_notebooks import reference_source
from build_mlp_notebooks import ROOT, _code_cell, _md_cell, _notebook

RUNTIME_FILES = (
    "learning/mlp_ablation.py",
    "learning/adaptive_plant_policy.py",
    "learning/direct_reward_optimizer.py",
    "learning/adaptive_validation.py",
)


def _embedded_runtime() -> tuple[str, dict[str, str]]:
    sources = {
        f"smart_buildings/{rel}": (ROOT / "smart_buildings" / rel).read_text(encoding="utf-8")
        for rel in RUNTIME_FILES
    }
    hashes = {k: hashlib.sha256(v.encode()).hexdigest() for k, v in sources.items()}
    initializers = ("smart_buildings/__init__.py", "smart_buildings/learning/__init__.py")
    code = f"""from pathlib import Path
import hashlib
import json
import os
import sys

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["MPLBACKEND"] = "Agg"

INPUT_ROOT = Path("/kaggle/input")
WORK_ROOT = Path("/kaggle/working")
RUNTIME_DIR = WORK_ROOT / "adaptive_plant_runtime"
SOURCES = {sources!r}
SOURCE_HASHES = {hashes!r}
INITIALIZERS = {initializers!r}

for relative, source in SOURCES.items():
    path = RUNTIME_DIR / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
for relative in INITIALIZERS:
    (RUNTIME_DIR / relative).write_text("", encoding="utf-8")

POLICY_SOURCE_SHA256 = hashlib.sha256(json.dumps(SOURCE_HASHES, sort_keys=True).encode()).hexdigest()
COMP_DIR = INPUT_ROOT / "competitions/neurips-2026-smart-buildings"
assert (COMP_DIR / "smart_buildings/evaluate.py").is_file(), "Attach Smart Buildings Competition"
sys.path.insert(0, str(COMP_DIR))
import smart_buildings
assert Path(smart_buildings.__file__).resolve() == (COMP_DIR / "smart_buildings/__init__.py").resolve(), "Restart session: wrong simulator imported"
smart_buildings.__path__.append(str(RUNTIME_DIR / "smart_buildings"))
"""
    return code, hashes


def build_optimize_and_validate() -> dict:
    runtime_code, _ = _embedded_runtime()
    ref_src = reference_source()
    ref_cell = f"""import types
REFERENCE_SOURCE = {ref_src!r}
reference = types.ModuleType("trusted_ridge_reference")
exec(compile(REFERENCE_SOURCE, "trusted_ridge_reference.py", "exec"), reference.__dict__)
POLICY_SOURCE_SHA256 = hashlib.sha256((POLICY_SOURCE_SHA256 + REFERENCE_SOURCE).encode()).hexdigest()
"""

    run_code = """from smart_buildings.learning.adaptive_plant_policy import AdaptivePlantConfig
from smart_buildings.learning.direct_reward_optimizer import DEFAULT_TRAIN_PANEL, optimize_direct_reward
from smart_buildings.learning import adaptive_validation as validation
from smart_buildings.learning.mlp_ablation import HOLDOUT_PAIRS

MODE = "smoke"  # Change to "full" after smoke succeeds.
assert MODE in {"smoke", "full"}

OPT_DIR = WORK_ROOT / ("adaptive-opt-full" if MODE == "full" else "adaptive-opt-smoke")
VAL_DIR = WORK_ROOT / ("adaptive-val-full" if MODE == "full" else "adaptive-val-smoke")

if MODE == "full":
    opt_summary = optimize_direct_reward(
        COMP_DIR,
        OPT_DIR,
        train_panel=DEFAULT_TRAIN_PANEL,
        fast_steps=864,
        confirm_steps=2880,
        n_iterations=8,
        pop_size=4,
        seed=42,
        workers=4,
    )
    pairs = HOLDOUT_PAIRS
    val_steps = 8640
else:
    opt_summary = optimize_direct_reward(
        COMP_DIR,
        OPT_DIR,
        train_panel=DEFAULT_TRAIN_PANEL[:2],
        fast_steps=288,
        confirm_steps=288,
        n_iterations=2,
        pop_size=2,
        seed=42,
        workers=2,
    )
    pairs = (HOLDOUT_PAIRS[7], HOLDOUT_PAIRS[8])  # building_train_8/fairbanks_8 & phoenix_4
    val_steps = 288

print("Optimization chosen mean_score (confirm):", opt_summary["confirm_results"])
best_cfg_path = OPT_DIR / "best_config.json"
ridge_path = validation.find_optional_v5_ridge(INPUT_ROOT)
print("Optional V5 ridge_reference found:", ridge_path)

report = validation.run(
    COMP_DIR,
    best_cfg_path,
    VAL_DIR,
    policy_source_sha256=POLICY_SOURCE_SHA256,
    steps=val_steps,
    pairs=pairs,
    ridge_path=ridge_path,
    reference_cls=reference.StandaloneRidgePolicy if ridge_path is not None else None,
)
print(json.dumps(report, indent=2))
"""

    return _notebook([
        _md_cell(
            "intro",
            "# 11 — Tối ưu trực tiếp Reward (Plant + Zone) & Đối chứng 10 kịch bản\n\n"
            "- **Input bắt buộc:** `Smart Buildings Competition`.\n"
            "- **Input tùy chọn:** dataset/output chứa `zone_ridge.npz` hash V5 (`ed7584e0...`) để tự động chạy đối chứng `ridge_reference`.\n"
            "- **Cấu hình:** `Accelerator: None (CPU)`, `Internet: Off`.\n\n"
            "Tối ưu trực tiếp các tham số Plant + Zone (anti-oscillation damping, cold-climate fan pressure decoupling, pre-heating `comfort_mode_soon`) "
            "bằng Evolution Strategies trên tập train (`building_train_1/2/4/5`) theo điểm simulator thật (không bắt chước PID), "
            "sau đó kiểm chứng khép kín trên tập holdout (`building_train_7/8`).",
        ),
        _code_cell("runtime", runtime_code),
        _code_cell("reference", ref_cell),
        _code_cell("optimize-and-validate", run_code),
        _md_cell(
            "notes",
            "## Đọc kết quả\n\n"
            "- Kiểm tra `ablation_report.json` và `paired_comparison.csv` trong `adaptive-val-full/`.\n"
            "- Chỉ gắn `adaptive-opt-full/best_config.json` sang notebook `12_submit_adaptive_policy.ipynb` khi `passes_development_gate == true`.",
        ),
    ])


def build_submission() -> dict:
    policy_src = (ROOT / "smart_buildings/learning/adaptive_plant_policy.py").read_text(encoding="utf-8")
    loader_code = """INPUT_ROOT = Path("/kaggle/input")
CONFIG_PATH: str | Path | None = None  # Optional override to best_config.json

def find_best_config(explicit_path=None, input_root=INPUT_ROOT):
    if explicit_path is not None:
        return Path(explicit_path)
    if input_root.exists():
        matches = sorted(input_root.rglob("best_config.json"))
        if matches:
            return matches[0]
    return None
"""
    server_code = """import sys
sys.path.append('/kaggle/input/competitions/neurips-2026-smart-buildings/kaggle_evaluation')

import numpy as np
from kaggle_evaluation import smart_buildings_inference_server

COMPETITION_DATA_FOLDER = '/kaggle/input/competitions/neurips-2026-smart-buildings/'


class TransferPolicy(smart_buildings_inference_server.Policy):
    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        cfg_path = find_best_config(CONFIG_PATH, INPUT_ROOT)
        self._controller = AdaptivePlantPolicy(building_meta_data, action_spec, config=cfg_path)
        print(f"Loaded AdaptivePlantPolicy config={cfg_path or 'default'}", flush=True)

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        return self._controller.get_action(obs)


smart_buildings_inference_server.SmartBuildingsInferenceServer(TransferPolicy).run(
    competition_data_folder=COMPETITION_DATA_FOLDER,
)
"""
    return _notebook([
        _md_cell(
            "intro",
            "# 12 — AdaptivePlantPolicy Submission\n\n"
            "- **Input:** `Smart Buildings Competition` + output notebook `11` (`best_config.json`, tùy chọn — nếu không gắn sẽ dùng mặc định).\n"
            "- **Cấu hình:** `Accelerator: None (CPU)`, `Internet: Off`.\n"
            "- Chỉ submit sau khi notebook `11` đạt gate 10 kịch bản holdout.",
        ),
        _code_cell("policy", policy_src + "\n\n" + loader_code),
        _code_cell("server", server_code),
    ])


def main() -> None:
    nb11 = ROOT / "notebooks/thermal_control/11_optimize_and_validate_plant.ipynb"
    nb12 = ROOT / "notebooks/thermal_control/12_submit_adaptive_policy.ipynb"
    nb11.write_text(json.dumps(build_optimize_and_validate(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    nb12.write_text(json.dumps(build_submission(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(nb11)
    print(nb12)


if __name__ == "__main__":
    main()
