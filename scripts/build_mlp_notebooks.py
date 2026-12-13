#!/usr/bin/env python3
"""Generate standalone Kaggle notebooks 05_train_mlp.ipynb and 06_submission_mlp.ipynb."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ZONE_MLP_SRC = (ROOT / "smart_buildings" / "learning" / "zone_mlp.py").read_text(encoding="utf-8")


def _md_cell(cell_id: str, text: str) -> dict:
    return {
        "cell_type": "markdown",
        "id": cell_id,
        "metadata": {},
        "source": [line + "\n" for line in text.rstrip("\n").splitlines()],
    }


def _code_cell(cell_id: str, code: str, tags: list[str] | None = None) -> dict:
    meta = {"tags": tags} if tags else {}
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": cell_id,
        "metadata": meta,
        "outputs": [],
        "source": [line + "\n" for line in code.rstrip("\n").splitlines()],
    }


def _notebook(cells: list[dict]) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.12",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def build_train_notebook() -> dict:
    # Keep `from __future__ import annotations` so forward return hints stay lazy.
    core_code = "from __future__ import annotations\n\n" + ZONE_MLP_SRC.split(
        "from __future__ import annotations", 1
    )[1].lstrip()

    params_code = """from pathlib import Path
import json
import hashlib
import time
import numpy as np

INPUT_ROOT = Path("/kaggle/input")
WORK_ROOT = Path("/kaggle/working")
DATASET_INPUT = None  # Để None để tự tìm collected_train trong /kaggle/input

# Cấu hình thử nghiệm MLP v2 (zone-v2 = 18 feat gốc + 8 feat lịch sử ΔT & AHU)
EXPERIMENT_ID = "mlp-zone-v2"
FEATURE_VERSION = "zone-v2"  # "zone-v1" (18 feat giống Ridge) | "zone-v2" (26 feat có ΔT + AHU)
USE_UPGRADED_PLANT = True    # Bật Sensor Band + Worst Zone + Tắt bơm nước nóng khi chỉ làm lạnh
EXPECTED_EPISODE_STEPS = 8640
TRAIN_FRACTION = 0.8
PURGE_STEPS = 288
STEP_STRIDE = 2              # Stride=2 (~4.25M dòng) chạy nhanh cả trên CPU lẫn GPU

# Siêu tham số PyTorch Residual MLP
HIDDEN_DIM = 96
NUM_BLOCKS = 2
EPOCHS = 10
BATCH_SIZE = 8192
LEARNING_RATE = 2e-3
WEIGHT_DECAY = 1e-4
SEED = 42

# Validation vòng kín trong simulator (tòa 7, 8 — không trùng tập Train)
RUN_SIMULATOR_VALIDATION = True
VALIDATION_PAIRS = [
    ("building_train_7", "fairbanks_7"),
    ("building_train_8", "phoenix_4"),
]
# Đổi sang 10 kịch bản đầy đủ khi đã chọn xong cấu hình tốt:
HOLDOUT_10_PAIRS = [
    ("building_train_7", "atlanta_8"),
    ("building_train_7", "denver_5"),
    ("building_train_7", "fairbanks_7"),
    ("building_train_7", "phoenix_3"),
    ("building_train_7", "singapore_6"),
    ("building_train_8", "atlanta_1"),
    ("building_train_8", "denver_6"),
    ("building_train_8", "fairbanks_8"),
    ("building_train_8", "phoenix_4"),
    ("building_train_8", "singapore_7"),
]
VALIDATION_STEPS = 8640

OUTPUT_DIR = WORK_ROOT / EXPERIMENT_ID
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)"""

    loader_code = """TRAIN_BUILDINGS = {"building_train_1", "building_train_2", "building_train_4", "building_train_5"}

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def discover_rollout_dirs(input_root, explicit=None):
    if explicit is not None:
        root = Path(explicit)
        dirs = sorted(p.parent for p in root.rglob("rollout_metadata.json") if p.parent.name == "pid_water")
        assert dirs, f"Không tìm thấy rollout_metadata.json trong {root}"
        return dirs
    candidates = []
    for meta_path in sorted(Path(input_root).rglob("rollout_metadata.json")):
        folder = meta_path.parent
        if folder.name != "pid_water" or len(meta_path.parents) < 4:
            continue
        bldg = meta_path.parents[2].name
        if bldg not in TRAIN_BUILDINGS:
            continue
        if any(part in {"smoke", "simulator_validation"} for part in meta_path.parts):
            continue
        meta = read_json(meta_path)
        if meta.get("num_steps") == EXPECTED_EPISODE_STEPS:
            candidates.append(folder)
    # Loại trùng nếu gắn nhiều nguồn có cùng (building, weather)
    unique = {}
    for folder in candidates:
        key = (folder.parents[1].name, folder.parent.name)
        unique.setdefault(key, folder)
    assert unique, "Chưa gắn Input exp-quang-collect-rollouts (hoặc chưa đủ 8640 bước)!"
    return [unique[k] for k in sorted(unique)]

def temporal_indices(steps, train_fraction=0.8, purge_steps=288, stride=1):
    cut = int(steps * train_fraction)
    fit = np.arange(0, max(0, cut - int(purge_steps)), int(stride))
    valid = np.arange(cut, steps, int(stride))
    return fit, valid

episode_dirs = discover_rollout_dirs(INPUT_ROOT, DATASET_INPUT)
print(f"Found {len(episode_dirs)} full train episodes:")
for d in episode_dirs:
    print(f"  - {d.parents[1].name}/{d.parent.name}")"""

    split_code = """x_train_parts, y_train_parts = [], []
x_valid_parts, y_valid_parts = [], []

for ep_dir in episode_dirs:
    meta = read_json(ep_dir / "rollout_metadata.json")
    bm = meta["building_metadata"]
    encoder = ZoneMLPFeatureEncoder(bm, feature_version=FEATURE_VERSION)
    with np.load(ep_dir / "rollout.npz", allow_pickle=False) as stored:
        obs = stored["observations"]
        cont = stored["continuous_actions"]

    feats = encoder.transform(obs)  # (T, Z, D)
    targets = cont[:, encoder.action_indices]  # (T, Z, 2)
    fit_idx, val_idx = temporal_indices(len(feats), TRAIN_FRACTION, PURGE_STEPS, STEP_STRIDE)

    d_in = feats.shape[-1]
    x_train_parts.append(feats[fit_idx].reshape(-1, d_in).astype(np.float32))
    y_train_parts.append(targets[fit_idx].reshape(-1, 2).astype(np.float32))
    x_valid_parts.append(feats[val_idx].reshape(-1, d_in).astype(np.float32))
    y_valid_parts.append(targets[val_idx].reshape(-1, 2).astype(np.float32))

X_train = np.concatenate(x_train_parts, axis=0)
Y_train = np.concatenate(y_train_parts, axis=0)
X_valid = np.concatenate(x_valid_parts, axis=0)
Y_valid = np.concatenate(y_valid_parts, axis=0)
print(f"Feature version: {FEATURE_VERSION} | X_train={X_train.shape} | X_valid={X_valid.shape}")"""

    train_code = """def action_metrics(y_true, y_pred):
    err = y_pred - y_true
    return {
        "mae": float(np.mean(np.abs(err))),
        "mse": float(np.mean(err ** 2)),
        "damper_mae": float(np.mean(np.abs(err[:, 0]))),
        "reheat_mae": float(np.mean(np.abs(err[:, 1]))),
    }

# 1. Đối chiếu nhanh Ridge ngay trên cùng split (NumPy)
xm = X_train.mean(axis=0, dtype=np.float64)
xs = X_train.std(axis=0, dtype=np.float64)
xs[xs < 1e-8] = 1.0
ym = Y_train.mean(axis=0, dtype=np.float64)
x_tr_s = (X_train.astype(np.float64) - xm) / xs
w_ridge = np.linalg.solve(x_tr_s.T @ x_tr_s + np.eye(X_train.shape[1]), x_tr_s.T @ (Y_train - ym))
ridge_val_pred = np.clip(((X_valid.astype(np.float64) - xm) / xs) @ w_ridge + ym, -1.0, 1.0)
ridge_metrics = action_metrics(Y_valid, ridge_val_pred)
print("Ridge Val metrics:", json.dumps(ridge_metrics, indent=2))

# 2. Huấn luyện PyTorch Residual MLP (tự dùng GPU T4 nếu bật Accelerator)
t0 = time.time()
mlp_model, train_info = train_mlp_torch(
    X_train, Y_train, X_valid, Y_valid,
    feature_version=FEATURE_VERSION,
    hidden_dim=HIDDEN_DIM,
    num_blocks=NUM_BLOCKS,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
    seed=SEED,
)
mlp_val_pred = mlp_model.predict(X_valid)
mlp_metrics = action_metrics(Y_valid, mlp_val_pred)
print(f"MLP trained in {time.time() - t0:.1f}s on {train_info['device']}")
print("MLP Val metrics:  ", json.dumps(mlp_metrics, indent=2))"""

    export_code = """model_path = OUTPUT_DIR / "zone_mlp.npz"
mlp_model.save(model_path)

# Kiểm tra nạp lại pure-NumPy khớp tuyệt đối
reloaded = MLPNumpyModel.load(model_path)
max_diff = float(np.max(np.abs(reloaded.predict(X_valid[:1024]) - mlp_val_pred[:1024])))
assert max_diff < 1e-6, f"Reload mismatch: {max_diff}"

model_sha = sha256_file(model_path)
report = {
    "experiment_id": EXPERIMENT_ID,
    "feature_version": FEATURE_VERSION,
    "num_episodes": len(episode_dirs),
    "train_rows": int(len(X_train)),
    "valid_rows": int(len(X_valid)),
    "ridge_valid_metrics": ridge_metrics,
    "mlp_valid_metrics": mlp_metrics,
    "train_info": train_info,
    "model_sha256": model_sha,
}
(OUTPUT_DIR / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
(OUTPUT_DIR / "feature_schema.json").write_text(
    json.dumps({"feature_version": FEATURE_VERSION, "feature_names": list(FEATURE_SETS[FEATURE_VERSION])}, indent=2),
    encoding="utf-8",
)
print(f"Saved pure-NumPy MLP artifact: {model_path}")
print(f"model_sha256 = {model_sha}")"""

    sim_val_code = """if RUN_SIMULATOR_VALIDATION:
    import os
    import sys
    COMP_DIR = Path("/kaggle/input/competitions/neurips-2026-smart-buildings")
    if str(COMP_DIR) not in sys.path:
        sys.path.insert(0, str(COMP_DIR))
    from smart_buildings import evaluate as sb_evaluate
    from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy

    class CandidateMLPPolicy(LearnedZoneMLPPolicy):
        def __init__(self, building_meta_data, action_spec):
            super().__init__(
                building_meta_data,
                action_spec,
                model_path=model_path.resolve(),
                use_upgraded_plant=USE_UPGRADED_PLANT,
            )

    UpgradedTeacherCls = _get_upgraded_teacher_class()

    val_out = (OUTPUT_DIR / "simulator_validation").resolve()
    val_out.mkdir(parents=True, exist_ok=True)
    rows = []
    prev_cwd = Path.cwd()
    try:
        # config.gin dùng đường dẫn tương đối smart_buildings/... nên cần chdir vào COMP_DIR
        os.chdir(COMP_DIR)
        for building, weather in VALIDATION_PAIRS:
            cfg_dir = COMP_DIR / "smart_buildings" / "training_scenarios" / building / weather
            for p_key, p_cls in [
                ("pid_water", PIDWaterResetPolicy),
                ("pid_water_upgraded", UpgradedTeacherCls),
                ("mlp_zone_v2", CandidateMLPPolicy),
            ]:
                summary = sb_evaluate.evaluate_policy_for_config(
                    val_out / building / weather, cfg_dir, p_key, p_cls, VALIDATION_STEPS
                )
                mae = abs(float(summary["total_reward"]) / VALIDATION_STEPS)
                rows.append({"building": building, "weather": weather, "policy": p_key, "mae": mae})
                print(f"{building}/{weather} | {p_key:18s} | MAE={mae:.5f}")
    finally:
        os.chdir(prev_cwd)

    for p_key in ("pid_water", "pid_water_upgraded", "mlp_zone_v2"):
        mean_mae = float(np.mean([r["mae"] for r in rows if r["policy"] == p_key]))
        print(f"==> MEAN {p_key:18s}: {mean_mae:.5f}")"""

    cells = [
        _md_cell(
            "md-0",
            "# 05 — Train Residual MLP (PyTorch GPU -> Pure-NumPy Inference)\n\n"
            "Gắn Input gồm cuộc thi `Smart Buildings Competition` + Output 20 kịch bản `exp-quang-collect-rollouts`.\n"
            "Khuyến nghị bật **GPU T4 x2** khi train; artifact xuất ra là `zone_mlp.npz` thuần NumPy.",
        ),
        _code_cell("parameters", params_code, ["parameters"]),
        _code_cell("mlp-core", core_code, ["mlp-core"]),
        _code_cell("load-data", loader_code, ["load-data"]),
        _code_cell("make-split", split_code, ["make-split"]),
        _code_cell("fit-compare", train_code, ["fit-compare"]),
        _code_cell("export-model", export_code, ["export-model"]),
        _code_cell("sim-validation", sim_val_code, ["sim-validation"]),
    ]
    return _notebook(cells)


def build_submission_notebook() -> dict:
    # Keep pure-NumPy inference portion + upgraded plant wrapper (strip torch trainer)
    inference_src = ZONE_MLP_SRC.split("def train_mlp_torch(", 1)[0]
    cls_start = ZONE_MLP_SRC.index("_UPGRADED_TEACHER_CLS")
    inference_src = (
        inference_src.split("from __future__ import annotations", 1)[1].lstrip()
        + "\n"
        + ZONE_MLP_SRC[cls_start:]
    )

    config_and_helpers = f"""from __future__ import annotations

import sys
from pathlib import Path

COMP_DIR = Path("/kaggle/input/competitions/neurips-2026-smart-buildings")
EVAL_DIR = COMP_DIR / "kaggle_evaluation"
for p in (str(COMP_DIR), str(EVAL_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

{inference_src}

MODEL_PATH: str | Path | None = None
EXPECTED_MODEL_SHA256: str | None = None  # Dán SHA-256 từ training_report.json để khóa phiên bản
USE_UPGRADED_PLANT: bool = True           # Bật Sensor Band + Worst Zone + Tắt bơm khi không sưởi
INPUT_ROOT = Path("/kaggle/input")


def find_mlp_model_file() -> Path:
    if MODEL_PATH is not None:
        return Path(MODEL_PATH)
    candidates = sorted(INPUT_ROOT.rglob("zone_mlp.npz"))
    if not candidates:
        raise FileNotFoundError("Không tìm thấy zone_mlp.npz trong /kaggle/input!")
    if EXPECTED_MODEL_SHA256 is not None:
        import hashlib
        for c in candidates:
            h = hashlib.sha256(c.read_bytes()).hexdigest()
            if h == EXPECTED_MODEL_SHA256:
                return c
        raise ValueError("Không có zone_mlp.npz nào khớp EXPECTED_MODEL_SHA256!")
    return candidates[0]"""

    server_code = """from smart_buildings_inference_server import Policy, SmartBuildingsInferenceServer


class TransferPolicy(Policy):
    \"\"\"Pure-NumPy Residual MLP zone controller + pid_water plant controller.\"\"\"

    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        model_path = find_mlp_model_file()
        self._controller = LearnedZoneMLPPolicy(
            building_meta_data=building_meta_data,
            action_spec=action_spec,
            model_path=model_path,
            use_upgraded_plant=USE_UPGRADED_PLANT,
        )
        print(
            f"Loaded MLP artifact: {model_path} | feature_version={self._controller.model.feature_version} | "
            f"zones={len(self._controller.encoder.zones)}",
            flush=True,
        )

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        action = self._controller.get_action(obs)
        cont_spec = self.action_spec["continuous_action"]
        disc_spec = self.action_spec["discrete_action"]
        return {
            "continuous_action": np.clip(
                np.asarray(action["continuous_action"], dtype=np.float32),
                cont_spec.low,
                cont_spec.high,
            ),
            "discrete_action": np.clip(
                np.asarray(action["discrete_action"], dtype=np.int32),
                disc_spec.low,
                disc_spec.high,
            ),
        }


SmartBuildingsInferenceServer(TransferPolicy).run(competition_data_folder=str(COMP_DIR))"""

    cells = [
        _md_cell(
            "md-0",
            "# 06 — Pure-NumPy MLP Submission (Smart Buildings 2026)\n\n"
            "Gắn Input gồm cuộc thi + Output Notebook `05_train_mlp` chứa `zone_mlp.npz`.\n"
            "Cài đặt bắt buộc: **Accelerator: None (CPU)** | **Internet: Off**.",
        ),
        _code_cell("submission-policy", config_and_helpers, ["submission-policy"]),
        _code_cell("inference-server", server_code, ["inference-server"]),
    ]
    return _notebook(cells)


def main() -> None:
    notebooks_dir = ROOT / "notebooks" / "mlp"
    notebooks_dir.mkdir(parents=True, exist_ok=True)
    train_nb = build_train_notebook()
    sub_nb = build_submission_notebook()
    (notebooks_dir / "05_train_mlp.ipynb").write_text(
        json.dumps(train_nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (notebooks_dir / "06_submission_mlp.ipynb").write_text(
        json.dumps(sub_nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("Generated notebooks/mlp/05_train_mlp.ipynb and notebooks/mlp/06_submission_mlp.ipynb")


if __name__ == "__main__":
    main()
