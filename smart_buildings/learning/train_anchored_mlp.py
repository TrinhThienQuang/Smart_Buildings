"""Train a small, regularized zone correction while keeping Ridge frozen."""
from __future__ import annotations

import json
import platform
import shutil
from pathlib import Path

import numpy as np

from smart_buildings.learning.anchored_mlp import BUNDLE_SCHEMA, RIDGE_SHA256, find_ridge, sha256_file
from smart_buildings.learning.rollout_dataset import find_collection, load_collection, temporal_indices
from smart_buildings.learning.zone_baseline import RidgeModel, ZoneFeatureEncoder
from smart_buildings.learning.zone_mlp import MLPNumpyModel, ZoneMLPFeatureEncoder, train_mlp_torch


def sampled_episode(episode, ridge, *, stride=2, zones_per_step=16, seed=42):
    """Keep timesteps together and sample at most 16 zones per step for memory."""
    metadata = episode["metadata"]["building_metadata"]
    obs = episode["observations"]
    encoder = ZoneMLPFeatureEncoder(metadata, "zone-v2")
    features = encoder.transform(obs).astype(np.float32)
    old_features = ZoneFeatureEncoder(metadata).transform(obs)
    shape = features.shape[:2]
    anchor = ridge.predict(old_features.reshape(-1, 18)).reshape(*shape, 2).astype(np.float32)
    targets = episode["continuous_actions"][:, encoder.action_indices].astype(np.float32)
    fit, valid = temporal_indices(len(obs), .8, 288, stride)
    rng = np.random.default_rng(seed)
    count = min(zones_per_step, shape[1])
    # Choice without replacement within a timestep. No timestep crosses splits.
    def take(indices):
        zones = np.stack([rng.choice(shape[1], count, replace=False) for _ in indices])
        rows = indices[:, None]
        return (features[rows, zones].reshape(-1, 26), targets[rows, zones].reshape(-1, 2),
                anchor[rows, zones].reshape(-1, 2))
    return take(fit), take(valid)


def action_metrics(y, pred):
    err = np.asarray(pred, dtype=np.float64) - y
    return {"mae": float(np.abs(err).mean()), "damper_mae": float(np.abs(err[:, 0]).mean()),
            "reheat_mae": float(np.abs(err[:, 1]).mean())}


def train(input_root, output, *, dataset_input=None, epochs=12, seed=42, device=None):
    """No simulator or buildings 7/8 enter fitting/scaler/checkpoint selection."""
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Output already exists; use a new experiment directory")
    output.mkdir(parents=True, exist_ok=True)
    ridge_path = find_ridge(input_root)
    ridge = RidgeModel.load(ridge_path)
    root = find_collection(input_root, explicit=dataset_input)
    manifest, episodes = load_collection(root, expected_steps=8640)
    expected_buildings = {"building_train_1", "building_train_2", "building_train_4", "building_train_5"}
    if len(episodes) != 20 or {e["entry"]["building"] for e in episodes} != expected_buildings:
        raise ValueError("Use all 20 train rollouts from buildings 1/2/4/5")
    fit_parts, valid_parts, provenance = [], [], []
    for i, episode in enumerate(episodes):
        fit, valid = sampled_episode(episode, ridge, seed=seed + i)
        fit_parts.append(fit)
        valid_parts.append(valid)
        provenance.append({"scenario": episode["entry"], "files": episode["file_hashes"],
                           "fit_rows": len(fit[0]), "valid_rows": len(valid[0])})
        print("Loaded", episode["entry"]["building"], episode["entry"]["weather"],
              "fit/valid", len(fit[0]), len(valid[0]), flush=True)
        # Release the large observations/actions as soon as sampled arrays exist.
        episode.pop("observations")
        episode.pop("continuous_actions")
    x, y, anchor = [np.concatenate([p[i] for p in fit_parts]) for i in range(3)]
    xv, yv, av = [np.concatenate([p[i] for p in valid_parts]) for i in range(3)]
    del fit_parts, valid_parts, episodes
    limit = .15
    residual = np.clip((y - anchor) / limit, -1., 1.)
    residual_valid = np.clip((yv - av) / limit, -1., 1.)
    print("Train arrays:", x.shape, "Validation arrays:", xv.shape, flush=True)
    model, info = train_mlp_torch(
        x, residual, xv, residual_valid, feature_version="zone-v2", hidden_dim=64, num_blocks=1,
        epochs=epochs, batch_size=4096, lr=1e-3, weight_decay=1e-3, seed=seed, device=device,
        output_penalty=.1, zero_init_output=True,
    )
    model_path = output / "zone_mlp_residual.npz"
    model.save(model_path)
    exported = MLPNumpyModel.load(model_path)
    probe = xv[:512]
    np.testing.assert_array_equal(model.predict(probe), exported.predict(probe))
    # Inference in chunks avoids an epoch-sized hidden activation allocation.
    pred = np.concatenate([exported.predict(xv[j:j+8192]) for j in range(0, len(xv), 8192)])
    config = {"schema": BUNDLE_SCHEMA, "feature_version": "zone-v2", "residual_limit": limit,
              "ridge_sha256": RIDGE_SHA256, "mlp_sha256": sha256_file(model_path),
              "sensor_band": True, "worst_zone": True, "pump_fix": False,
              "formula": "clip(ridge + alpha * residual_limit * mlp, -1, 1)"}
    shutil.copyfile(ridge_path, output / "zone_ridge.npz")
    (output / "anchor_config.json").write_text(json.dumps(config, indent=2) + "\n")
    report = {"status": "trained_not_closed_loop_validated", "python": platform.python_version(),
              "train_config": info, "seed": seed, "train_rows": len(x), "valid_rows": len(xv),
              "split": {"train_fraction": .8, "purge_steps": 288, "stride": 2, "max_zones_per_step": 16},
              "residual_target_clipped_fraction": float((np.abs(y - anchor) > limit).mean()),
              "collection_manifest": manifest, "episodes": provenance,
              "bundle": config, "offline_action_metrics": {},
              "warning": "Targets imitate PID. Offline action MAE is not control score. "
                         "Frozen Ridge already used train buildings; this is temporal imitation validation, "
                         "not unseen-building validation. No refit. Alpha=0 is the unchanged Ridge reference."}
    for alpha in (0., .25, .5, 1.):
        report["offline_action_metrics"][str(alpha)] = action_metrics(yv, np.clip(av + alpha * limit * pred, -1, 1))
    (output / "training_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": report["status"], "offline_action_metrics": report["offline_action_metrics"],
                      "bundle": config}, indent=2), flush=True)
    return report
