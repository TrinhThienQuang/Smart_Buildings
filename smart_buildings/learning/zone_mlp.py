"""Pure-NumPy Residual MLP inference, causal zone-v1/v2 features, and PyTorch trainer.

Designed to stay 100% compatible with Fmong's rollout dataset schema and
`LearnedZonePolicy` contract while requiring zero PyTorch dependency at inference.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

TARGET_FIELDS = (
    "supply_air_damper_percentage_command",
    "reheat_valve_percentage_command",
)

FEATURE_NAMES_V1 = (
    "zone_temperature_c",
    "heating_setpoint_c",
    "cooling_setpoint_c",
    "below_heating_k",
    "above_cooling_k",
    "damper_position_signal",
    "reheat_position_signal",
    "airflow_setpoint",
    "outdoor_temperature_c",
    "supply_temperature_c",
    "ahu_run_signal",
    "comfort_now",
    "comfort_soon",
    "occupancy_signal",
    "hod_sin",
    "hod_cos",
    "dow_sin",
    "dow_cos",
)

FEATURE_NAMES_V2_EXTRA = (
    "signed_band_error_k",
    "temp_minus_supply_k",
    "supply_minus_outdoor_k",
    "ahu_mean_below_k",
    "ahu_max_above_k",
    "delta_temp_1step_k",
    "delta_temp_6step_k",
    "delta_outdoor_6step_k",
)

FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "zone-v1": FEATURE_NAMES_V1,
    "zone-v2": FEATURE_NAMES_V1 + FEATURE_NAMES_V2_EXTRA,
}


class ZoneMLPFeatureEncoder:
    """Extract topology-agnostic ``zone-v1`` (18) or causal ``zone-v2`` (26) features."""

    def __init__(self, metadata: dict[str, Any], feature_version: str = "zone-v2") -> None:
        if feature_version not in FEATURE_SETS:
            raise ValueError(f"Unknown feature_version '{feature_version}'")
        self.feature_version = feature_version
        self.feature_names = FEATURE_SETS[feature_version]
        self.width = len(metadata["observation_field_names"])

        names = list(metadata["observation_field_names"])
        if len(set(names)) != len(names):
            raise ValueError("Duplicate observation field names")
        lookup = {name: i for i, name in enumerate(names)}

        self.zones = tuple(sorted(metadata["zone_action_indices"]))
        if not self.zones:
            raise ValueError("No zone action mapping")

        self.action_indices = np.array(
            [
                [metadata["zone_action_indices"][z][f] for f in TARGET_FIELDS]
                for z in self.zones
            ],
            dtype=int,
        )
        flat = self.action_indices.ravel()
        if (
            len(set(flat)) != len(flat)
            or flat.min() < 0
            or flat.max() >= metadata["n_continuous_action"]
        ):
            raise ValueError("Invalid/overlapping zone action indices")

        parents: dict[str, str] = {}
        for ahu, rooms in metadata["ahu_zone_assignments"].items():
            for room in rooms:
                zone = room.replace("room_", "VAV_")
                if zone in parents:
                    raise ValueError("Zone assigned to more than one AHU")
                parents[zone] = ahu

        # Group zone indices per AHU for causal within-AHU context features.
        ahu_to_zone_idx: dict[str, list[int]] = {}
        for z_idx, zone in enumerate(self.zones):
            if zone not in parents:
                raise ValueError(f"Zone {zone} missing from ahu_zone_assignments")
            ahu_to_zone_idx.setdefault(parents[zone], []).append(z_idx)
        self.ahu_groups: tuple[np.ndarray, ...] = tuple(
            np.asarray(idxs, dtype=int) for idxs in ahu_to_zone_idx.values()
        )

        try:
            self.zone_columns = np.array(
                [
                    [
                        lookup[f"{z}_{field}"]
                        for field in (
                            "zone_air_temperature_sensor",
                            "zone_air_heating_temperature_setpoint_sensor",
                            "zone_air_cooling_temperature_setpoint_sensor",
                            *TARGET_FIELDS,
                            "supply_air_flowrate_setpoint",
                        )
                    ]
                    for z in self.zones
                ]
            )
            self.ahu_columns = np.array(
                [
                    [
                        lookup[f"ahs_{parents[z]}_{field}"]
                        for field in (
                            "outside_air_temperature_sensor",
                            "supply_air_temperature_sensor",
                            "supervisor_run_command",
                        )
                    ]
                    for z in self.zones
                ]
            )
            self.global_columns = [
                lookup[f]
                for f in (
                    "comfort_mode_now",
                    "comfort_mode_soon",
                    "num_occupants",
                    "hod_sin_000",
                    "hod_cos_000",
                    "dow_sin_000",
                    "dow_cos_000",
                )
            ]
        except KeyError as error:
            raise ValueError(f"Missing zone/AHU/global sensor field: {error}") from error

        self.normalizers = metadata["observation_normalization_metadata"]
        for field in (
            "zone_air_temperature_sensor",
            "outside_air_temperature_sensor",
            "supply_air_temperature_sensor",
        ):
            norm = self.normalizers.get(field, {})
            if (
                not np.isfinite(norm.get("sample_mean", np.nan))
                or not np.isfinite(norm.get("sample_std", np.nan))
                or norm.get("sample_std", 0) <= 0
            ):
                raise ValueError(f"Missing/invalid temperature normalizer: {field}")

        self._temp_history: deque[np.ndarray] = deque(maxlen=7)
        self._outside_history: deque[np.ndarray] = deque(maxlen=7)

    def reset(self) -> None:
        """Clear causal temporal buffers at the start of a new episode."""
        self._temp_history.clear()
        self._outside_history.clear()

    def _native(self, values: np.ndarray, field: str) -> np.ndarray:
        norm = self.normalizers.get(field)
        return values if norm is None else values * norm["sample_std"] + norm["sample_mean"]

    def _extract_base(
        self, obs: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if obs.ndim != 2 or obs.shape[1] != self.width or not np.isfinite(obs).all():
            raise ValueError("Invalid observation shape or nonfinite features")
        z = obs[:, self.zone_columns]
        a = obs[:, self.ahu_columns]
        temp = self._native(z[:, :, 0], "zone_air_temperature_sensor")
        low = self._native(z[:, :, 1], "zone_air_heating_temperature_setpoint_sensor")
        high = self._native(z[:, :, 2], "zone_air_cooling_temperature_setpoint_sensor")
        if np.any(high <= low):
            raise ValueError("Invalid zone temperature setpoint band")
        outside = self._native(a[:, :, 0], "outside_air_temperature_sensor")
        supply = self._native(a[:, :, 1], "supply_air_temperature_sensor")
        below = np.maximum(low - temp, 0.0)
        above = np.maximum(temp - high, 0.0)
        global_values = np.broadcast_to(
            obs[:, None, self.global_columns],
            (len(obs), len(self.zones), len(self.global_columns)),
        )
        v1 = np.concatenate(
            (
                np.stack(
                    (
                        temp - 273.15,
                        low - 273.15,
                        high - 273.15,
                        below,
                        above,
                        z[:, :, 3],
                        z[:, :, 4],
                        z[:, :, 5],
                        outside - 273.15,
                        supply - 273.15,
                        a[:, :, 2],
                    ),
                    axis=-1,
                ),
                global_values,
            ),
            axis=-1,
        )
        return v1, temp, outside, supply, below, above

    def transform(self, observations: np.ndarray) -> np.ndarray:
        """Transform full episode ``(T, obs_dim)`` into ``(T, Z, D)`` causally."""
        obs = np.asarray(observations, dtype=np.float64)
        v1, temp, outside, supply, below, above = self._extract_base(obs)
        if self.feature_version == "zone-v1":
            return v1

        t_len, n_zones = temp.shape
        ahu_mean_below = np.zeros((t_len, n_zones), dtype=np.float64)
        ahu_max_above = np.zeros((t_len, n_zones), dtype=np.float64)
        for grp in self.ahu_groups:
            ahu_mean_below[:, grp] = below[:, grp].mean(axis=1, keepdims=True)
            ahu_max_above[:, grp] = above[:, grp].max(axis=1, keepdims=True)

        delta_temp_1 = np.zeros((t_len, n_zones), dtype=np.float64)
        if t_len > 1:
            delta_temp_1[1:] = temp[1:] - temp[:-1]

        delta_temp_6 = np.zeros((t_len, n_zones), dtype=np.float64)
        delta_out_6 = np.zeros((t_len, n_zones), dtype=np.float64)
        for step in range(1, t_len):
            prev = max(0, step - 6)
            delta_temp_6[step] = temp[step] - temp[prev]
            delta_out_6[step] = outside[step] - outside[prev]

        extra = np.stack(
            (
                below - above,
                temp - supply,
                supply - outside,
                ahu_mean_below,
                ahu_max_above,
                delta_temp_1,
                delta_temp_6,
                delta_out_6,
            ),
            axis=-1,
        )
        return np.concatenate((v1, extra), axis=-1)

    def transform_step(self, obs_step: np.ndarray) -> np.ndarray:
        """Stateful single-step transform ``(obs_dim,) -> (Z, D)`` matching ``transform``."""
        obs = np.asarray(obs_step, dtype=np.float64)[None, :]
        v1, temp, outside, supply, below, above = self._extract_base(obs)
        if self.feature_version == "zone-v1":
            return v1[0]

        temp_row = temp[0]
        outside_row = outside[0]
        self._temp_history.append(temp_row)
        self._outside_history.append(outside_row)

        if len(self._temp_history) >= 2:
            delta_temp_1 = temp_row - self._temp_history[-2]
        else:
            delta_temp_1 = np.zeros_like(temp_row)

        delta_temp_6 = temp_row - self._temp_history[0]
        delta_out_6 = outside_row - self._outside_history[0]

        ahu_mean_below = np.zeros_like(temp_row)
        ahu_max_above = np.zeros_like(temp_row)
        for grp in self.ahu_groups:
            ahu_mean_below[grp] = below[0, grp].mean()
            ahu_max_above[grp] = above[0, grp].max()

        extra = np.stack(
            (
                below[0] - above[0],
                temp_row - supply[0],
                supply[0] - outside_row,
                ahu_mean_below,
                ahu_max_above,
                delta_temp_1,
                delta_temp_6,
                delta_out_6,
            ),
            axis=-1,
        )
        return np.concatenate((v1[0], extra), axis=-1)


def _silu(x: np.ndarray) -> np.ndarray:
    """Numerically stable SiLU (Swish) activation in pure NumPy."""
    exp_neg_abs = np.exp(-np.abs(x))
    sig = np.where(x >= 0.0, 1.0 / (1.0 + exp_neg_abs), exp_neg_abs / (1.0 + exp_neg_abs))
    return x * sig


def _layernorm(
    x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5
) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * weight + bias


class MLPNumpyModel:
    """Portable pure-NumPy Residual MLP supporting arbitrary depth and ``.npz`` I/O."""

    def __init__(
        self,
        *,
        feature_version: str,
        x_mean: np.ndarray,
        x_scale: np.ndarray,
        w_in: np.ndarray,
        b_in: np.ndarray,
        block_ln_w: list[np.ndarray],
        block_ln_b: list[np.ndarray],
        block_w1: list[np.ndarray],
        block_b1: list[np.ndarray],
        block_w2: list[np.ndarray],
        block_b2: list[np.ndarray],
        w_out: np.ndarray,
        b_out: np.ndarray,
    ) -> None:
        if feature_version not in FEATURE_SETS:
            raise ValueError(f"Unknown feature_version '{feature_version}'")
        self.feature_version = feature_version
        self.feature_names = FEATURE_SETS[feature_version]
        self.x_mean = np.asarray(x_mean, dtype=np.float32)
        self.x_scale = np.asarray(x_scale, dtype=np.float32)
        self.w_in = np.asarray(w_in, dtype=np.float32)
        self.b_in = np.asarray(b_in, dtype=np.float32)
        self.block_ln_w = [np.asarray(v, dtype=np.float32) for v in block_ln_w]
        self.block_ln_b = [np.asarray(v, dtype=np.float32) for v in block_ln_b]
        self.block_w1 = [np.asarray(v, dtype=np.float32) for v in block_w1]
        self.block_b1 = [np.asarray(v, dtype=np.float32) for v in block_b1]
        self.block_w2 = [np.asarray(v, dtype=np.float32) for v in block_w2]
        self.block_b2 = [np.asarray(v, dtype=np.float32) for v in block_b2]
        self.w_out = np.asarray(w_out, dtype=np.float32)
        self.b_out = np.asarray(b_out, dtype=np.float32)
        self.num_blocks = len(self.block_w1)
        self._validate()

    def _validate(self) -> None:
        d_in = len(self.feature_names)
        hidden = int(self.b_in.shape[0])
        if self.x_mean.shape != (d_in,) or self.x_scale.shape != (d_in,):
            raise ValueError("Invalid scaler shapes")
        if np.any(self.x_scale <= 0) or not np.isfinite(self.x_mean).all():
            raise ValueError("Invalid scaler values")
        if self.w_in.shape != (d_in, hidden) or self.b_in.shape != (hidden,):
            raise ValueError("Invalid input layer shapes")
        if self.w_out.shape != (hidden, 2) or self.b_out.shape != (2,):
            raise ValueError("Invalid output layer shapes")
        for idx in range(self.num_blocks):
            if (
                self.block_ln_w[idx].shape != (hidden,)
                or self.block_ln_b[idx].shape != (hidden,)
                or self.block_w1[idx].shape != (hidden, hidden)
                or self.block_b1[idx].shape != (hidden,)
                or self.block_w2[idx].shape != (hidden, hidden)
                or self.block_b2[idx].shape != (hidden,)
            ):
                raise ValueError(f"Invalid residual block {idx} shapes")

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predict clipped ``(N, 2)`` damper & reheat commands in ``[-1, 1]``."""
        arr = np.asarray(x, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != len(self.feature_names) or not np.isfinite(arr).all():
            raise ValueError("Invalid prediction features")

        h = _silu(((arr - self.x_mean) / self.x_scale) @ self.w_in + self.b_in)
        for idx in range(self.num_blocks):
            h_norm = _layernorm(h, self.block_ln_w[idx], self.block_ln_b[idx])
            delta = _silu(h_norm @ self.block_w1[idx] + self.block_b1[idx])
            delta = delta @ self.block_w2[idx] + self.block_b2[idx]
            h = h + delta

        out = h @ self.w_out + self.b_out
        if not np.isfinite(out).all():
            raise ValueError("Nonfinite MLP prediction")
        return np.clip(out, -1.0, 1.0)

    def save(self, path: str | Path) -> None:
        """Persist weights as uncompressed/compressed ``.npz`` without pickle."""
        payload: dict[str, Any] = {
            "feature_version": np.array(self.feature_version),
            "feature_names": np.array(self.feature_names),
            "target_fields": np.array(TARGET_FIELDS),
            "num_blocks": np.array(self.num_blocks, dtype=np.int32),
            "x_mean": self.x_mean,
            "x_scale": self.x_scale,
            "w_in": self.w_in,
            "b_in": self.b_in,
            "w_out": self.w_out,
            "b_out": self.b_out,
        }
        for idx in range(self.num_blocks):
            payload[f"block_{idx}_ln_w"] = self.block_ln_w[idx]
            payload[f"block_{idx}_ln_b"] = self.block_ln_b[idx]
            payload[f"block_{idx}_w1"] = self.block_w1[idx]
            payload[f"block_{idx}_b1"] = self.block_b1[idx]
            payload[f"block_{idx}_w2"] = self.block_w2[idx]
            payload[f"block_{idx}_b2"] = self.block_b2[idx]
        np.savez_compressed(path, **payload)

    @classmethod
    def load(cls, path: str | Path) -> MLPNumpyModel:
        """Load portable pure-NumPy MLP artifact with strict schema checks."""
        with np.load(path, allow_pickle=False) as data:
            feature_version = str(data["feature_version"])
            if feature_version not in FEATURE_SETS:
                raise ValueError(f"Unsupported feature_version '{feature_version}'")
            expected_names = list(FEATURE_SETS[feature_version])
            if (
                data["feature_names"].tolist() != expected_names
                or data["target_fields"].tolist() != list(TARGET_FIELDS)
            ):
                raise ValueError("Model feature/target schema mismatch")

            num_blocks = int(data["num_blocks"])
            return cls(
                feature_version=feature_version,
                x_mean=data["x_mean"].copy(),
                x_scale=data["x_scale"].copy(),
                w_in=data["w_in"].copy(),
                b_in=data["b_in"].copy(),
                block_ln_w=[data[f"block_{i}_ln_w"].copy() for i in range(num_blocks)],
                block_ln_b=[data[f"block_{i}_ln_b"].copy() for i in range(num_blocks)],
                block_w1=[data[f"block_{i}_w1"].copy() for i in range(num_blocks)],
                block_b1=[data[f"block_{i}_b1"].copy() for i in range(num_blocks)],
                block_w2=[data[f"block_{i}_w2"].copy() for i in range(num_blocks)],
                block_b2=[data[f"block_{i}_b2"].copy() for i in range(num_blocks)],
                w_out=data["w_out"].copy(),
                b_out=data["b_out"].copy(),
            )


def train_mlp_torch(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_valid: np.ndarray,
    y_valid: np.ndarray,
    *,
    feature_version: str = "zone-v2",
    hidden_dim: int = 128,
    num_blocks: int = 2,
    epochs: int = 12,
    batch_size: int = 8192,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
    device: str | None = None,
    output_penalty: float = 0.0,
    zero_init_output: bool = False,
    min_feature_scale: float = 0.0,
) -> tuple[MLPNumpyModel, dict[str, Any]]:
    """Train Residual MLP with PyTorch (GPU when available) and export pure-NumPy model."""
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    np.random.seed(seed)
    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    x_mean = x_train.mean(axis=0).astype(np.float32)
    x_scale = x_train.std(axis=0).astype(np.float32)
    x_scale[x_scale < 1e-6] = 1.0
    if not np.isfinite(min_feature_scale) or min_feature_scale < 0:
        raise ValueError("min_feature_scale must be finite and nonnegative")
    x_scale = np.maximum(x_scale, min_feature_scale)

    x_tr_norm = ((x_train - x_mean) / x_scale).astype(np.float32)
    x_va_norm = ((x_valid - x_mean) / x_scale).astype(np.float32)
    y_tr = y_train.astype(np.float32)
    y_va = y_valid.astype(np.float32)

    class _ResBlock(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.ln = nn.LayerNorm(dim)
            self.fc1 = nn.Linear(dim, dim)
            self.act = nn.SiLU()
            self.fc2 = nn.Linear(dim, dim)

        def forward(self, h: torch.Tensor) -> torch.Tensor:
            return h + self.fc2(self.act(self.fc1(self.ln(h))))

    class _TorchResMLP(nn.Module):
        def __init__(self, d_in: int, h_dim: int, n_blocks: int) -> None:
            super().__init__()
            self.in_proj = nn.Linear(d_in, h_dim)
            self.act = nn.SiLU()
            self.blocks = nn.ModuleList([_ResBlock(h_dim) for _ in range(n_blocks)])
            self.out_proj = nn.Linear(h_dim, 2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.act(self.in_proj(x))
            for block in self.blocks:
                h = block(h)
            return self.out_proj(h)

    model = _TorchResMLP(x_tr_norm.shape[1], hidden_dim, num_blocks).to(resolved_device)
    if not np.isfinite(output_penalty) or output_penalty < 0:
        raise ValueError("output_penalty must be finite and nonnegative")
    if zero_init_output:
        nn.init.zeros_(model.out_proj.weight)
        nn.init.zeros_(model.out_proj.bias)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    criterion = nn.SmoothL1Loss(beta=0.05)

    x_tr_t = torch.from_numpy(x_tr_norm)
    y_tr_t = torch.from_numpy(y_tr)
    x_va_t = torch.from_numpy(x_va_norm).to(resolved_device)
    y_va_t = torch.from_numpy(y_va).to(resolved_device)

    best_val_mae = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float]] = []
    n_train = len(x_tr_t)

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train)
        train_loss_sum = 0.0
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            xb = x_tr_t[idx].to(resolved_device, non_blocking=True)
            yb = y_tr_t[idx].to(resolved_device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = criterion(pred, yb) + output_penalty * pred.square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss_sum += float(loss.item()) * len(idx)
        scheduler.step()

        model.eval()
        with torch.no_grad():
            preds = []
            for start in range(0, len(x_va_t), batch_size * 2):
                preds.append(torch.clamp(model(x_va_t[start : start + batch_size * 2]), -1.0, 1.0))
            val_pred = torch.cat(preds, dim=0)
            val_mae = float(torch.mean(torch.abs(val_pred - y_va_t)).item())
            val_mse = float(torch.mean((val_pred - y_va_t) ** 2).item())

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss_sum / float(n_train),
                "val_mae": val_mae,
                "val_mse": val_mse,
            }
        )
        print(f"epoch {epoch}/{epochs} loss={history[-1]['train_loss']:.6f} "
              f"val_mae={val_mae:.6f}", flush=True)
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    state = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}

    numpy_model = MLPNumpyModel(
        feature_version=feature_version,
        x_mean=x_mean,
        x_scale=x_scale,
        w_in=state["in_proj.weight"].T,
        b_in=state["in_proj.bias"],
        block_ln_w=[state[f"blocks.{i}.ln.weight"] for i in range(num_blocks)],
        block_ln_b=[state[f"blocks.{i}.ln.bias"] for i in range(num_blocks)],
        block_w1=[state[f"blocks.{i}.fc1.weight"].T for i in range(num_blocks)],
        block_b1=[state[f"blocks.{i}.fc1.bias"] for i in range(num_blocks)],
        block_w2=[state[f"blocks.{i}.fc2.weight"].T for i in range(num_blocks)],
        block_b2=[state[f"blocks.{i}.fc2.bias"] for i in range(num_blocks)],
        w_out=state["out_proj.weight"].T,
        b_out=state["out_proj.bias"],
    )
    # Check the exported inference against the actual selected Torch checkpoint.
    # Save/load parity alone would miss an incorrect transpose or activation.
    model.eval()
    probe = x_va_norm[:128]
    with torch.no_grad():
        torch_probe = model(torch.from_numpy(probe).to(resolved_device)).clamp(-1, 1).cpu().numpy()
    numpy_probe = numpy_model.predict(x_valid[:128])
    np.testing.assert_allclose(numpy_probe, torch_probe, rtol=2e-5, atol=2e-5)
    export_error = float(np.max(np.abs(numpy_probe - torch_probe)))
    return numpy_model, {
        "device": resolved_device,
        "hidden_dim": hidden_dim,
        "num_blocks": num_blocks,
        "epochs": epochs,
        "output_penalty": output_penalty,
        "zero_init_output": zero_init_output,
        "min_feature_scale": min_feature_scale,
        "torch_numpy_max_abs_error": export_error,
        "best_val_mae": best_val_mae,
        "history": history,
    }


_UPGRADED_TEACHER_CLS: type[Any] | None = None


def _get_upgraded_teacher_class() -> type[Any]:
    """Lazily build upgraded PIDWaterResetPolicy with sensor band, worst-zone, and pump fix."""
    global _UPGRADED_TEACHER_CLS
    if _UPGRADED_TEACHER_CLS is not None:
        return _UPGRADED_TEACHER_CLS

    from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy

    class UpgradedPIDWaterPolicy(PIDWaterResetPolicy):
        """PIDWaterResetPolicy with sensor comfort bands, worst-zone AHU, and heating-only pump."""

        USE_SENSOR_BAND = True
        USE_WORST_ZONE = True

        @property
        def name(self) -> str:
            return "pid_water_upgraded"

        def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
            action = super().get_action(obs)
            return apply_heating_only_pump_fix(self.metadata, action)

    _UPGRADED_TEACHER_CLS = UpgradedPIDWaterPolicy
    return _UPGRADED_TEACHER_CLS


def apply_heating_only_pump_fix(
    building_meta_data: dict[str, Any],
    action: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Disable hot-water pump and boiler demand when no zone or AHU requests heat."""
    continuous = np.asarray(action["continuous_action"], dtype=np.float32).copy()
    discrete = np.asarray(action["discrete_action"], dtype=np.int32).copy()

    reheat_indices = [
        slots["reheat_valve_percentage_command"]
        for slots in building_meta_data.get("zone_action_indices", {}).values()
        if "reheat_valve_percentage_command" in slots
    ]
    any_zone_reheating = bool(
        reheat_indices and np.any(continuous[reheat_indices] > -0.99)
    )

    water_indices = list(building_meta_data.get("water_indices", []))
    water_temp_idx = water_indices[0] if water_indices else None
    temp_indices = list(building_meta_data.get("temp_indices", []))
    pressure_indices = list(building_meta_data.get("pressure_indices", []))
    water_pressure_idx = (
        pressure_indices[-1]
        if len(pressure_indices) > len(temp_indices)
        else (water_indices[1] if len(water_indices) > 1 else None)
    )
    water_discrete_idx = len(discrete) - 1 if len(discrete) > 0 else None

    ahu_heating = bool(
        water_temp_idx is not None and continuous[water_temp_idx] > -0.99
    )
    needs_hot_water = any_zone_reheating or ahu_heating

    if not needs_hot_water:
        if water_temp_idx is not None:
            continuous[water_temp_idx] = -1.0
        if water_pressure_idx is not None:
            continuous[water_pressure_idx] = -1.0
        if water_discrete_idx is not None and 0 <= water_discrete_idx < len(discrete):
            discrete[water_discrete_idx] = 0
    else:
        if water_pressure_idx is not None:
            continuous[water_pressure_idx] = 1.0
        if water_discrete_idx is not None and 0 <= water_discrete_idx < len(discrete):
            discrete[water_discrete_idx] = 1

    return {"continuous_action": continuous, "discrete_action": discrete}


class LearnedZoneMLPPolicy:
    """Drop-in zone controller: Residual MLP controls damper/reheat, PID controls plant."""

    name = "mlp_zone"

    def __init__(
        self,
        building_meta_data: dict[str, Any],
        action_spec: Any,
        model_path: str | Path | None = None,
        use_upgraded_plant: bool = True,
    ) -> None:
        from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy

        teacher_cls = _get_upgraded_teacher_class() if use_upgraded_plant else PIDWaterResetPolicy
        self.use_upgraded_plant = bool(use_upgraded_plant)
        self.teacher = teacher_cls(building_meta_data, action_spec)
        self.model = MLPNumpyModel.load(model_path or Path(__file__).with_name("zone_mlp.npz"))
        self.encoder = ZoneMLPFeatureEncoder(
            building_meta_data, feature_version=self.model.feature_version
        )
        self.encoder.reset()
        self.prediction_steps = 0
        self.fallback_steps = 0

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        baseline = self.teacher.get_action(obs)
        try:
            feats = self.encoder.transform_step(np.asarray(obs, dtype=np.float64))
            pred = self.model.predict(feats)
        except (ValueError, FloatingPointError):
            self.fallback_steps += 1
            return baseline

        continuous = np.asarray(baseline["continuous_action"], dtype=np.float32).copy()
        continuous[self.encoder.action_indices] = pred.astype(np.float32)
        out = {
            "continuous_action": np.clip(continuous, -1.0, 1.0),
            "discrete_action": np.asarray(baseline["discrete_action"], dtype=np.int32).copy(),
        }
        if self.use_upgraded_plant:
            out = apply_heating_only_pump_fix(self.teacher.metadata, out)
        self.prediction_steps += 1
        return out
