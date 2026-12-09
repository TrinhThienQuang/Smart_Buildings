# Implementation Plan: Thermal Boosting V4 (Physics-Informed Residual-Load GBDT)

- **Date:** 2026-12-09
- **Branch:** `feat/adaptive-boosting` (latest pushed commit: `01a4649`)
- **Owner:** `ngynkybyrd` (Kaggle account: `ngynkibi`, Kaggle CLI 2.2.5 already authenticated via `C:\Users\admin\.kaggle\kaggle.json`)
- **Local Python executable:** `C:\Users\admin\AppData\Local\Python\pythoncore-3.14-64\python.exe`

---

## 1. Verified Context & Benchmarks (Gen-1 -> Gen-3)

| Generation / Policy | Member | Holdout 10 MAE | Kaggle Public LB | Reference / Artifact |
| :--- | :--- | :---: | :---: | :--- |
| Gen-1 `pid_water` | Baseline | `0.05555` (`0.05907` s42) | `0.07414` | `pid_plus.py` |
| Gen-1 `Boosting V1` (`pid_water`) | `ngynkybyrd` | — | `0.07506` | `zone_boosting.py` |
| Gen-2 `AdaptivePlantPolicy` (Anchor) | Quang | `0.019837` | `0.02128` | `a4b5ef33...` / `1b243673...` |
| Gen-2 `Boosting V2` (`LoadMargin + ColdGated HGB`) | `ngynkybyrd` | `0.01932` | `0.02157` | `#59351631`, `adaptive_contextual.py` |
| Gen-2 `Boosting V3` (`Frozen Plant + ColdGated LGBM`, 20 scen) | `ngynkybyrd` | `0.019776` | **`0.02127`** | `#59511514`, `adaptive_boosting_v3.py`, NB `18/19/20` |
| Gen-2 `MLP V5` (`Frozen Plant`, 20 scen) | Quang | `0.01958` | `0.02122` | `origin/feat/mlp` |
| Gen-2 `Adaptive Ridge V4.1` (`Frozen Plant`, 20 scen) | Phong | — | `0.02120` | `#59504466`, `origin/feat/ridge-v4` |
| **Gen-3 `FastThermalLoadPolicy` (`thermal_teacher`)** | Quang | **`0.009628`** | **`0.01269`** | `#59393758`, `teacher_config_sha256 = fa9cb19985479d6fc61f8491b01499bd36725c81c6d972d89b7f52acd97913a6` |
| **Gen-3 `Thermal Ridge V5-B` (`v5b_res_4way_s100_d075`)** | Phong | **`0.009571`** (10/10 wins) | **`0.01261`** | `#59556643`, `fmongnguyn/thermal-ridge-submit` (Val MAE `0.01333K`, Val $R^2 = 0.503$) |
| Gen-3 Latest Team Best (Quang) | Quang | — | **`0.01028`** | `#59538193` (not yet pushed to GitHub) |

---

## 2. Shared Gen-3 Rollout Input (Ready on Kaggle — Zero Collection Time!)

- **Kaggle Kernel Input:** `fmongnguyn/collect-thermal-rollouts` (`COMPLETE`, Private — accessible to `ngynkibi` via `kernel_sources: ["fmongnguyn/collect-thermal-rollouts"]`)
- **Output layout under `/kaggle/input/.../collected_thermal_train/`:**
  - `collection_report.json` (`num_scenarios: 20`, `steps: 8640`, `seed: 42`, `mean_score: 0.008627`, `mean_residual_mae_k: 0.015804`, `mean_residual_rmse_k: 0.050962`)
  - `teacher/best_config.json` (same 28-param `TEAM_ADAPTIVE_V1_CONFIG`, `teacher_config_sha256: fa9cb19985479d6fc61f8491b01499bd36725c81c6d972d89b7f52acd97913a6`)
  - 20 train scenarios (`buildings 1, 2, 4, 5` x 5 weathers, ZERO holdout leakage):
    - `<building>/<weather>/thermal_teacher/rollout.npz` (`observations`, `continuous_actions`, `discrete_actions`, `rewards`)
    - `<building>/<weather>/thermal_teacher/rollout_metadata.json` (`building_metadata`, `policy_key = "thermal_teacher"`, `num_steps = 8640`)
    - `<building>/<weather>/thermal_teacher/thermal_residuals.npz`:
      - `zone_ids`: sorted `VAV_*` matching encoder zone order
      - `r_free_target`: `(8640, n_zones)` float32, clipped 2-step free-response residual `one_plus_bg[:-2] * (temp_k[2:] - pred_t2_k[:-2])`
      - `valid_mask`: `(8640,)` bool (`model_updates >= 12` and finite; `8,493,850` total valid fit rows across 20 episodes)
      - `temp_k`, `pred_t2_k`, `one_plus_bg`, `model_updates`, `min_model_updates`, `clip_target_k`
- **Reference extracted code from Phong's notebooks** (already cached locally for exact `FastThermalLoadPolicy` parity if needed):
  - `C:\Users\admin\.gemini\antigravity\brain\91c1806a-87bd-4c67-88e0-d2ed4c0e7eb3\scratch\thermal_full\submit\thermal-ridge-submit.extracted.py` (lines 812–1498 contain `AdaptivePlantPolicy`, `ThermalLoadPolicy`, `FastThermalLoadPolicy`, `THERMAL_TEACHER_CONFIG`).

---

## 3. Core Architecture for Thermal Boosting V4

### Why Residual-Load Boosting Beats Both Gen-2 Direct Trees & Gen-3 Thermal Ridge
1. **No valve chatter:** Unlike Gen-2 `lgbm_direct` (which quantized damper/reheat commands directly and suffered `+10.6%` micro-oscillations in hot/mild weather), V4 predicts a single physical scalar **`r_free_hat` (Kelvin)** and injects it into `free_for_alloc = clip(free + residual_scale * clip(r_hat, -max_delta_k, max_delta_k), temp - 10, temp + 10)` **before** `FastThermalLoadPolicy._allocate()` solves the continuous physical cost optimization.
2. **Residual is purely nonlinear:** Online RLS already removes linear dynamics `a*dT + b*dq + c`. Remaining error `r_free` is driven by nonlinear interactions (occupancy arrival/departure jumps, thermal mass inertia, `oat - zone_T`, `temp - supply`, inter-zone AHU coupling) where global Ridge scored $R^2 = 0.327$ (`-5.2%` MAE vs zero!) and 4-way Ridge plateaued at $R^2 = 0.503$.
3. **Heavy-tailed residual (`RMSE 0.051K >> MAE 0.0158K`):** LightGBM with **Huber loss** (`objective="huber"`, `alpha=0.10`) can suppress stochastic convection outliers far better than L2 Ridge.

### Feature Schema: `zone-v4-thermal` (30 strictly causal physical features)
- Inherits all 27 features of `zone-v3-phys` from `smart_buildings/learning/adaptive_boosting_v3.py` (with `_physical_kelvin()` fixing the `~2953C` OAT/SAT bug present in `ZoneFeatureEncoder`).
- Adds **3 occupancy-dynamics features** targeting RLS lag during schedule/occupancy transitions:
  - `est_occupants_norm`: `clip(decode_occupant_count(num_occupants) / 20.0, 0.0, 2.0)`
  - `delta_occupants_1step`: 5-min change in `est_occupants_norm`
  - `delta_occupants_6step`: 30-min change in `est_occupants_norm`
- Strict online (`transform_step`) vs batch (`transform_episode`) parity verified to `atol=1e-12`, with `reset()` clearing 7-step `deque` buffers.

### Pure-NumPy Compiled 1-Output Forest (`CompiledResidualForestV4`)
- Single flat forest (`allow_pickle=False`, zero `sklearn`/`lightgbm`/`torch` imports at inference — twice as fast as 2-output V3!).
- Stores `feature_version`, `feature_names`, `backend`, `objective`, `max_delta_k`, `min_model_updates=12`, and compiled flat node arrays.
- Verified `max_abs_diff < 1e-4` against trained sklearn/LightGBM predictor + exact reload parity.

### Training Suite (Notebook 21: `notebooks/21_train_thermal_boosting_v4.ipynb`)
- Input: `fmongnguyn/collect-thermal-rollouts` ONLY (`Accelerator: None (CPU)`, `Internet: Off`).
- Split: temporal `80/20`, `purge_steps=288`, `stride=2`, filtered by `valid_mask` (`~4.25M` fit rows / `~1.11M` val rows), unweighted.
- Train 3 models in one ~6–10 min CPU run:
  1. `thermal_boosting_lgbm_l2.npz` (`LightGBM`, `objective="regression"`, `n_estimators=350`, `lr=0.05`, `num_leaves=31`, `max_depth=6`, `min_child_samples=300`, `reg_lambda=20.0`, `subsample=0.8`, `colsample_bytree=0.8`)
  2. `thermal_boosting_lgbm_huber.npz` (`LightGBM`, `objective="huber"`, `alpha=0.10`, same regularization)
  3. `thermal_boosting_hgb_l2.npz` (`HistGradientBoostingRegressor`, `loss="squared_error"`, `max_iter=350`, `max_leaf_nodes=31`, `max_depth=6`, `min_samples_leaf=300`, `l2_regularization=20.0`)
- Report Val MAE, Val RMSE, Val $R^2$, MAE reduction % vs zero baseline (compare directly against Phong's Ridge `Val MAE 0.01301K` / `R² 0.505`), SHA-256, and Top Feature Split Counts.

### Validation Suite (Notebook 22: `notebooks/22_validate_thermal_boosting_v4.ipynb`)
- Input: `neurips-2026-smart-buildings` + `ngynkibi/21-train-thermal-boosting-v4` (`CPU`, `Internet: Off`, 4 CPU workers `fork` + atomic receipts).
- Evaluate 5 candidates across all 10 holdout scenarios (`buildings 7, 8` x 8640 steps, `seed=42`):
  1. `thermal_teacher` (exact reference `0.009628`)
  2. `lgbm_l2_s100_d075` (`scale=1.0`, `max_delta_k=0.75`)
  3. `lgbm_l2_s075_d075` (`scale=0.75`, `max_delta_k=0.75`)
  4. `lgbm_huber_s100_d075` (`scale=1.0`, `max_delta_k=0.75`)
  5. `hgb_l2_s100_d075` (`scale=1.0`, `max_delta_k=0.75`)
- Output `holdout10_per_scenario.csv`, `holdout10_summary.csv`, `holdout10_report.json` with Score, Comfort, Energy, Carbon, wins/10 vs `thermal_teacher`, worst regression, LOO check, and zero-fallback check.

### Submission (Notebook 23: `notebooks/23_submission_thermal_boosting_v4.ipynb`)
- Pure-NumPy standalone submission (`CPU`, `Internet: Off`, zero `sklearn`/`lightgbm`/`torch` imports).
- Pin winning `MODEL_FILENAME`, `RESIDUAL_SCALE`, `MAX_DELTA_K`, and `EXPECTED_MODEL_SHA256` from NB 22.
- Push via `kaggle kernels push`, verify `submission.parquet` + gateway log, submit via browser UI to `neurips-2026-smart-buildings`, and record Public LB score in `experiments/results_log.md` + `experiments/2026-12-09-thermal-boosting-v4.md`.

---

## 4. Files to Create in the Next Chat
1. `smart_buildings/learning/thermal_boosting_v4.py`
2. `scripts/build_thermal_boosting_v4_notebooks.py`
3. `notebooks/21_train_thermal_boosting_v4.ipynb`
4. `notebooks/22_validate_thermal_boosting_v4.ipynb`
5. `notebooks/23_submission_thermal_boosting_v4.ipynb`
6. `tests/test_thermal_boosting_v4.py` (must verify bit-for-bit parity with `FastThermalLoadPolicy` when `scale=0.0`, online/batch encoder parity `atol=1e-12`, physical °C sanity, 1-output forest roundtrip, leakage guard rejecting buildings 7/8, and zero ML imports in NB 23).
