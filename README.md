# Smart Buildings — INT3405E2_PNQ

Kho mã nguồn và thực nghiệm bài toán **NeurIPS 2026 Smart Buildings** của nhóm **INT3405E2_PNQ** (Nguyễn Quốc Phong — `24021595`, Tạ Đình Nguyên — `24021587`, Trịnh Thiên Quang — `24021611`), môn Học máy (`INT3405E`).

## Phương án chốt nộp và kết quả chính

| Phương án | Vai trò | Thành viên phụ trách | Điểm mô phỏng (10 ca) | Kaggle Public Score | So với PID gốc (`0.07414`) | Notebook nộp độc lập (`Internet: Off`) |
| --- | --- | --- | ---: | ---: | ---: | --- |
| **Bản 25 — Thermal Control (RLS + cây hồi nhiệt + tối ưu thiết bị)** | **Bản chính (#1)** | Trịnh Thiên Quang | `0.006912`* | **`0.00952`** | `-87.16%` | [`25_submit_thermal_control.ipynb`](notebooks/thermal_control/25_submit_thermal_control.ipynb) |
| **Ridge V7.1 — Bù nhiệt 1 bước On-Policy + MPC làm mát** | **Bản thứ hai (#2)** | Nguyễn Quốc Phong | `0.007009` | **`0.00959`** | `-87.06%` | [`13_submission_ridge_v71_unified.ipynb`](notebooks/ridge/08_ridge_v71_unified/13_submission_ridge_v71_unified.ipynb) |
| **Thermal Boosting V6 — Tổ hợp LGBM Huber + HGB L2** | Đối chứng nhánh cây | Tạ Đình Nguyên | `0.007530` | `0.01019` | `-86.26%` | [`30_submission_thermal_boosting_v6.ipynb`](notebooks/boosting/30_submission_thermal_boosting_v6.ipynb) |

*\*Bản 25: trung bình 10 kịch bản phát triển gồm 5 ca mô phỏng lại trực tiếp, 1 ca trùng đủ 8.640 lệnh (`denver_6`) và 4 ca tính lại điện quạt/máy nén; bản 24 đạt `0.006985` mô phỏng và `0.00958` Kaggle.*

## Ranh giới mã nguồn và cấu trúc thư mục

- **Thành phần kế thừa từ Starter Kit cuộc thi:** `smart_buildings/smart_control/` (simulator & reward), `smart_buildings/baselines/` (`TransferPolicy`, `pid_water`), `smart_buildings/buildings/`, `weather/`, `training_scenarios/`, `smart_buildings/evaluate.py`, `score_leaderboard.py`, `check_scales.py`.
- **Mã lõi điều khiển & học máy do nhóm xây dựng (`smart_buildings/learning/`):**
  - *Thu dữ liệu:* `rollout_dataset.py`
  - *Giai đoạn 1 (PID + 3 nhánh):* `zone_baseline.py`, `plant_tuning.py`, `zone_mlp.py`, `zone_boosting.py`
  - *Giai đoạn 2 (Nền Adaptive):* `adaptive_plant_policy.py`, `direct_reward_optimizer.py`, `adaptive_ridge.py`, `adaptive_boosting_v3.py`, `adaptive_distillation.py`
  - *Giai đoạn 3 (Nhận dạng nhiệt RLS & bù phần dư):* `thermal_load_policy.py`, `thermal_ridge.py`, `thermal_boosting_v4.py`
  - *Giai đoạn 4 (Lịch vắng, hồi nhiệt, MPC & Bản 22–25):* `vacancy_aware_thermal_policy.py`, `aligned_band_policy.py`, `deep_heating_recovery_policy.py`, `thermal_v6.py`, `thermal_v7_econ.py`, `thermal_v7_mpc.py`, `thermal_boosting_v6.py`
  - Các module còn lại trong `smart_buildings/learning/` cùng `scripts/` và `experiments/` lưu các thử nghiệm đối chứng, kiểm tra vật lý và phương án bị loại được phân tích trong báo cáo.
- **Notebook thực nghiệm và nộp bài (`notebooks/`):** xem mục lục chi tiết tại [`notebooks/README.md`](notebooks/README.md) — phân theo 5 thư mục [`shared/`](notebooks/shared/README.md), [`thermal_control/`](notebooks/thermal_control/README.md), [`ridge/`](notebooks/ridge/README.md), [`boosting/`](notebooks/boosting/README.md), [`mlp/`](notebooks/mlp/README.md).
- **Kiểm thử tự động (`tests/`):** kiểm tra ánh xạ phòng–AHU, nhất quán xuất `.npz`, miền lệnh `[-1, 1]`, khởi tạo lại trạng thái và đường ống đóng gói notebook (`pytest`).

---

Các phần bên dưới giữ nguyên tài liệu gốc của Starter Kit mô tả simulator và giao diện cuộc thi.

# Smart Buildings Foundation Model Competition — Starter Kit

Develop a single control policy that operates the HVAC systems of commercial
buildings across a range of layouts and weather conditions, deciding when to
run each air handler and the hot-water pump, setting their temperature and
pressure setpoints, and dividing the resulting air between zones to jointly
minimize energy cost and carbon emissions while maintaining occupant comfort.

![The controlled building and its HVAC equipment](images/device_locations.png)

The evaluation spans **6 buildings × 5 weather regimes = 30 scenarios**. A
submission is one policy that must generalize across all of them.

The competition runs on Kaggle. For the rules, the leaderboard, the submission
template and how to enter, see the competition page:
**<https://www.kaggle.com/competitions/neurips-2026-smart-buildings/>**

## Task

**Action (hybrid, per step):** for each air handler and the hot-water pump, a
discrete on/off run command plus continuous supply-air temperature, static
pressure and recirculation setpoints (and supply-water temperature and
differential pressure for the pump); and for each VAV box, a damper position and
a reheat valve position. Actions are normalized to `[-1, 1]` (continuous) and
`{0, 1}` (discrete). For a building with `K` air handlers and `V` zones, the
discrete action has shape `K+1` and the continuous action has shape `3K+2+2V`.

The air handler picks one supply-air temperature for every zone it serves, so
the per-zone dampers and reheat valves are the only place a per-zone decision
can be made. Ventilation floors are enforced by the simulator: a running air
handler holds a minimum static pressure and cannot recirculate more than 70%,
and every damper is floored at 10% open, so "close everything" is not available
as an energy strategy.

**Observation (per step, length scales with the building):**
- Per zone: air temperature, current heating/cooling setpoints, damper position, reheat valve position, airflow setpoint
- Per air handler: supply-air temperature, static pressure, airflow (sensed + setpoints), recirculation, cooling-request count, fan run status
- Hot-water system: supply water temperature (sensed + setpoint)
- Building-level occupancy count and comfort-schedule flags (in comfort mode now / soon)
- Outside air temperature
- Time of day and day of week (cyclically encoded)

**Reward (per step):** a weighted trade-off of occupant productivity/comfort
minus energy cost minus carbon emissions (weights 0.6 / 0.2 / 0.2).

Because the number of air handlers and zones differs per building, both the
observation and action vectors change shape per building — there is no fixed
input/output layout to memorize. Your policy also receives a **building
metadata** dict at construction time (action indices, observation field names,
zone-to-AHU assignment, floor plan, schedule, normalization constants) so it
can adapt to each building's structure.

![Buildings differ in floor plan, zone count, and air-handler assignment](images/floorplan_variability.png)

Each building is partitioned into zones served by a handful of air handlers, and
the partition differs from building to building — the policy must infer the
right control strategy from structure and live observations rather than recall
fixed setpoints. A single day's rollout tracks zone temperatures against the
comfort band, the per-step reward, and occupancy:

![One day of a rollout: temperatures, reward, and occupancy](images/overview.png)

## Layout

```
smart_buildings/
  smart_control/            # the building simulator (environment, simulator, reward, models, proto, utils)
  baselines/                # reference policies you are scored against
  buildings/                # the 6 building definitions the set is built from
  weather/                  # weather presets (6 recorded stations; the set uses 5)
  training_scenarios/       # 30 generated scenarios (building × weather), each with config.gin
  run_floor_generator.py    # sample new building configs
  run_scenario_generator.py # building × weather -> runnable scenarios
  run_environment.py        # load one scenario, inspect its spaces, smoke-test it
  evaluate.py               # test YOUR policy on scenarios (env loading, rollout, POLICY_MAP)
images/                     # figures used in this README
```

## Install

```bash
pip install -e .
```

## Quickstart

```bash
# 1. Look at one scenario: its action/observation spaces and a quick rollout
python -m smart_buildings.run_environment --building building_train_1 --weather fairbanks_1

# 2. Evaluate the starter policy on all 30 scenarios
python -m smart_buildings.evaluate
```

That runs `transfer`, the starter policy in
`smart_buildings/baselines/transfer_policy.py`. As shipped it returns the zero
action every step, so the evaluator works out of the box and you have a running
shape to edit. **That file is where you write your policy.**

The 30 scenarios are 6 buildings against 30 weather strips, paired so that each
building sees one strip per station and no strip is used twice. Strips are named
`<station>_<n>` for the five stations in the set — `fairbanks`, `denver`,
`atlanta`, `phoenix` and `singapore` — so `fairbanks_1`, `phoenix_6`, and so on.
A sixth station, `minneapolis`, still ships as generator input, but no shipped
scenario uses it. `training_set.yaml` is what defines the set.

Each strip replays a different 30-day window of recorded 2023 hourly station
data, which is 8,640 steps at the five-minute timestep. Every step is scored;
there is no warm-up period. There is no synthetic weather option. Buildings
differ in envelope construction as well as in geometry, so two buildings under
the same station still behave differently.

The pairing is listed in `smart_buildings/training_set.yaml`. Not every
building/strip combination exists, so check what a building has with
`ls smart_buildings/training_scenarios/building_train_1`.

## Writing your policy

**Edit `smart_buildings/baselines/transfer_policy.py`.** It carries the full
interface contract in its module docstring — action layout, observation layout,
what each setpoint physically does, and the traps. Read that first;
it is the reference, not this section.

A policy is a plain Python class with two methods. No base class, nothing to
subclass:

```python
class TransferPolicy:
    def __init__(self, building_meta_data, action_spec):
        # building_meta_data: dict with action indices, observation field names,
        #   zone-to-AHU assignment, floor plan, schedule, normalization stats, ...
        # action_spec: the hybrid action spec for this building
        ...

    def get_action(self, obs) -> dict:
        # return {"continuous_action": np.float32[3K+2+2V],
        #         "discrete_action":   np.int32[K+1]}
        ...
```

Keep the class name and you need change nothing else — it is already registered
in `POLICY_MAP`. Rename it, or add a second policy, and register it there under
whatever key you want to pass to `--policies`.

Two things worth repeating from the docstring. **The continuous action is
interleaved**, `[temp_0, pressure_0, recirc_0, temp_1, ...]` with the two
water-system entries appended and the zone entries after those. Read
`building_meta_data["temp_indices"]`, `["pressure_indices"]`,
`["recirculation_indices"]`, `["water_indices"]` and `["zone_action_indices"]`
rather than assuming offsets. A policy that hardcodes the layout looks like it
works and quietly drives the wrong actuator.

And **the zero action is not the off action.** Zero is the middle of each
normalised range, so a slot you never write is a half-open damper, not a shut
one. Write every slot you care about, including the ones you want at rest.

### Evaluate your policy

```bash
# One scenario, full 30-day episode
python -m smart_buildings.evaluate --policies transfer \
    --buildings building_train_1 --weathers fairbanks_1

# All 30 scenarios
python -m smart_buildings.evaluate --policies transfer

# Smoke test: one day, fast, NOT comparable to the baselines
python -m smart_buildings.evaluate --policies transfer \
    --buildings building_train_1 --weathers fairbanks_1 --steps 288
```

The `--steps` default is 8640, the full 30-day episode, which is the length
`baseline_returns.json` was run at. Pass a shorter horizon only for a smoke
test: short horizons skip eco-setback periods and flatter schedule-aware
policies. Never compare returns taken at different step counts — a shorter
episode is less negative, so a weaker policy can look better.

This writes `smart_buildings/results/<building>/<weather>/<policy>/summary.json`
(plus charts and time series) for every scenario.

## Generating more training data

### Export observation/action rollouts

For a ready-to-import Kaggle collection notebook and shared source packaging,
see [notebooks/README.md](notebooks/README.md) and
[`02_collect.ipynb`](notebooks/shared/02_collect.ipynb).

Train a portable zone-action Ridge baseline from the saved collection output
with [`03_train_baseline.ipynb`](notebooks/ridge/01_ridge_zone/03_train_baseline.ipynb). It includes
fit-only preprocessing, temporal imitation diagnostics, model export/reload and
optional simulator comparison against `pid_water` on reserved buildings.

Pass `--save-rollouts` to evaluate and collect training data in the same run.
Recording is off by default and does not change the policy or reward calculation.
Use a fresh results directory for each dataset version: reusing one overwrites
matching outputs, and a run without recording does not delete older rollout files.

```bash
# Small pipeline check; 288 steps is not a full training/evaluation episode.
python -m smart_buildings.evaluate --policies pid_water \
    --buildings building_train_1 --weathers fairbanks_1 --steps 288 \
    --save-rollouts --results-dir results/collect_smoke
```

Each scenario/policy directory receives two additional files:

- `rollout.npz`: numeric arrays, readable without pickle.
- `rollout_metadata.json`: schema version, array shapes/dtypes, building/weather,
  policy, requested/actual step counts, observation names, action device ordering,
  zone/AHU assignments, normalization constants and best-effort source provenance.
  `git_commit` and `git_dirty` are `null` if Git is unavailable (e.g. uploaded source
  on Kaggle); hashes of the evaluator and scenario Gin config are also recorded.
  A dirty Git revision does not identify an exact source snapshot: retain the
  source used to generate the dataset separately.

For `T` executed steps, arrays are:

| Key | Shape | Meaning |
| --- | --- | --- |
| `observations` | `(T, observation_size)` | Copy of the policy input before action |
| `continuous_actions` | `(T, continuous_action_size)` | Validated float32 commands in `[-1, 1]` |
| `discrete_actions` | `(T, discrete_action_size)` | Validated int32 commands in `{0, 1}` |
| `rewards` | `(T,)` | Float64 reward after the corresponding action |
| `step` | `(T,)` | Zero-based episode step |
| `terminated`, `truncated` | `(T,)` | Environment completion flags after action |

The step limit itself does not set the environment's `truncated` flag;
`stopped_by_step_limit` in metadata distinguishes that case. Next observations
are not stored. Commands are captured before the simulator applies actuator
floors, so they may differ from actuator positions observed at the next step.

```python
import json
from pathlib import Path
import numpy as np

episode = Path("results/collect_smoke/building_train_1/fairbanks_1/pid_water")
metadata = json.loads((episode / "rollout_metadata.json").read_text(encoding="utf-8"))
with np.load(episode / "rollout.npz", allow_pickle=False) as rollout:
    observations = rollout["observations"]
    continuous_actions = rollout["continuous_actions"]

# Resolve sensor/action columns using metadata; widths vary across buildings.
field_names = metadata["building_metadata"]["observation_field_names"]
zone_actions = metadata["building_metadata"]["zone_action_indices"]
```

On Kaggle use `--results-dir /kaggle/working/collected`, save the notebook version
with its output, then attach that output to a training notebook. This option
collects data; it does not train a model or submit a policy. The team's split is
in `configs/local_cv_splits.yaml`: collect training data from buildings 1, 2, 4,
5 and reserve 7, 8 for validation. The evaluator does not read that split file
automatically, so pass the appropriate `--buildings` filters. Building/weather
identifiers in metadata are for auditing, not inference features. Only merge
episodes after extracting a consistent per-zone feature schema.

### Generate additional buildings

Building generation is procedural, so you can sample as many additional
buildings and scenarios as you like during development (the held-out evaluation
buildings come from the same generator and ranges).

```bash
# Sample new buildings from seeds 500-509 as YAML + PDF previews. Seeds whose
# floor plan has a zone below 20 m2 are skipped and listed at the end.
python -m smart_buildings.run_floor_generator --start-seed 500 --count 10

# Turn buildings × weather strips into runnable scenarios
python -m smart_buildings.run_scenario_generator \
    --buildings building_0500 building_0501 --weathers fairbanks_1 phoenix_6

# Inspect / plot a generated scenario
python -m smart_buildings.run_environment --building building_0500 --weather fairbanks_1
python -m smart_buildings.run_scenario_generator --plot building_0500 fairbanks_1
```

Naming `--buildings` or `--weathers` takes the **cross product** of the two
lists. Running `run_scenario_generator` with no arguments instead rebuilds the
30 shipped pairs from `training_set.yaml`.

Two things to know about what you generate:

- **Construction.** Each generated building gets its own `materials:` block,
  drawn the same way the shipped six were: six envelope properties sampled
  independently and stratified across the batch. See
  `smart_control/utils/materials.py` for the ranges and the reasoning. Pass
  `--no-materials` to fall back to one default construction.
- **Air handler count.** `num_ahus` in the YAML is a floor, not the answer. The
  scenario generator raises it to `ceil(zones / 10)`, so the footprint decides
  the count. The default footprint ranges are larger than the shipped six, so
  a generated building can carry more air handlers than any shipped one — and
  cost proportionally more to simulate. Shrink `width` and `height` in the YAML
  if you want buildings sized like the shipped set.

## Reference baselines

`POLICY_MAP` in `evaluate.py` ships five policies besides `transfer`, so you can
see what you are competing against:

| key | what it does |
| --- | --- |
| `bang_bang` | per-air-handler on/off around the comfort band |
| `fixed_setpoint` | one comfort band around the clock, no eco setback |
| `pid` | proportional control, fan pressure scaled by control effort |
| `pid_water` | `pid`, plus modulating reheat and a demand-driven hot water reset |
| `all_off` | never runs any equipment |

Run any of them with `--policies`, e.g. `--policies pid bang_bang`.

The first four are scored alongside your policy as a reference range. `all_off`
is provided so you can see what an unconditioned building costs; it is kept out
of that set because a policy that never runs the plant is not a controller
anyone would write, so it tells you nothing about where a real one stands. See
the comment on `BASELINES` in `score_leaderboard.py`.

There is no learned baseline. Bring your own.

## Scoring

Each scenario reports the policy's **total reward** — the per-step trade-off of
occupant comfort against energy cost and carbon emissions, summed over the
episode.

The leaderboard metric is the **mean absolute error against a target of zero**,
taken over the per-scenario mean per-step reward. **Lower is better.**

The per-step reward is never positive: comfort shortfall, energy cost and carbon
emission are all charges, and nothing is credited. So the absolute value is just
the size of your loss, and zero would mean perfect comfort delivered at no energy
and no carbon cost, which nothing can reach. Treat zero as the ideal and your
score as the distance from it.

The 30 per-scenario values are averaged with equal weight. There is no
per-building or per-weather score: grouping is deliberately avoided, since any
grouping imposes an arbitrary weighting and hides within-group variance.

The baseline returns ship in `baseline_returns.json` at the repo root — the
four baselines run on all 30 shipped training scenarios with 8640-step
(30-day) episodes. They do not enter the metric, which needs no baselines.
`score_leaderboard.py` prints them next to your score as a reference range to
develop against, so you only need to evaluate your own policy. 8640 is the
`--steps` default, so a plain `evaluate` run is already scoreable.
Returns from different episode lengths are not comparable, so scoring is
refused outright if your policy was run at any other step count. Pass
`--baselines self` to read the reference returns from your own results tree
instead, which requires running the four baselines alongside your policy.

The official ranking is computed server-side on Kaggle
(<https://www.kaggle.com/competitions/neurips-2026-smart-buildings/>) over
held-out evaluation buildings, drawn from the same generator and parameter ranges as the shipped
six. Their weather strips are built the same way, from recorded station data,
and none of them is a strip shipped here. So your policy has to transfer to
**buildings and weather it has not seen**, rather than memorize the shipped
set.

## Reference file guide

| File | What it does |
| --- | --- |
| `run_floor_generator.py` | Sample building configs (`building_XXXX.yaml` + PDF preview). |
| `run_scenario_generator.py` | Combine buildings × weather into `training_scenarios/` (`config.gin`); can plot a scenario's floor plan and zone map. |
| `run_environment.py` | Load one scenario, print its action/observation spec and metadata, run a short rollout. |
| `evaluate.py` | Evaluate **your** policy (any key in `POLICY_MAP`) on selected scenarios. |
| `score_leaderboard.py` | Turn a results tree into the single leaderboard number, and print the reference baselines beside it. Reads the shipped `baseline_returns.json` by default; `--baselines self` reads those reference returns from your own tree. |
| `baseline_returns.json` | Baseline `total_reward` per training scenario, at 8640-step episodes. Printed by `score_leaderboard.py` as a reference range; it does not enter the metric. |
| `check_scales.py` | Assert every scenario's reward denominators match the expected `c x K`. |

## License / attribution

Apache License 2.0 (see `LICENSE`). Builds on Google's open-source Smart
Buildings Simulator; see `NOTICE`.
