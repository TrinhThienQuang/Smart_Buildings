# Train Baseline Implementation Plan

> Execute inline with superpowers:executing-plans; user requested creation of the
> previously described notebook. Preserve branch and pending collection work.

**Spec:** docs/superpowers/specs/2026-11-27-train-baseline-design.md
**Goal:** Upload-ready self-contained 03_train_baseline.ipynb and reproducible
portable model/controller artifacts, with optional simulator validation.
**Architecture:** Pure NumPy learning/data helpers embedded in generated notebook;
the optional evaluation reuses source/runtime helpers from notebook02, unchanged.

- [x] Write failing tests for metadata mapping, physical units, fit-only scaling,
  temporal purge, dataset provenance/rejection, model reload and hybrid actions.
- [x] Implement smart_buildings/learning/zone_baseline.py and rollout_dataset.py.
- [x] Build scripts/build_training_notebook.py and notebook03 with input discovery,
  diagnostics, fitting/export/reload, optional closed-loop runner and Vietnamese guide.
- [x] Run actual notebook cells on fixtures/real short rollouts, compare policy
  to teacher in short simulators, and run relevant/full suite.
- [x] Independent review; fix material issues, update notebooks/README.md and
  record verification/limits. No Git integration or external upload.

## Review focus

Sensor/action permutations and unequal building widths; leaking temporal/heldout
data into preprocessing; mislabeled smoke/controller scores; wrong interpreter
or source during optional simulation; output provenance and artifact reload.

## Progress

- Existing working tree has uncommitted notebook02/source-packaging work. Keep
  the existing codex/kaggle-collect branch and preserve those files.
- Source reference56de23f includes pid_water and metadata, but no learned module;
  exported policy code is standalone and carries its own model implementation.
- Seven core contract tests failed before implementation (missing modules), then
  passed. A fixture corruption typo was corrected after it produced malformed
  CSV rather than the intended reward-misalignment case.
- Eight training tests now pass, including execution of all notebook code cells
  on a synthetic two-episode fixture and parity with exported/reloaded policy code.
- Full suite: 124 tests passed in 100.718s. Actual notebook03 execution used a
  real single288-step pid_water rollout in an explicit local debug fixture,
  with episode-horizon and purge overridden only in the ignored test harness.
- Exported policy ran 10 steps on building7/fairbanks7 and building8/phoenix4,
  alongside pid_water (four simulator episodes). All candidate steps used learned
  predictions, with zero fallback. Status smoke_only and candidate-better null.
- Limits: no access to user's two full Kaggle episodes locally, no full8640-step
  controller evaluation, no liveKaggle notebook03 execution or submission.
  Short rollout metrics are debug evidence only, not performance claims.
- Review found an optional weather-path escape that could mislabel a train
  building as heldout. Regraded as material to evaluation integrity despite no
  effect on defaults; regression test reproduced it, then restricted weather to
  one name and scenario path to the selected reserved building. Notebook rebuilt.
- Final verification after fix: 31 focused tests and all125 full-suite tests pass
  (93.192s). Actual notebook integration rerun in run-2, all four simulator
  episodes completed with candidate predictions on all steps and no fallback.
- Generated notebook exactly matches the embedded modules/runner. All code
  parses, no saved execution outputs, and git diff --check passes. No deferred
  review findings. No Git commit/push/upload/submission performed.

## Kaggle run status — 2026-11-28

- User screenshot shows Kaggle Version 2 (`ridge-zone-v1-val2`) still running
  after 26 minutes with the original two simulator-validation pairs.
- The notebook draft is configured for `EXPERIMENT_ID = 'ridge-zone-v1-val10'`
  and ten `VALIDATION_PAIRS`; the Save Version dialog is set to **Save & Run All
  (Commit)** and names the next run Version 3.
- The screenshot shows the dialog before its **Save** button is activated, so
  Version 3 submission and execution are not yet confirmed. No simulator result
  or metric from either live run is available in the evidence so far.
- The intended validation horizon remains 8640 steps per scenario. Expanding
  from two to ten pairs increases the simulator-validation workload; record
  results only after the run completes and its report/CSV outputs are available.
