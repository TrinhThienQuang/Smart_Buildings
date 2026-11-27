# Rollout Export Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Export aligned observation/action/reward training data on demand.
**Architecture:** Optional buffer in the evaluator loop, numeric NPZ writer and
JSON metadata, enabled by one CLI flag forwarded through scenario evaluation.
**Tech Stack:** Python 3.12, NumPy, standard-library unittest; no new dependencies.
**Spec:** `docs/superpowers/specs/2026-11-27-rollout-export-design.md`

## Global Constraints

- Default export off; preserve existing evaluation behavior and outputs.
- Copy inputs/commands before stepping, no next-observation export.
- Per-scenario shape metadata; no pickle/object arrays.
- Preserve existing user journal changes; no commit, push or Kaggle submission.

## Review Focus

- Reused/mutated arrays must not corrupt earlier samples.
- Early termination/truncation must keep final reward and aligned row counts.
- Empty buffers must have explicit two-dimensional feature/action shapes.
- Invalid/non-finite arrays must fail before export files are written.
- Metadata must serialize NumPy scalars and describe actual action ordering.

### Task 1: Optional export and validation

**Files:** modify `smart_buildings/evaluate.py`; create `tests/test_rollout_export.py`.
**Interfaces:** `run_policy(..., *, rollout_records=None)` collects records;
`save_rollout(records, policy_dir, metadata)` validates and writes NPZ/JSON;
`save_rollouts=False` is forwarded through both scenario evaluation functions.

- [x] Write unittest cases for CLI, copies/alignment, early stop, empty buffers,
  NPZ roundtrip and rejection of invalid arrays; run and observe missing-feature failures.
- [x] Implement optional buffer, validated writer, metadata and CLI forwarding.
- [x] Run `.venv/Scripts/python.exe -m unittest discover -s tests -v` and confirm success.

### Task 2: Usage and simulator verification

**Files:** modify `README.md`; use ignored `results/rollout_export_check/` for evidence.
**Interfaces:** documented `--save-rollouts` and stable NPZ/JSON keys from Task 1.

- [x] Document CLI, schema, loading, normalized commands and train/validation split.
- [x] Run real simulator with/without recording, inspect exported arrays/metadata and compare returns.
- [x] Review final diff and rerun relevant checks. Record outcome here; leave changes uncommitted.

## Progress

- Setup: created `codex/save-rollouts`; preserved existing journal edits.
- Ruling: use standard-library unittest because pytest is not installed; avoid adding a dependency.
- Ruling: execute in this checkout as requested, no additional worktree or approval cycle.
- Task 1 complete: 5 new unittest cases pass; observed missing-feature failures before implementation.
- Task 2 complete: README documents export and Kaggle usage. CLI help includes the opt-in flag.
- Existing SimulationTracker regression test also passes (6 relevant tests total).
- Real 288-step `building_train_1/fairbanks_1` runs with export off/on have exactly
  equal total reward `-0.014595494139939547` and identical timeseries. Export has
  observation shape `(288, 352)`, continuous `(288, 92)`, discrete `(288, 5)`.
- Additional 10-step `building_train_8/phoenix_4` validation-only smoke confirms
  different shapes `(10, 283)`, `(10, 71)`, `(10, 4)` and correct action mappings.
- NPZ/metadata roundtrip, finiteness, ranges, row counts and rewards checked by
  ignored `results/rollout_export_check/verify.py`; report in `verification.json`.
- Verification ruling: pandas' default CSV parser introduced differences below
  `1e-16`; `float_precision="round_trip"` restores exact agreement with saved NPZ.
- Fresh read-only reviewer reported no actionable findings. `git diff --check` passes.
- No full 8640-step collection, Kaggle execution or full physics suite run in this change.
- No commit/push. Existing experiment journal edits preserved.

## Integration follow-up — 27/11/2026

The user subsequently requested committing and pushing the changes directly to
`main`. This supersedes the initial no-commit/no-push scope above. Keep the feature
and baseline-journal changes in separate commits; update from `origin/main`, use
fast-forward integration where possible, and do not force-push. Verify all eight
existing test modules together with the new rollout tests before pushing.

Pre-integration verification: all 99 cases from the eight existing `*_test.py`
modules plus the new rollout tests passed (98.933 seconds). The saved simulator
rollout verification was rerun successfully, and `git diff --check` passed.
