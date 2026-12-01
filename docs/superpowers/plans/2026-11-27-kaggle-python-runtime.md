# Kaggle Python Runtime Fix Implementation Plan

> Execute inline with superpowers:executing-plans. User requested the fix after
> the proposed Python 3.12 subprocess approach; no additional approval gate.

**Goal:** Run the pinned evaluator when the notebook kernel is Python 3.13.
**Design:** Keep source and NumPy/Numba pins unchanged. Select an explicit Python
3.12 runtime, or reuse the existing 3.12 kernel. With installation opted in,
bootstrap a separate 3.12 venv using uv; downloads require Internet. Without it,
fail clearly without changing packages. Probe packages and run the evaluator in
the selected interpreter. Parent NumPy/pandas only inspect numeric output.
Record both environments and refuse reuse across different evaluator environments.
Temporary runtimes/caches stay outside /kaggle/working outputs.
**Alternatives:** Upgrade all pins for 3.13 (requires new compatibility validation),
or collect locally (fallback, does not fix Kaggle collection). Chosen by agent:
3.12 subprocess, following the recommended approach and user's request to fix.
**Files:** notebooks/02_collect.ipynb, tests/test_kaggle_collect.py,
notebooks/README.md. Existing source ZIP remains valid.

- [x] Add regression tests for a 3.13 kernel selecting a 3.12 child, offline setup
  guidance, wrong child Python, dependency mismatch and immutable runtime identity.
- [x] Observe failures, implement notebook runtime helpers and route collection/
  provenance to the selected interpreter.
- [x] Run focused/full tests and actual 288-step collection locally. Exercise uv
  setup with a controlled external-command boundary; report download/Kaggle limits.
- [x] Review the fix and document exact re-import/run steps for the user.

## Evidence and decisions

- Screenshot: Kaggle Python 3.13.18 fails before package checks; local verified
  runtime Python 3.12.10. Numba 0.60 supports Python <3.13.
- Preserve manual upload preference. No browser/account actions, push or upload.
- Four regression cases failed before helper implementation (missing functions),
  then passed. 22 focused tests now pass, including a real temporary 3.12 venv
  behind a controlled external-download boundary and legacy-data reuse rejection.
- Every notebook code cell executed locally against the source ZIP, fresh output
  `local-smoke-runtime-56de23f`: 288 steps, reward -0.014595494139939547,
  observations (288,352), continuous actions (288,92). Full collection disabled.
- Runtime and kernel/inspection versions are recorded separately. Evaluator
  environment identity is immutable once output is bound.
- Limits: no Python 3.13 executable locally, no actual uv download/install or live
  Kaggle execution. Kernel-3.13 selection is simulated while child probes/venv and
  the 288-step evaluator run are real. Kaggle installation still needs Internet.
- Independent runtime review: no critical/important issues. Deferred minor:
  identity tracks Python and direct dependency pins, not transitive distributions;
  this matches the existing dependency manifest scope. Transitive updates can
  still affect reproducibility even when all recorded pins match.
- Final full suite: 116 tests passed in 91.825s. Notebook code cells compile,
  saved cell outputs are empty, and `git diff --check` passes.
