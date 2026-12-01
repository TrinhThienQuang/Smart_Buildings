# Kaggle Collection Starter Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans for these tasks. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Deliver a versioned source ZIP and an upload-ready collection notebook.
**Architecture:** Git-snapshot packager plus a self-contained notebook that
validates source/data and calls the existing evaluator in a subprocess.
**Tech Stack:** Python 3.12 standard library, NumPy/pandas already in the project.
**Spec:** `docs/superpowers/specs/2026-11-27-kaggle-collect-design.md`

## Global Constraints

- Source snapshot: `56de23fcbaa20c066c1687a8954694f1ddead1b7`.
- No change to evaluator/model behavior; no new runtime dependency.
- Smoke first (288 steps); full collection (8640 steps) opt-in, train buildings only.
- Kaggle output under `/kaggle/working`; accept extracted source or ZIP input.
- No commit/push/upload/submission unless required to fulfill a later instruction.

## Review Focus

- Source package must not silently include working-tree edits or local outputs.
- Missing, ambiguous, tampered or wrong-version inputs must fail clearly.
- ZIP extraction must remain inside its temporary extraction root.
- Existing output must match source, scenario, policy and horizon before reuse.
- Smoke-only data must not be marked as a completed training dataset.

### Task 1: Source packaging and notebook

**Files:** `scripts/build_kaggle_source.py`, `notebooks/02_collect.ipynb`,
`tests/test_kaggle_collect.py`.
**Interfaces:** `build_bundle(repo, revision, output)` creates ZIP with
`smart-buildings-source/source_manifest.json`; notebook source helpers discover,
verify and copy it; rollout helpers validate and collect episodes.

- [x] Write failing packaging/helper tests; run unittest and confirm missing feature.
- [x] Implement snapshot packager and notebook parameters, helpers, setup, smoke,
  inspection, optional full collection and collection manifest.
- [x] Run helper tests; build the actual snapshot ZIP; execute notebook cells locally.

### Task 2: Team handoff and verification

**Files:** `notebooks/README.md`, root `README.md`, this progress record.
**Interfaces:** Source ZIP and notebook delivered as separate upload inputs.

- [x] Document upload, source/data version distinction, dependency setup and sharing.
- [x] Review the change and run relevant checks; record exact evidence and limitations.

## Progress

- Created branch `codex/kaggle-collect`; existing checkout was clean.
- Kaggle connector/CLI is unavailable; prepare local deliverables and concrete import steps.
- Use standard-library unittest; notebook cells are normal Python so local execution
  does not require installing Jupyter/nbclient.
- User chose manual upload; no Kaggle upload, account action or submission performed.
- Built ZIP from pinned commit: 293 runtime files, 1,941,566 bytes;
  SHA-256 `5bdefe921686fc023082fbbc171a696b0fec7eb7626198bfef11a3633c16d6ef`.
- All 16 focused tests pass. ZIP file hashes verified; notebook's code parses and
  contains no saved execution output.
- Final full suite: 110 tests passed in 108.721 seconds (eight existing test modules
  and both rollout/collection test files). `git diff --check` passed.
- Executed every code cell locally from a fresh dataset output directory, using
  the actual ZIP: 288 steps, observations `(288, 352)`, continuous actions
  `(288, 92)`, total reward `-0.014595494139939547`. Full collection stayed disabled.
- Review found an output reuse provenance gap. Added immutable full-source identity
  guard plus two regression tests; follow-up review reports no remaining issue.
- Limits: local Python 3.12 verification only; Kaggle environment/install path and
  8640-step full collection have not been executed. Smoke occupancy is zero, so
  the smoke episode is a pipeline check rather than a useful training dataset.
