# Notebook 03: zone imitation baseline

User requested notebook 03 after accepting the collection -> shared training ->
validation workflow. Deliver a standalone Vietnamese Kaggle notebook reading the
saved notebook-02 output, not another source upload. Native kernel NumPy trains
an inexpensive Ridge baseline; optional simulator validation uses the existing
separate Python 3.12 runtime. No upload, commit, push or submission in this task.

Agent choice among ranked approaches: Ridge first for speed, portable numeric
artifacts and no extra training dependency; boosting and MLP are later experiments.
Learn damper/reheat per zone. Compose with pid_water for AHU/pump/discrete actions,
clearly documenting that this is a hybrid controller, not a full policy clone.

Verify the collection manifest, episode metadata/arrays/source identities and
train-only buildings 1/2/4/5. Reject smoke-only, ambiguous, partial or mismatched
inputs. Join features/actions by named sensors and zone action indices. Physical
temperatures use metadata normalizers; IDs and rewards are not features. A shared
18-feature zone schema works with different buildings/action widths.

For development use chronological 80/20 within each train episode, keeping all
zones at a timestep together and purging 288 steps before the validation tail.
Fit scaler and Ridge only on the fit portion. Report clipped action MAE/MSE versus
a train-mean predictor. These are temporal imitation diagnostics, not heldout
building/controller scores. Export this fitted diagnostic model without refitting
on its validation tail; full-data refit is deliberately outside this first notebook.

Export weights/scaler/feature schema, standalone learned_zone_policy.py,
validate_policy.py, training_report.json and exact input/code hashes. NumPy NPZ
uses allow_pickle=False and validates schema/shapes/ranges on load. New experiment
IDs prevent accidental mixing of results. Reload predictions must agree.

Optional validation compares the candidate against pid_water in freshly seeded
simulators on building7/fairbanks7 and building8/phoenix4, 8640 steps each. Report
the mean absolute per-scenario mean reward (lower is better, per repository
score_leaderboard.py), exact scenarios/horizon and fallback counts. Short tests
are labeled smoke-only and cannot claim quality or leaderboard improvement.

Local verification: synthetic fixture notebook execution plus real 288-step
teacher observations and real short simulator runs on different building widths.
The user's two full Kaggle episodes are not available locally; do not claim
training/quality validation on them.
