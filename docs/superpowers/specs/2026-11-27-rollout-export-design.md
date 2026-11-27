# Optional rollout export

Approved scope: option 1 in the chat, implemented in `smart_buildings/evaluate.py`.

Add `--save-rollouts`, disabled by default, through the existing CLI call chain.
For each scenario/policy save `rollout.npz` and `rollout_metadata.json` beside
existing evaluation outputs. Capture a copy of the policy input observation and
the validated command before stepping; pair them with the resulting reward and
termination flags. Do not record next observations or alter policy decisions.

NPZ contains numeric arrays only, readable with `allow_pickle=False`: observations,
continuous_actions, discrete_actions, rewards, terminated, truncated, step.
Metadata describes dimensions, observation names, device/action ordering, zone/AHU
mapping, normalization, scenario, policy, requested/actual steps and best-effort
Git provenance. Building/weather names are audit metadata, not model features.
Validate alignment, shapes, finiteness and action ranges before writing.

Alternatives considered: a separate collector is extensible but unnecessary for
the first dataset; notebook-only logging duplicates shared code. Keep the chosen
export in the evaluator and document CLI use plus loading from Kaggle.

Verify buffer copying, pre-action alignment, early termination/truncation, empty
runs, malformed data rejection, metadata serialization and default-off behavior.
Run real simulator smoke tests with export off/on and compare rewards.

Work in the current checkout on `codex/save-rollouts`; preserve existing journal
edits. No training notebook, model training, upload, commit or submission in scope.
