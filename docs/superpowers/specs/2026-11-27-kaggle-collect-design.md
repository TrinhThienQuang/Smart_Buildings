# Kaggle collection starter

Scope accepted in chat: prepare the shared source package and `02_collect.ipynb`
for Kaggle, using the evaluator committed at
`56de23fcbaa20c066c1687a8954694f1ddead1b7`. No model training or competition
submission in this step. Do not claim execution on Kaggle from local verification.

Use a Python standard-library packager to archive the runtime files from an
immutable Git revision, not the working directory. Include source, building and
weather data, shipped scenarios, split config, dependency metadata and licenses.
Add a manifest with commit and file hashes. Exclude environments, Git internals,
results, artifacts and unrelated files. Output under ignored `artifacts/kaggle/`.

The notebook is self-contained, with normal Python cells and Vietnamese guidance.
It accepts a source ZIP or the extracted dataset tree, verifies the expected
commit and file hashes, and copies into a writable project directory. Use CPU,
check Python/dependency compatibility and make dependency installation opt-in.
Default to a 288-step smoke collection. Full 8640-step collection is opt-in and
uses only train pairs from buildings 1/2/4/5; never fit on 7/8. Validate NPZ,
metadata, source identity and reward alignment; summarize occupancy and label
variation. Save a collection manifest, labeling smoke-only output clearly.

Re-running the notebook may reuse only an already verified matching episode;
reject stale/incomplete output instead of mixing dataset versions. Keep smoke
and full train outputs separate. Explain upload, attachment and version sharing.

Verify packaging against a temporary Git repository, notebook helpers with small
fixtures, and execute the actual notebook cells locally against a packaged source
snapshot for a 288-step smoke. Include both ZIP/extracted-source checks. Preserve
the existing evaluator; create work on `codex/kaggle-collect`.
