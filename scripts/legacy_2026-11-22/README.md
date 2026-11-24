# Legacy toolchain (superseded 2026-11-22)

These are the project's original implementations, kept for reference. The live scripts at
`scripts/` now delegate to the `kagglekit` package installed from
`C:/Users/GEM07/OneDrive/Desktop/kaggle-template`.

Differences: kagglekit's audit also checks `final_selection/manifest.json` (selected and
retired files), writes `experiments/AUDIT_<date>.json`, and reports duplicate submission
groups; its preflight validates one or more CSVs against `sample_submission.csv`.

`scripts/build_index.py` and `scripts/check_project.py` stay project-specific and are NOT
delegated: the index encodes this campaign's public-score and candidate-count columns, and
check_project carries the 56-file submission sweep and the root-copy check.
