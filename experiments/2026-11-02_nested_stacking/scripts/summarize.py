"""Summarize only fully completed outer folds; never treat partial folds as OOF."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = Path(__file__).resolve().parents[1]
RESULTS = EXPERIMENT / "results"
y = pd.read_csv(ROOT / "data" / "train.csv", usecols=["is_fraud"])["is_fraud"].to_numpy(dtype=np.int8)
folds = sorted(int(path.stem.replace("outer", "").replace("_metrics", ""))
               for path in RESULTS.glob("outer*_metrics.json"))
assert folds, "No completed outer folds"
indices, stacked, two, three = [], [], [], []
rows = []
for fold in folds:
    metrics = json.loads((RESULTS / f"outer{fold}_metrics.json").read_text(encoding="utf-8"))
    z = np.load(RESULTS / f"outer{fold}_predictions.npz")
    assert len(z["outer_index"]) == metrics["outer_rows"]
    assert np.isfinite(z["stacked"]).all() and np.isfinite(z["two_repeat"]).all() and np.isfinite(z["three_repeat"]).all()
    indices.append(z["outer_index"])
    stacked.append(z["stacked"])
    two.append(z["two_repeat"])
    three.append(z["three_repeat"])
    rows.append({
        "outer_fold": fold,
        "stacked_auc": metrics["outer_auc"]["stacked"],
        "two_repeat_auc": metrics["outer_auc"]["two_repeat"],
        "three_repeat_auc": metrics["outer_auc"]["three_repeat"],
        **metrics["delta"],
    })
indices = np.concatenate(indices)
stacked = np.concatenate(stacked)
two = np.concatenate(two)
three = np.concatenate(three)
assert len(np.unique(indices)) == len(indices)
complete = folds == [0, 1, 2, 3, 4]
if complete:
    assert len(indices) == len(y)
stacked_auc = roc_auc_score(y[indices], stacked)
two_auc = roc_auc_score(y[indices], two)
three_auc = roc_auc_score(y[indices], three)
summary = {
    "completed_outer_folds": folds,
    "completed_outer_fold_count": len(folds),
    "outer_fold_count_planned": 5,
    "rows": len(indices),
    "pooled_completed_rows_auc": {
        "stacked": stacked_auc, "two_repeat": two_auc, "three_repeat": three_auc,
    },
    "pooled_delta": {
        "stacked_minus_two_repeat": stacked_auc - two_auc,
        "stacked_minus_three_repeat": stacked_auc - three_auc,
    },
    "folds": rows,
    "scope_limit": (
        "Five-fold fully nested validation of the frozen pipeline; training uses 80% of the data per outer fold, so this is not directly comparable to the original full-data OOF."
        if complete else
        "Partial nested validation over completed outer folds only; not a five-fold nested generalization estimate and not directly comparable to the original full-data OOF."
    ),
    "candidate_generated": False,
    "runtime_history": {
        "previously_slow_model": "outer2_repeat42_inner3_ebm_native",
        "agent_timeout_seconds": 300,
        "failed_attempts_n_jobs": [16, 16, 8, 1, 4],
        "successful_attempt_n_jobs": 4,
        "successful_fit_seconds": 253.86573147773743,
    },
    "resume": "Use scripts/resume_nested.ps1 in a local PowerShell terminal; it imposes no per-model time limit and skips completed result pairs",
}
output = RESULTS / ("summary.json" if complete else "partial_summary.json")
output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2), flush=True)
