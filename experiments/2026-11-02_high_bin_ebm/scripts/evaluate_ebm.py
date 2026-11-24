"""Evaluate the fixed 30% EBM blend on top of the high-bin dual model."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = Path(__file__).resolve().parents[1]
RUNS = EXPERIMENT / "runs"
RESULTS = EXPERIMENT / "results"
HIGH = np.load(RESULTS / "high_bin_predictions.npz")
y, fold_id = HIGH["y"], HIGH["fold"]
baseline_oof = HIGH["high_bin_both_oof"]
baseline_test = HIGH["high_bin_both_test"]
ebm_oof = np.zeros(len(y))
ebm_test = np.zeros(len(HIGH["high_bin_both_test"]))
for fold in range(5):
    z = np.load(RUNS / f"ebm_i10_fold{fold}.npz")
    ebm_oof[z["index"]] = z["val"]
    ebm_test += z["pred"] / 5

metrics = {
    "high_bin_baseline_auc": roc_auc_score(y, baseline_oof),
    "ebm_auc": roc_auc_score(y, ebm_oof),
    "fixed_weight": 0.30,
    "blends": {},
}
for weight in (0.05, 0.10, 0.20, 0.30):
    oof = (1 - weight) * baseline_oof + weight * ebm_oof
    fold_auc = {str(f): roc_auc_score(y[fold_id == f], oof[fold_id == f]) for f in range(5)}
    baseline_fold = {str(f): roc_auc_score(y[fold_id == f], baseline_oof[fold_id == f]) for f in range(5)}
    metrics["blends"][str(weight)] = {
        "auc": roc_auc_score(y, oof),
        "delta": roc_auc_score(y, oof) - metrics["high_bin_baseline_auc"],
        "fold_auc": fold_auc,
        "improved_folds": [f for f in range(5) if fold_auc[str(f)] > baseline_fold[str(f)]],
        "confirmation_delta": roc_auc_score(y[fold_id != 0], oof[fold_id != 0]) - roc_auc_score(y[fold_id != 0], baseline_oof[fold_id != 0]),
    }
fixed = metrics["blends"]["0.3"]
metrics["selected"] = fixed["delta"] > 0 and fixed["confirmation_delta"] > 0 and len(fixed["improved_folds"]) >= 4
final_oof = 0.70 * baseline_oof + 0.30 * ebm_oof
final_test = 0.70 * baseline_test + 0.30 * ebm_test
np.savez_compressed(RESULTS / "ebm_blend_predictions.npz", oof=final_oof, pred=final_test, ebm_oof=ebm_oof, ebm_test=ebm_test)
if metrics["selected"]:
    path = RESULTS / "submission_candidate_ebm.csv"
    pd.DataFrame({"id": np.load(ROOT / "experiments" / "2026-11-01_bins_and_small_trees" / "runs" / "labels.npz")["test_id"], "is_fraud": final_test}).to_csv(path, index=False)
    check = pd.read_csv(path)
    test_ids = pd.read_csv(ROOT / "data" / "test.csv", usecols=["id"])
    sample_ids = pd.read_csv(ROOT / "data" / "sample_submission.csv", usecols=["id"])
    assert len(check) == 299984 and check["id"].is_unique
    assert check["id"].equals(test_ids["id"]) and check["id"].equals(sample_ids["id"])
    assert np.isfinite(check["is_fraud"]).all() and check["is_fraud"].between(0, 1).all()
    metrics["submission"] = {
        "rows": len(check), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "min": float(check["is_fraud"].min()), "max": float(check["is_fraud"].max()),
        "mean": float(check["is_fraud"].mean()),
    }
(RESULTS / "ebm_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
print(json.dumps(metrics, indent=2), flush=True)
