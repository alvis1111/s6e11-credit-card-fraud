"""Evaluate the fixed 80/20 blend with a three-seed depth-2 average."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = Path(__file__).resolve().parents[1]
RUNS = EXPERIMENT / "runs"
RESULTS = EXPERIMENT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
PREVIOUS = ROOT / "experiments" / "2026-11-01_lb_0.94762" / "runs"
SEED42 = ROOT / "experiments" / "2026-11-01_continue" / "runs" / "experiment3.npz"
OLD_WEIGHTS = {"lgb_old": 0.05, "xgb_old": 0.07, "cat_old": 0.08}

train = pd.read_csv(ROOT / "data" / "train.csv", usecols=["is_fraud"])
test = pd.read_csv(ROOT / "data" / "test.csv", usecols=["id"])
sample = pd.read_csv(ROOT / "data" / "sample_submission.csv")
y = train["is_fraud"].to_numpy(dtype=np.int8)
fold_id = np.empty(len(y), dtype=np.int8)
for fold, (_, val_idx) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y)):
    fold_id[val_idx] = fold

seed42 = np.load(SEED42)
seed_oof = {42: seed42["d2_s42_oof"]}
seed_test = {42: seed42["d2_s42_pred"]}
for seed in (2026, 777):
    oof = np.zeros(len(y))
    pred = np.zeros(len(test))
    for fold in range(5):
        z = np.load(RUNS / f"d2_s{seed}_fold{fold}.npz")
        oof[z["index"]] = z["val"]
        pred += z["pred"] / 5
    seed_oof[seed] = oof
    seed_test[seed] = pred

old_oof = np.zeros(len(y))
old_test = np.zeros(len(test))
for variant, weight in OLD_WEIGHTS.items():
    for fold in range(5):
        z = np.load(PREVIOUS / f"{variant}_fold{fold}.npz")
        old_oof[z["index"]] += weight * z["val"]
        old_test += weight * z["pred"] / 5

average_oof = np.mean([seed_oof[s] for s in (42, 2026, 777)], axis=0)
average_test = np.mean([seed_test[s] for s in (42, 2026, 777)], axis=0)
current_oof = old_oof + 0.8 * seed_oof[42]
candidate_oof = old_oof + 0.8 * average_oof
candidate_test = old_test + 0.8 * average_test

current_fold = {str(f): roc_auc_score(y[fold_id == f], current_oof[fold_id == f]) for f in range(5)}
candidate_fold = {str(f): roc_auc_score(y[fold_id == f], candidate_oof[fold_id == f]) for f in range(5)}
improved_folds = [f for f in range(5) if candidate_fold[str(f)] > current_fold[str(f)]]
metrics = {
    "individual_seed_auc": {str(s): roc_auc_score(y, seed_oof[s]) for s in seed_oof},
    "depth2_seed_average_auc": roc_auc_score(y, average_oof),
    "current_blend_auc": roc_auc_score(y, current_oof),
    "candidate_blend_auc": roc_auc_score(y, candidate_oof),
    "delta_auc": roc_auc_score(y, candidate_oof) - roc_auc_score(y, current_oof),
    "current_fold_auc": current_fold,
    "candidate_fold_auc": candidate_fold,
    "improved_folds": improved_folds,
    "selection_rule": "overall AUC improvement and at least four improved folds",
}
metrics["selected"] = metrics["delta_auc"] > 0 and len(improved_folds) >= 4
np.savez(
    RESULTS / "seed_ensemble_predictions.npz",
    seed42_oof=seed_oof[42],
    seed2026_oof=seed_oof[2026],
    seed777_oof=seed_oof[777],
    average_oof=average_oof,
    average_test=average_test,
    candidate_oof=candidate_oof,
    candidate_test=candidate_test,
)

if metrics["selected"]:
    submission = pd.DataFrame({"id": test["id"], "is_fraud": candidate_test})
    path = RESULTS / "submission_candidate.csv"
    submission.to_csv(path, index=False)
    check = pd.read_csv(path)
    assert check.columns.tolist() == ["id", "is_fraud"]
    assert len(check) == 299984
    assert check["id"].is_unique
    assert check["id"].equals(test["id"]) and check["id"].equals(sample["id"])
    assert np.isfinite(check["is_fraud"]).all() and check["is_fraud"].between(0, 1).all()
    metrics["submission"] = {
        "rows": len(check),
        "min": float(check["is_fraud"].min()),
        "max": float(check["is_fraud"].max()),
        "mean": float(check["is_fraud"].mean()),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }

(RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
print(json.dumps(metrics, indent=2), flush=True)
