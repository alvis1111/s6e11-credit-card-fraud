"""Rebuild the fixed 50/50 logit blend of current Stacking and digit-TE bag."""
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = Path(__file__).resolve().parents[1]
RESULTS = EXPERIMENT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

source = np.load(
    ROOT
    / "experiments"
    / "2026-11-03_digit_te_bag"
    / "results"
    / "production_predictions.npz"
)
train = pd.read_csv(ROOT / "data" / "train.csv", usecols=["is_fraud"])
test = pd.read_csv(ROOT / "data" / "test.csv", usecols=["id"])
y = train["is_fraud"].to_numpy(dtype=np.int8)


def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


blend_oof = expit(0.5 * logit(source["oof"]) + 0.5 * logit(source["digit_te_bag_oof"]))
blend_test = expit(0.5 * logit(source["test"]) + 0.5 * logit(source["digit_te_bag_test"]))
score = roc_auc_score(y, blend_oof)
current_score = roc_auc_score(y, source["oof"])
te_score = roc_auc_score(y, source["digit_te_bag_oof"])
expected_score = 0.9507837643

folds = []
for fold in range(5):
    mask = source["meta_fold"] == fold
    before = roc_auc_score(y[mask], source["oof"][mask])
    after = roc_auc_score(y[mask], blend_oof[mask])
    folds.append(
        {"fold": fold, "current_auc": before, "candidate_auc": after, "delta": after - before}
    )

filename = "submission_candidate_te_logit50.csv"
result_path = RESULTS / filename
pd.DataFrame({"id": test["id"], "is_fraud": blend_test}).to_csv(result_path, index=False)
archive_path = ROOT / "submissions" / filename
shutil.copyfile(result_path, archive_path)

check = pd.read_csv(archive_path)
sample_ids = pd.read_csv(ROOT / "data" / "sample_submission.csv", usecols=["id"])
assert len(check) == 299984 and check["id"].is_unique
assert check["id"].equals(test["id"]) and check["id"].equals(sample_ids["id"])
assert np.isfinite(check["is_fraud"]).all() and check["is_fraud"].between(0, 1).all()
assert result_path.read_bytes() == archive_path.read_bytes()

root_hash = hashlib.sha256((ROOT / "submission.csv").read_bytes()).hexdigest()
metrics = {
    "method": "sigmoid(0.5 * logit(current_stack) + 0.5 * logit(digit_te_bag))",
    "current_stack_oof_auc": current_score,
    "digit_te_bag_oof_auc": te_score,
    "candidate_oof_auc": score,
    "delta_vs_current_stack": score - current_score,
    "expected_review_oof_auc": expected_score,
    "absolute_difference_from_review": abs(score - expected_score),
    "meta_folds": folds,
    "validation_limit": "Exploratory production OOF; the fixed blend was already selected in the review, so this is not independent confirmation.",
    "candidate": {
        "path": str(archive_path.relative_to(ROOT)),
        "rows": len(check),
        "sha256": hashlib.sha256(archive_path.read_bytes()).hexdigest(),
        "min": float(check["is_fraud"].min()),
        "max": float(check["is_fraud"].max()),
        "root_submission_sha256_at_build": root_hash,
        "root_submission_modified": False,
    },
}
(RESULTS / "candidate_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
np.savez_compressed(RESULTS / "predictions.npz", oof=blend_oof, test=blend_test)
print(json.dumps(metrics, indent=2), flush=True)
