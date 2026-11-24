"""Single-point 30% GPT-2 follow-up against the frozen 20% recipe."""
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = Path(__file__).resolve().parents[1]
RESULTS = EXPERIMENT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)


def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def blend(te50, gpt, weight):
    return expit((1 - weight) * logit(te50) + weight * gpt)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


y = pd.read_csv(ROOT / "data" / "train.csv", usecols=["is_fraud"])["is_fraud"].to_numpy(dtype=np.int8)
test = pd.read_csv(ROOT / "data" / "test.csv", usecols=["id"])
gpt_oof = np.load(ROOT / "experiments" / "2026-11-04_gpt2_public_blend" / "data" / "public" / "oof.npy")
gpt_test = np.load(ROOT / "experiments" / "2026-11-04_gpt2_public_blend" / "data" / "public" / "test.npy")
te50 = np.load(ROOT / "experiments" / "2026-11-04_te_logit50" / "results" / "predictions.npz")
meta_source = np.load(ROOT / "experiments" / "2026-11-03_digit_te_bag" / "results" / "production_predictions.npz")
meta_fold = meta_source["meta_fold"]
current_oof = blend(te50["oof"], gpt_oof, 0.20)
candidate_oof = blend(te50["oof"], gpt_oof, 0.30)
current_test = blend(te50["test"], gpt_test, 0.20)
candidate_test = blend(te50["test"], gpt_test, 0.30)
current_score = roc_auc_score(y, current_oof)
candidate_score = roc_auc_score(y, candidate_oof)
production_folds = []
for fold in range(5):
    mask = meta_fold == fold
    before = roc_auc_score(y[mask], current_oof[mask])
    after = roc_auc_score(y[mask], candidate_oof[mask])
    production_folds.append({"fold": fold, "current20_auc": before, "candidate30_auc": after, "delta": after - before})

outer_folds = []
outer_pool = {"y": [], "current": [], "candidate": []}
for fold in range(5):
    _, outer_val = list(StratifiedKFold(5, shuffle=True, random_state=314159).split(np.zeros(len(y)), y))[fold]
    z = np.load(ROOT / "experiments" / "2026-11-03_digit_te_bag" / "results" / f"outer{fold}_digit_te_stacked.npz")
    assert np.array_equal(z["outer_index"], outer_val)
    nested_te50 = expit(0.5 * logit(z["stacked"]) + 0.5 * logit(z["digit_te_bag"]))
    before_pred = blend(nested_te50, gpt_oof[outer_val], 0.20)
    after_pred = blend(nested_te50, gpt_oof[outer_val], 0.30)
    before = roc_auc_score(y[outer_val], before_pred)
    after = roc_auc_score(y[outer_val], after_pred)
    outer_folds.append({"outer_fold": fold, "current20_auc": before, "candidate30_auc": after, "delta": after - before})
    outer_pool["y"].append(y[outer_val])
    outer_pool["current"].append(before_pred)
    outer_pool["candidate"].append(after_pred)
outer_y = np.concatenate(outer_pool["y"])
outer_current = np.concatenate(outer_pool["current"])
outer_candidate = np.concatenate(outer_pool["candidate"])
outer_current_score = roc_auc_score(outer_y, outer_current)
outer_candidate_score = roc_auc_score(outer_y, outer_candidate)

production_delta = candidate_score - current_score
outer_delta = outer_candidate_score - outer_current_score
production_positive = sum(row["delta"] > 0 for row in production_folds)
outer_positive = sum(row["delta"] > 0 for row in outer_folds)
passed = bool(production_delta >= 0.00005 and production_positive >= 4 and outer_delta >= 0.00005 and outer_positive >= 4)
candidate_info = None
if passed:
    filename = f"submission_candidate_gpt2_logit30_oof_{candidate_score:.6f}.csv"
    result_path = RESULTS / filename
    pd.DataFrame({"id": test["id"], "is_fraud": candidate_test}).to_csv(result_path, index=False)
    archive_path = ROOT / "submissions" / filename
    shutil.copyfile(result_path, archive_path)
    check = pd.read_csv(archive_path)
    sample_ids = pd.read_csv(ROOT / "data" / "sample_submission.csv", usecols=["id"])
    assert len(check) == 299984 and check["id"].is_unique
    assert check["id"].equals(test["id"]) and check["id"].equals(sample_ids["id"])
    assert np.isfinite(check["is_fraud"]).all() and check["is_fraud"].between(0, 1).all()
    assert result_path.read_bytes() == archive_path.read_bytes()
    candidate_info = {
        "path": str(archive_path.relative_to(ROOT)), "rows": len(check),
        "sha256": sha256(archive_path), "min": float(check["is_fraud"].min()),
        "max": float(check["is_fraud"].max()), "root_submission_modified": False,
    }

metrics = {
    "method": "Single-point 30% public GPT-2 log-odds blend versus frozen 20%",
    "formula": "expit((1-w) * logit(TE_logit50) + w * GPT2_log_odds); w=0.30",
    "production": {
        "current20_oof_auc": current_score, "candidate30_oof_auc": candidate_score,
        "delta": production_delta, "positive_meta_folds": production_positive,
        "folds": production_folds,
    },
    "outer": {
        "current20_pooled_auc": outer_current_score, "candidate30_pooled_auc": outer_candidate_score,
        "delta": outer_delta, "positive_outer_folds": outer_positive, "folds": outer_folds,
    },
    "screening_gate": {
        "minimum_delta_each_view": 0.00005, "minimum_positive_folds_each_view": 4,
        "passed": passed,
    },
    "candidate": candidate_info,
    "validation_limit": "This is a single-point follow-up selected after 20% won the initial grid. Production meta OOF and public GPT-2 OOF remain exploratory; the outer view is not independent confirmation of weight selection.",
    "root_submission_sha256_at_evaluation": sha256(ROOT / "submission.csv"),
}
(RESULTS / "gpt30_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
np.savez_compressed(RESULTS / "predictions.npz", oof=candidate_oof, test=candidate_test,
                    current20_oof=current_oof, current20_test=current_test)
print(json.dumps(metrics, indent=2), flush=True)
