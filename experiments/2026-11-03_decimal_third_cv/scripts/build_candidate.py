"""Build an independent all-three-CV decimal-Stacking candidate."""
import hashlib
import json
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = Path(__file__).resolve().parents[1]
RESULTS = EXPERIMENT / "results"
RUNS = EXPERIMENT / "production_runs"
RESULTS.mkdir(parents=True, exist_ok=True)
train = pd.read_csv(ROOT / "data" / "train.csv", usecols=["is_fraud"])
test = pd.read_csv(ROOT / "data" / "test.csv", usecols=["id"])
y = train["is_fraud"].to_numpy(dtype=np.int8)
test_id = test["id"].to_numpy()


def logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


first = np.load(ROOT / "experiments" / "2026-11-03_decimal_frequency" / "results" / "production_predictions.npz")
second_production = np.load(ROOT / "experiments" / "2026-11-03_decimal_second_cv" / "results" / "production_predictions.npz")
old_high_oof = first["old_high_decimal_oof"]
old_high_test = first["old_high_decimal_test"]
second_high_oof = second_production["second_high_decimal_oof"]
second_high_test = second_production["second_high_decimal_test"]
old_ebm = np.load(ROOT / "experiments" / "2026-11-02_ebm_refine" / "results" / "predictions.npz")
second = np.load(ROOT / "experiments" / "2026-11-02_repeated_cv_full_ebm" / "results" / "predictions.npz")

# Replace only third-CV LightGBM; its XGBoost and all other components stay fixed.
third_xgb_oof = np.zeros(len(y))
third_decimal_oof = np.zeros(len(y))
third_xgb_test = np.zeros(len(test_id))
third_decimal_test = np.zeros(len(test_id))
for fold in range(5):
    old_xgb = np.load(ROOT / "experiments" / "2026-11-02_third_cv" / "runs" / f"xgb_fold{fold}.npz")
    new_lgb = np.load(RUNS / f"third_decimal_lgb_fold{fold}.npz")
    assert np.array_equal(old_xgb["index"], new_lgb["index"])
    third_xgb_oof[old_xgb["index"]] = old_xgb["val"]
    third_decimal_oof[new_lgb["index"]] = new_lgb["val"]
    third_xgb_test += old_xgb["pred"] / 5
    third_decimal_test += new_lgb["pred"] / 5
third_high_oof = 0.5 * third_xgb_oof + 0.5 * third_decimal_oof
third_high_test = 0.5 * third_xgb_test + 0.5 * third_decimal_test
third = np.load(ROOT / "experiments" / "2026-11-02_third_cv" / "results" / "predictions.npz")

feature_names = ["old_high_decimal", "old_ebm", "second_high_decimal", "second_ebm", "third_high_decimal", "third_ebm"]
oof_features = np.column_stack([
    old_high_oof, old_ebm["refined_ebm_oof"], second_high_oof,
    second["full_ebm_oof"], third_high_oof, third["third_ebm_oof"],
])
test_features = np.column_stack([
    old_high_test, old_ebm["refined_ebm_test"], second_high_test,
    second["full_ebm_test"], third_high_test, third["third_ebm_test"],
])
assert np.isfinite(oof_features).all() and np.isfinite(test_features).all()
oof_logits, test_logits = logit(oof_features), logit(test_features)
meta = list(StratifiedKFold(5, shuffle=True, random_state=314159).split(oof_logits, y))
meta_fold = np.empty(len(y), dtype=np.int8)
stacked_oof = np.zeros(len(y))
for fold, (train_idx, val_idx) in enumerate(meta):
    meta_fold[val_idx] = fold
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1e-5, solver="lbfgs", max_iter=500, tol=1e-7))
    model.fit(oof_logits[train_idx], y[train_idx])
    stacked_oof[val_idx] = model.predict_proba(oof_logits[val_idx])[:, 1]

current = second_production["oof"]
score = roc_auc_score(y, stacked_oof)
current_score = roc_auc_score(y, current)
folds = []
for fold in range(5):
    mask = meta_fold == fold
    before = roc_auc_score(y[mask], current[mask])
    after = roc_auc_score(y[mask], stacked_oof[mask])
    folds.append({"fold": fold, "current_auc": before, "candidate_auc": after, "delta": after - before})

model = make_pipeline(StandardScaler(), LogisticRegression(C=1e-5, solver="lbfgs", max_iter=500, tol=1e-7))
model.fit(oof_logits, y)
stacked_test = model.predict_proba(test_logits)[:, 1]
joblib.dump(model, RESULTS / "third_decimal_stacking_model.joblib", compress=3)
np.savez_compressed(
    RESULTS / "production_predictions.npz", third_decimal_lgb_oof=third_decimal_oof,
    third_decimal_lgb_test=third_decimal_test, third_high_decimal_oof=third_high_oof,
    third_high_decimal_test=third_high_test, oof=stacked_oof, test=stacked_test, meta_fold=meta_fold,
)
filename = f"submission_candidate_third_decimal_stacking_oof_{score:.6f}.csv"
result_path = RESULTS / filename
pd.DataFrame({"id": test_id, "is_fraud": stacked_test}).to_csv(result_path, index=False)
archived_path = ROOT / "submissions" / filename
shutil.copyfile(result_path, archived_path)
check = pd.read_csv(archived_path)
sample_ids = pd.read_csv(ROOT / "data" / "sample_submission.csv", usecols=["id"])
assert len(check) == 299984 and check["id"].is_unique
assert check["id"].equals(test["id"]) and check["id"].equals(sample_ids["id"])
assert np.isfinite(check["is_fraud"]).all() and check["is_fraud"].between(0, 1).all()
assert result_path.read_bytes() == archived_path.read_bytes()
nested = json.loads((RESULTS / "third_decimal_stacking_increment.json").read_text(encoding="utf-8"))
metrics = {
    "method": "Decimal features on all three CV LightGBM components",
    "selected_C": 1e-5, "feature_names": feature_names,
    "oof_auc": score, "current_oof_auc": current_score,
    "delta_vs_current_oof": score - current_score, "meta_folds": folds,
    "validation_limit": "Meta OOF is exploratory; five-fold nested replacement is stronger, with outer folds 0 and 1 used for screening.",
    "nested_replacement": nested,
    "candidate": {
        "path": str(archived_path.relative_to(ROOT)), "rows": len(check),
        "sha256": hashlib.sha256(archived_path.read_bytes()).hexdigest(),
        "min": float(check["is_fraud"].min()), "max": float(check["is_fraud"].max()),
        "root_submission_modified": False,
    },
}
(RESULTS / "candidate_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
print(json.dumps({"oof_auc": score, "delta": score - current_score, "candidate": metrics["candidate"]}, indent=2), flush=True)
