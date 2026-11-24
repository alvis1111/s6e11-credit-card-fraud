"""Compare EBM weights on new CV, then assess two-repeat OOF/test averaging."""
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
RESULTS.mkdir(parents=True, exist_ok=True)
labels = np.load(EXPERIMENT / "cv_labels.npz")
y, fold = labels["y"], labels["fold"]
models = {}
for name in ("xgb", "lgb", "ebm"):
    oof = np.zeros(len(y))
    pred = np.zeros(len(labels["test_id"]))
    for f in range(5):
        z = np.load(RUNS / f"{name}_fold{f}.npz")
        assert np.array_equal(z["index"], np.flatnonzero(fold == f))
        oof[z["index"]] = z["val"]
        pred += z["pred"] / 5
    models[name] = (oof, pred)
new_high_oof = 0.5 * models["xgb"][0] + 0.5 * models["lgb"][0]
new_high_test = 0.5 * models["xgb"][1] + 0.5 * models["lgb"][1]
new_ebm_oof, new_ebm_test = models["ebm"]
old_high = np.load(ROOT / "experiments" / "2026-11-02_high_bin_ebm" / "results" / "high_bin_predictions.npz")
old_refined = np.load(ROOT / "experiments" / "2026-11-02_ebm_refine" / "results" / "predictions.npz")
old_high_oof, old_high_test = old_high["high_bin_both_oof"], old_high["high_bin_both_test"]
old_ebm_oof, old_ebm_test = old_refined["refined_ebm_oof"], old_refined["refined_ebm_test"]

metrics = {
    "new_cv_seed": 2026,
    "new_model_auc": {name: roc_auc_score(y, values[0]) for name, values in models.items()},
    "new_high_auc": roc_auc_score(y, new_high_oof),
    "weights": {},
    "ebm_time_budget_seconds": 240,
    "note": "All new EBM folds reached the recorded time budget; weight comparisons use the same new predictions.",
}
new30_auc = None
for weight in (0.3, 0.4, 0.5):
    key = str(int(weight * 100))
    new_oof = (1 - weight) * new_high_oof + weight * new_ebm_oof
    new_test = (1 - weight) * new_high_test + weight * new_ebm_test
    old_oof = (1 - weight) * old_high_oof + weight * old_ebm_oof
    old_test = (1 - weight) * old_high_test + weight * old_ebm_test
    repeated_oof = 0.5 * old_oof + 0.5 * new_oof
    repeated_test = 0.5 * old_test + 0.5 * new_test
    new_auc = roc_auc_score(y, new_oof)
    if weight == 0.3:
        new30_auc = new_auc
    metrics["weights"][key] = {
        "new_auc": new_auc,
        "new_fold_auc": {str(f): roc_auc_score(y[fold == f], new_oof[fold == f]) for f in range(5)},
        "repeated_auc": roc_auc_score(y, repeated_oof),
        "repeated_fold_auc_new_cv": {str(f): roc_auc_score(y[fold == f], repeated_oof[fold == f]) for f in range(5)},
    }
    metrics["weights"][key]["arrays"] = (new_oof, new_test, repeated_oof, repeated_test)

best_weight = max((0.3, 0.4, 0.5), key=lambda w: metrics["weights"][str(int(w * 100))]["new_auc"])
best_key = str(int(best_weight * 100))
metrics["selected_weight_by_new_cv"] = best_weight
metrics["selected_new_delta_vs_30"] = metrics["weights"][best_key]["new_auc"] - new30_auc
new_oof, new_test, repeated_oof, repeated_test = metrics["weights"][best_key]["arrays"]
old30_oof = 0.7 * old_high_oof + 0.3 * old_ebm_oof
old30_auc = roc_auc_score(y, old30_oof)
repeated_auc = roc_auc_score(y, repeated_oof)
improved_folds = [f for f in range(5) if roc_auc_score(y[fold == f], repeated_oof[fold == f]) > roc_auc_score(y[fold == f], old30_oof[fold == f])]
metrics["repeated_vs_old30"] = {
    "old30_auc": old30_auc, "repeated_auc": repeated_auc,
    "delta": repeated_auc - old30_auc, "improved_folds_on_new_cv": improved_folds,
}
metrics["selected"] = repeated_auc > old30_auc and len(improved_folds) >= 4 and metrics["selected_new_delta_vs_30"] >= 0
for key in list(metrics["weights"]):
    metrics["weights"][key].pop("arrays")
np.savez_compressed(RESULTS / "predictions.npz", new_oof=new_oof, new_test=new_test, repeated_oof=repeated_oof, repeated_test=repeated_test)
if metrics["selected"]:
    for name, pred in (("submission_repeated_cv.csv", repeated_test), ("submission_new_cv_only.csv", new_test)):
        path = RESULTS / name
        pd.DataFrame({"id": labels["test_id"], "is_fraud": pred}).to_csv(path, index=False)
        check = pd.read_csv(path)
        test_ids = pd.read_csv(ROOT / "data" / "test.csv", usecols=["id"])
        sample_ids = pd.read_csv(ROOT / "data" / "sample_submission.csv", usecols=["id"])
        assert len(check) == 299984 and check["id"].is_unique
        assert check["id"].equals(test_ids["id"]) and check["id"].equals(sample_ids["id"])
        assert np.isfinite(check["is_fraud"]).all() and check["is_fraud"].between(0, 1).all()
        metrics[name] = {"rows": len(check), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "min": float(check["is_fraud"].min()), "max": float(check["is_fraud"].max())}
(RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
print(json.dumps(metrics, indent=2), flush=True)
