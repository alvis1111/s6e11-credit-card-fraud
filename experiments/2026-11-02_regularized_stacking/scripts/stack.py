"""Regularized logistic stacking over precomputed OOF predictions from three CV repeats."""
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
RESULTS.mkdir(parents=True, exist_ok=True)
train = pd.read_csv(ROOT / "data" / "train.csv", usecols=["is_fraud"])
test = pd.read_csv(ROOT / "data" / "test.csv", usecols=["id"])
y = train["is_fraud"].to_numpy(dtype=np.int8)
test_id = test["id"].to_numpy()


def load_dual(experiment):
    oof_parts, test_parts = [], []
    for name in ("xgb", "lgb"):
        oof = np.zeros(len(y))
        pred = np.zeros(len(test_id))
        for f in range(5):
            z = np.load(ROOT / "experiments" / experiment / "runs" / f"{name}_fold{f}.npz")
            oof[z["index"]] = z["val"]
            pred += z["pred"] / 5
        oof_parts.append(oof)
        test_parts.append(pred)
    return np.mean(oof_parts, axis=0), np.mean(test_parts, axis=0)


old_high_oof = np.load(ROOT / "experiments" / "2026-11-02_high_bin_ebm" / "results" / "high_bin_predictions.npz")["high_bin_both_oof"]
old_high_test = np.load(ROOT / "experiments" / "2026-11-02_high_bin_ebm" / "results" / "high_bin_predictions.npz")["high_bin_both_test"]
old_ebm = np.load(ROOT / "experiments" / "2026-11-02_ebm_refine" / "results" / "predictions.npz")
second_high_oof, second_high_test = load_dual("2026-11-02_repeated_cv")
second = np.load(ROOT / "experiments" / "2026-11-02_repeated_cv_full_ebm" / "results" / "predictions.npz")
third_high_oof, third_high_test = load_dual("2026-11-02_third_cv")
third = np.load(ROOT / "experiments" / "2026-11-02_third_cv" / "results" / "predictions.npz")
feature_names = ["old_high", "old_ebm", "second_high", "second_ebm", "third_high", "third_ebm"]
oof_features = np.column_stack([
    old_high_oof, old_ebm["refined_ebm_oof"], second_high_oof,
    second["full_ebm_oof"], third_high_oof, third["third_ebm_oof"],
])
test_features = np.column_stack([
    old_high_test, old_ebm["refined_ebm_test"], second_high_test,
    second["full_ebm_test"], third_high_test, third["third_ebm_test"],
])
assert np.isfinite(oof_features).all() and np.isfinite(test_features).all()
assert oof_features.shape == (len(y), 6) and test_features.shape == (len(test_id), 6)
oof_logits = np.log(np.clip(oof_features, 1e-7, 1 - 1e-7) / np.clip(1 - oof_features, 1e-7, 1 - 1e-7))
test_logits = np.log(np.clip(test_features, 1e-7, 1 - 1e-7) / np.clip(1 - test_features, 1e-7, 1 - 1e-7))
meta = list(StratifiedKFold(5, shuffle=True, random_state=314159).split(oof_logits, y))
meta_fold = np.empty(len(y), dtype=np.int8)
for f, (_, val_idx) in enumerate(meta):
    meta_fold[val_idx] = f
current_oof = second["repeated_oof"]
three_oof = third["three_oof"]
current_auc = roc_auc_score(y, current_oof)
three_auc = roc_auc_score(y, three_oof)
results = {}
for c in (1e-5, 1e-4, 1e-3, 1e-2):
    key = f"{c:.0e}"
    stacked_oof = np.zeros(len(y))
    fold_coefficients = []
    for f, (train_idx, val_idx) in enumerate(meta):
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=c, solver="lbfgs", max_iter=500, tol=1e-7),
        )
        model.fit(oof_logits[train_idx], y[train_idx])
        stacked_oof[val_idx] = model.predict_proba(oof_logits[val_idx])[:, 1]
        fold_coefficients.append(model[-1].coef_[0].tolist())
    score = roc_auc_score(y, stacked_oof)
    fold_rows, improved = [], []
    for f in range(5):
        mask = meta_fold == f
        before = roc_auc_score(y[mask], current_oof[mask])
        after = roc_auc_score(y[mask], stacked_oof[mask])
        if after > before:
            improved.append(f)
        fold_rows.append({
            "fold": f, "current_auc": before, "stacked_auc": after,
            "delta": after - before,
            "three_repeat_auc": roc_auc_score(y[mask], three_oof[mask]),
        })
    results[key] = {
        "C": c, "oof_auc": score, "delta_vs_current": score - current_auc,
        "delta_vs_three_repeat": score - three_auc,
        "improved_folds_vs_current": improved, "folds": fold_rows,
        "mean_coefficients": np.mean(fold_coefficients, axis=0).tolist(),
        "passes": score > current_auc and score > three_auc and len(improved) >= 4,
    }
    np.savez_compressed(RESULTS / f"oof_C_{key}.npz", oof=stacked_oof, meta_fold=meta_fold)
    print(f"C={key} AUC={score:.12f} folds={len(improved)} pass={results[key]['passes']}", flush=True)

passing = [key for key, value in results.items() if value["passes"]]
selected_key = max(passing, key=lambda key: results[key]["oof_auc"]) if passing else None
metrics = {
    "method": "StandardScaler + LogisticRegression on six base-prediction logits",
    "feature_names": feature_names,
    "meta_cv_seed": 314159,
    "validation_limit": "Meta-level CV on precomputed base OOF predictions; base models were not retrained in a fully nested outer loop. Scores are exploratory, not independent nested validation.",
    "current_two_repeat_auc": current_auc,
    "fixed_three_repeat_auc": three_auc,
    "selection_rule": "Beat both current two-repeat and fixed three-repeat overall OOF, with at least 4/5 meta folds improving over current",
    "configurations": results,
    "selected_C": results[selected_key]["C"] if selected_key else None,
    "selected": selected_key is not None,
}
if selected_key:
    c = results[selected_key]["C"]
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=c, solver="lbfgs", max_iter=500, tol=1e-7),
    )
    model.fit(oof_logits, y)
    stacked_oof = np.load(RESULTS / f"oof_C_{selected_key}.npz")["oof"]
    stacked_test = model.predict_proba(test_logits)[:, 1]
    joblib.dump(model, RESULTS / "stacking_model.joblib", compress=3)
    np.savez_compressed(RESULTS / "predictions.npz", oof=stacked_oof, test=stacked_test, meta_fold=meta_fold)
    metrics["final_coefficients"] = dict(zip(feature_names, model[-1].coef_[0].tolist()))
    filename = f"submission_candidate_stacking_oof_{results[selected_key]['oof_auc']:.6f}.csv"
    result_path = RESULTS / filename
    pd.DataFrame({"id": test_id, "is_fraud": stacked_test}).to_csv(result_path, index=False)
    archived_path = ROOT / "submissions" / filename
    shutil.copyfile(result_path, archived_path)
    test_ids = pd.read_csv(ROOT / "data" / "test.csv", usecols=["id"])
    sample_ids = pd.read_csv(ROOT / "data" / "sample_submission.csv", usecols=["id"])
    check = pd.read_csv(archived_path)
    assert len(check) == 299984 and check["id"].is_unique
    assert check["id"].equals(test_ids["id"]) and check["id"].equals(sample_ids["id"])
    assert np.isfinite(check["is_fraud"]).all() and check["is_fraud"].between(0, 1).all()
    assert result_path.read_bytes() == archived_path.read_bytes()
    metrics["candidate"] = {
        "path": str(archived_path.relative_to(ROOT)), "rows": len(check),
        "sha256": hashlib.sha256(archived_path.read_bytes()).hexdigest(),
        "min": float(check["is_fraud"].min()), "max": float(check["is_fraud"].max()),
    }
(RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
print(json.dumps({"selected_C": metrics["selected_C"], "selected": metrics["selected"], "candidate": metrics.get("candidate")}, indent=2), flush=True)
