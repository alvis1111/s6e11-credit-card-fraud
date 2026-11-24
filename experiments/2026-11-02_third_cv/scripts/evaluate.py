"""Evaluate the third full CV repeat and three-repeat averaging at 40% EBM."""
import hashlib
import json
import shutil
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
y, fold, test_id = labels["y"], labels["fold"], labels["test_id"]


def load_gbdt(name):
    oof = np.zeros(len(y))
    pred = np.zeros(len(test_id))
    for f in range(5):
        z = np.load(RUNS / f"{name}_fold{f}.npz")
        meta = json.loads((RUNS / f"{name}_fold{f}.json").read_text(encoding="utf-8"))
        assert meta["cv_seed"] == 777 and meta["fold"] == f
        assert np.array_equal(z["index"], np.flatnonzero(fold == f))
        oof[z["index"]] = z["val"]
        pred += z["pred"] / 5
    return oof, pred


xgb_oof, xgb_test = load_gbdt("xgb")
lgb_oof, lgb_test = load_gbdt("lgb")
third_high_oof = 0.5 * xgb_oof + 0.5 * lgb_oof
third_high_test = 0.5 * xgb_test + 0.5 * lgb_test
third_ebm_oof = np.zeros(len(y))
third_ebm_test = np.zeros(len(test_id))
model_checks = []
for f in range(5):
    fold_val, fold_test = [], []
    for b in range(4):
        stem = RUNS / f"ebm_fold{f}_bag{b}"
        z = np.load(stem.with_suffix(".npz"))
        meta = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
        assert meta["fold"] == f and meta["bag"] == b and meta["cv_seed"] == 777
        assert meta["params"]["interactions"] == 10
        assert meta["params"]["outer_bags"] == 1
        assert meta["params"]["max_rounds"] == 8000
        assert meta["params"]["early_stopping_rounds"] == 100
        assert "timeout" not in meta["params"] and "max_time" not in meta["params"]
        assert len(meta["interaction_terms"]) == 10
        assert len(meta["best_iteration"]) == 2 and len(meta["best_iteration"][1]) == 1
        assert meta["best_iteration"][1][0] > 0
        assert np.array_equal(z["index"], np.flatnonzero(fold == f))
        assert np.isfinite(z["val"]).all() and np.isfinite(z["pred"]).all()
        fold_val.append(z["val"])
        fold_test.append(z["pred"])
        model_checks.append({
            "fold": f, "bag": b, "auc": meta["auc"], "seconds": meta["seconds"],
            "best_iteration": meta["best_iteration"], "n_jobs": meta["params"]["n_jobs"],
            "interaction_count": len(meta["interaction_terms"]),
        })
    third_ebm_oof[z["index"]] = np.mean(fold_val, axis=0)
    third_ebm_test += np.mean(fold_test, axis=0) / 5

third40_oof = 0.6 * third_high_oof + 0.4 * third_ebm_oof
third40_test = 0.6 * third_high_test + 0.4 * third_ebm_test
previous = np.load(ROOT / "experiments" / "2026-11-02_repeated_cv_full_ebm" / "results" / "predictions.npz")
three_oof = (2 * previous["repeated_oof"] + third40_oof) / 3
three_test = (2 * previous["repeated_test"] + third40_test) / 3
baseline_auc = roc_auc_score(y, previous["repeated_oof"])
three_auc = roc_auc_score(y, three_oof)
fold_rows, improved_folds = [], []
for f in range(5):
    mask = fold == f
    before = roc_auc_score(y[mask], previous["repeated_oof"][mask])
    after = roc_auc_score(y[mask], three_oof[mask])
    if after > before:
        improved_folds.append(f)
    fold_rows.append({
        "fold": f, "two_repeat_auc": before, "three_repeat_auc": after,
        "delta": after - before,
        "third40_auc": roc_auc_score(y[mask], third40_oof[mask]),
        "third_ebm_auc": roc_auc_score(y[mask], third_ebm_oof[mask]),
    })

metrics = {
    "third_cv_seed": 777,
    "ebm_weight": 0.4,
    "training": "Third CV: 5-fold high-bin XGBoost/LightGBM plus 20 independent outer_bags=1 EBM models (5 folds x 4 bags), averaged within fold; no time limit",
    "model_count": len(model_checks),
    "all_models_have_10_interactions": all(m["interaction_count"] == 10 for m in model_checks),
    "main_iteration_cap_hits": [f"{m['fold']}-{m['bag']}" for m in model_checks if m["best_iteration"][0][0] >= 192000],
    "successful_ebm_training_seconds": sum(m["seconds"] for m in model_checks),
    "third_xgb_auc": roc_auc_score(y, xgb_oof),
    "third_lgb_auc": roc_auc_score(y, lgb_oof),
    "third_high_auc": roc_auc_score(y, third_high_oof),
    "third_ebm_auc": roc_auc_score(y, third_ebm_oof),
    "third40_auc": roc_auc_score(y, third40_oof),
    "two_repeat_auc": baseline_auc,
    "three_repeat_auc": three_auc,
    "delta_vs_two_repeat": three_auc - baseline_auc,
    "improved_folds_vs_two_repeat": improved_folds,
    "folds": fold_rows,
    "selected": three_auc > baseline_auc and len(improved_folds) >= 4,
}
np.savez_compressed(
    RESULTS / "predictions.npz", third_ebm_oof=third_ebm_oof,
    third_ebm_test=third_ebm_test, third40_oof=third40_oof,
    third40_test=third40_test, three_oof=three_oof, three_test=three_test,
)
(RESULTS / "model_checks.json").write_text(json.dumps(model_checks, indent=2), encoding="utf-8")
if metrics["selected"]:
    filename = f"submission_candidate_third_cv_ebm40_oof_{three_auc:.6f}.csv"
    result_path = RESULTS / filename
    pd.DataFrame({"id": test_id, "is_fraud": three_test}).to_csv(result_path, index=False)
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
print(json.dumps(metrics, indent=2), flush=True)
