"""Evaluate full-budget four-bag EBM on repeated CV at fixed 40% weight."""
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
REPEATED = ROOT / "experiments" / "2026-11-02_repeated_cv"
labels = np.load(REPEATED / "cv_labels.npz")
y, fold, test_id = labels["y"], labels["fold"], labels["test_id"]


def load_gbdt(name):
    oof = np.zeros(len(y))
    pred = np.zeros(len(test_id))
    for f in range(5):
        z = np.load(REPEATED / "runs" / f"{name}_fold{f}.npz")
        assert np.array_equal(z["index"], np.flatnonzero(fold == f))
        oof[z["index"]] = z["val"]
        pred += z["pred"] / 5
    return oof, pred


xgb_oof, xgb_test = load_gbdt("xgb")
lgb_oof, lgb_test = load_gbdt("lgb")
new_high_oof = 0.5 * xgb_oof + 0.5 * lgb_oof
new_high_test = 0.5 * xgb_test + 0.5 * lgb_test
full_ebm_oof = np.zeros(len(y))
full_ebm_test = np.zeros(len(test_id))
model_checks = []
for f in range(5):
    fold_val = []
    fold_test = []
    for b in range(4):
        stem = RUNS / f"ebm_fold{f}_bag{b}"
        z = np.load(stem.with_suffix(".npz"))
        meta = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
        assert meta["fold"] == f and meta["bag"] == b and meta["cv_seed"] == 2026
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
            "best_iteration": meta["best_iteration"],
            "interaction_count": len(meta["interaction_terms"]),
        })
    full_ebm_oof[z["index"]] = np.mean(fold_val, axis=0)
    full_ebm_test += np.mean(fold_test, axis=0) / 5

new40_oof = 0.6 * new_high_oof + 0.4 * full_ebm_oof
new40_test = 0.6 * new_high_test + 0.4 * full_ebm_test
old_high = np.load(ROOT / "experiments" / "2026-11-02_high_bin_ebm" / "results" / "high_bin_predictions.npz")
old_refined = np.load(ROOT / "experiments" / "2026-11-02_ebm_refine" / "results" / "predictions.npz")
old_high_oof = old_high["high_bin_both_oof"]
old_high_test = old_high["high_bin_both_test"]
old40_oof = 0.6 * old_high_oof + 0.4 * old_refined["refined_ebm_oof"]
old40_test = 0.6 * old_high_test + 0.4 * old_refined["refined_ebm_test"]
repeated_oof = 0.5 * old40_oof + 0.5 * new40_oof
repeated_test = 0.5 * old40_test + 0.5 * new40_test
baseline = np.load(REPEATED / "results" / "predictions.npz")
baseline_oof = baseline["repeated_oof"]

baseline_auc = roc_auc_score(y, baseline_oof)
repeated_auc = roc_auc_score(y, repeated_oof)
fold_rows = []
improved_folds = []
for f in range(5):
    mask = fold == f
    before = roc_auc_score(y[mask], baseline_oof[mask])
    after = roc_auc_score(y[mask], repeated_oof[mask])
    if after > before:
        improved_folds.append(f)
    fold_rows.append({
        "fold": f, "truncated_repeated_auc": before,
        "full_repeated_auc": after, "delta": after - before,
        "full_new40_auc": roc_auc_score(y[mask], new40_oof[mask]),
        "full_ebm_auc": roc_auc_score(y[mask], full_ebm_oof[mask]),
    })

metrics = {
    "new_cv_seed": 2026,
    "ebm_weight": 0.4,
    "training": "20 independent outer_bags=1 models (5 folds x 4 bags), averaged within fold; interactions=10; max_rounds=8000; early_stopping_rounds=100; no time limit",
    "model_count": len(model_checks),
    "all_models_have_10_interactions": all(m["interaction_count"] == 10 for m in model_checks),
    "main_iteration_cap_hits": [f"{m['fold']}-{m['bag']}" for m in model_checks if m["best_iteration"][0][0] >= 192000],
    "total_training_seconds": sum(m["seconds"] for m in model_checks),
    "full_ebm_auc": roc_auc_score(y, full_ebm_oof),
    "full_new40_auc": roc_auc_score(y, new40_oof),
    "old40_auc": roc_auc_score(y, old40_oof),
    "truncated_repeated_auc": baseline_auc,
    "full_repeated_auc": repeated_auc,
    "delta_vs_truncated": repeated_auc - baseline_auc,
    "improved_folds_vs_truncated": improved_folds,
    "folds": fold_rows,
    "selected": repeated_auc > baseline_auc and len(improved_folds) >= 4,
}
np.savez_compressed(
    RESULTS / "predictions.npz", full_ebm_oof=full_ebm_oof,
    full_ebm_test=full_ebm_test, new40_oof=new40_oof, new40_test=new40_test,
    repeated_oof=repeated_oof, repeated_test=repeated_test,
)
(RESULTS / "model_checks.json").write_text(json.dumps(model_checks, indent=2), encoding="utf-8")
if metrics["selected"]:
    filename = f"submission_candidate_repeated_cv_full_ebm40_oof_{repeated_auc:.6f}.csv"
    result_path = RESULTS / filename
    pd.DataFrame({"id": test_id, "is_fraud": repeated_test}).to_csv(result_path, index=False)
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
