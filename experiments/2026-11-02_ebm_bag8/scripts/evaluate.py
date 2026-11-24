"""Compare eight-bag EBM against the frozen four-bag second-CV blend."""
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
BASE = ROOT / "experiments" / "2026-11-02_repeated_cv_full_ebm"
REPEATED = ROOT / "experiments" / "2026-11-02_repeated_cv"
labels = np.load(REPEATED / "cv_labels.npz")
y, fold, test_id = labels["y"], labels["fold"], labels["test_id"]
base_pred = np.load(BASE / "results" / "predictions.npz")
base_ebm_oof, base_ebm_test = base_pred["full_ebm_oof"], base_pred["full_ebm_test"]
new4_oof = np.zeros(len(y))
new4_test = np.zeros(len(test_id))
checks = []
for f in range(5):
    val_bags, test_bags = [], []
    for b in range(4, 8):
        stem = RUNS / f"ebm_fold{f}_bag{b}"
        z = np.load(stem.with_suffix(".npz"))
        meta = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
        assert meta["fold"] == f and meta["bag"] == b and meta["cv_seed"] == 2026
        assert meta["params"]["random_state"] == 42 + b
        assert meta["params"]["interactions"] == 10 and meta["params"]["outer_bags"] == 1
        assert meta["params"]["max_rounds"] == 8000 and meta["params"]["early_stopping_rounds"] == 100
        assert "timeout" not in meta["params"] and "max_time" not in meta["params"]
        assert len(meta["interaction_terms"]) == 10
        assert len(meta["best_iteration"]) == 2 and len(meta["best_iteration"][1]) == 1
        assert meta["best_iteration"][1][0] > 0
        assert np.array_equal(z["index"], np.flatnonzero(fold == f))
        assert np.isfinite(z["val"]).all() and np.isfinite(z["pred"]).all()
        val_bags.append(z["val"])
        test_bags.append(z["pred"])
        checks.append({
            "fold": f, "bag": b, "auc": meta["auc"], "seconds": meta["seconds"],
            "best_iteration": meta["best_iteration"], "interaction_count": len(meta["interaction_terms"]),
        })
    new4_oof[z["index"]] = np.mean(val_bags, axis=0)
    new4_test += np.mean(test_bags, axis=0) / 5

ebm8_oof = 0.5 * base_ebm_oof + 0.5 * new4_oof
ebm8_test = 0.5 * base_ebm_test + 0.5 * new4_test
xgb_oof = np.zeros(len(y))
xgb_test = np.zeros(len(test_id))
lgb_oof = np.zeros(len(y))
lgb_test = np.zeros(len(test_id))
for f in range(5):
    for name, oof, pred in (("xgb", xgb_oof, xgb_test), ("lgb", lgb_oof, lgb_test)):
        z = np.load(REPEATED / "runs" / f"{name}_fold{f}.npz")
        assert np.array_equal(z["index"], np.flatnonzero(fold == f))
        oof[z["index"]] = z["val"]
        pred += z["pred"] / 5
new40_oof = 0.6 * (0.5 * xgb_oof + 0.5 * lgb_oof) + 0.4 * ebm8_oof
new40_test = 0.6 * (0.5 * xgb_test + 0.5 * lgb_test) + 0.4 * ebm8_test
old_high = np.load(ROOT / "experiments" / "2026-11-02_high_bin_ebm" / "results" / "high_bin_predictions.npz")
old_refined = np.load(ROOT / "experiments" / "2026-11-02_ebm_refine" / "results" / "predictions.npz")
old40_oof = 0.6 * old_high["high_bin_both_oof"] + 0.4 * old_refined["refined_ebm_oof"]
old40_test = 0.6 * old_high["high_bin_both_test"] + 0.4 * old_refined["refined_ebm_test"]
repeated8_oof = 0.5 * old40_oof + 0.5 * new40_oof
repeated8_test = 0.5 * old40_test + 0.5 * new40_test
baseline_auc = roc_auc_score(y, base_pred["repeated_oof"])
repeated8_auc = roc_auc_score(y, repeated8_oof)
fold_rows, improved_folds = [], []
for f in range(5):
    mask = fold == f
    before = roc_auc_score(y[mask], base_pred["repeated_oof"][mask])
    after = roc_auc_score(y[mask], repeated8_oof[mask])
    if after > before:
        improved_folds.append(f)
    fold_rows.append({
        "fold": f, "four_bag_repeated_auc": before, "eight_bag_repeated_auc": after,
        "delta": after - before, "new40_eight_bag_auc": roc_auc_score(y[mask], new40_oof[mask]),
    })
metrics = {
    "cv_seed": 2026, "ebm_weight": 0.4,
    "change": "Add independent EBM bags 4-7 (random_state 46-49) to existing bags 0-3; all other predictions frozen",
    "additional_model_count": len(checks),
    "all_additional_models_have_10_interactions": all(m["interaction_count"] == 10 for m in checks),
    "additional_main_iteration_cap_hits": [f"{m['fold']}-{m['bag']}" for m in checks if m["best_iteration"][0][0] >= 192000],
    "additional_training_seconds": sum(m["seconds"] for m in checks),
    "ebm8_auc": roc_auc_score(y, ebm8_oof),
    "new40_eight_bag_auc": roc_auc_score(y, new40_oof),
    "four_bag_repeated_auc": baseline_auc,
    "eight_bag_repeated_auc": repeated8_auc,
    "delta_vs_four_bag": repeated8_auc - baseline_auc,
    "improved_folds_vs_four_bag": improved_folds,
    "folds": fold_rows,
    "selected": repeated8_auc > baseline_auc and len(improved_folds) >= 4,
}
np.savez_compressed(
    RESULTS / "predictions.npz", new4_oof=new4_oof, new4_test=new4_test,
    ebm8_oof=ebm8_oof, ebm8_test=ebm8_test, new40_oof=new40_oof,
    new40_test=new40_test, repeated8_oof=repeated8_oof, repeated8_test=repeated8_test,
)
(RESULTS / "model_checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
if metrics["selected"]:
    filename = f"submission_candidate_ebm8_oof_{repeated8_auc:.6f}.csv"
    result_path = RESULTS / filename
    pd.DataFrame({"id": test_id, "is_fraud": repeated8_test}).to_csv(result_path, index=False)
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
