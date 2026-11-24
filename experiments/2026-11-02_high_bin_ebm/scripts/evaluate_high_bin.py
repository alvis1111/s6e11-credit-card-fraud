"""Evaluate fixed high-bin replacements against the pure dual-model baseline."""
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
PREVIOUS = ROOT / "experiments" / "2026-11-01_bins_and_small_trees" / "runs"
labels = np.load(PREVIOUS / "labels.npz")
y, fold_id = labels["y"], labels["fold"]
models = {}
for name in ("xgb_full", "lgb4"):
    oof = np.zeros(len(y))
    pred = np.zeros(len(labels["test_id"]))
    for fold in range(5):
        z = np.load(PREVIOUS / f"{name}_fold{fold}.npz")
        oof[z["index"]] = z["val"]
        pred += z["pred"] / 5
    models[name] = (oof, pred)
for name in ("xgb_bin4096", "lgb2047"):
    oof = np.zeros(len(y))
    pred = np.zeros(len(labels["test_id"]))
    for fold in range(5):
        z = np.load(RUNS / f"{name}_fold{fold}.npz")
        oof[z["index"]] = z["val"]
        pred += z["pred"] / 5
    models[name] = (oof, pred)

baseline = 0.5 * models["xgb_full"][0] + 0.5 * models["lgb4"][0]
candidates = {
    "xgb4096_lgb4": 0.5 * models["xgb_bin4096"][0] + 0.5 * models["lgb4"][0],
    "xgbfull_lgb2047": 0.5 * models["xgb_full"][0] + 0.5 * models["lgb2047"][0],
    "high_bin_both": 0.5 * models["xgb_bin4096"][0] + 0.5 * models["lgb2047"][0],
    "dual_plus_xgb4096_50": 0.5 * baseline + 0.5 * models["xgb_bin4096"][0],
    "dual_plus_lgb2047_50": 0.5 * baseline + 0.5 * models["lgb2047"][0],
}
test_candidates = {
    "xgb4096_lgb4": 0.5 * models["xgb_bin4096"][1] + 0.5 * models["lgb4"][1],
    "xgbfull_lgb2047": 0.5 * models["xgb_full"][1] + 0.5 * models["lgb2047"][1],
    "high_bin_both": 0.5 * models["xgb_bin4096"][1] + 0.5 * models["lgb2047"][1],
    "dual_plus_xgb4096_50": 0.5 * (0.5 * models["xgb_full"][1] + 0.5 * models["lgb4"][1]) + 0.5 * models["xgb_bin4096"][1],
    "dual_plus_lgb2047_50": 0.5 * (0.5 * models["xgb_full"][1] + 0.5 * models["lgb4"][1]) + 0.5 * models["lgb2047"][1],
}
metrics = {"baseline_auc": roc_auc_score(y, baseline), "candidates": {}}
for name, oof in candidates.items():
    fold_auc = {str(f): roc_auc_score(y[fold_id == f], oof[fold_id == f]) for f in range(5)}
    baseline_fold = {str(f): roc_auc_score(y[fold_id == f], baseline[fold_id == f]) for f in range(5)}
    metrics["candidates"][name] = {
        "auc": roc_auc_score(y, oof),
        "delta": roc_auc_score(y, oof) - metrics["baseline_auc"],
        "fold_auc": fold_auc,
        "improved_folds": [f for f in range(5) if fold_auc[str(f)] > baseline_fold[str(f)]],
        "confirmation_delta": roc_auc_score(y[fold_id != 0], oof[fold_id != 0]) - roc_auc_score(y[fold_id != 0], baseline[fold_id != 0]),
    }
metrics["fixed_candidate"] = "xgb4096_lgb4"
fixed = metrics["candidates"][metrics["fixed_candidate"]]
metrics["selected"] = fixed["delta"] > 0 and fixed["confirmation_delta"] > 0 and len(fixed["improved_folds"]) >= 4
np.savez_compressed(RESULTS / "high_bin_predictions.npz", y=y, fold=fold_id, baseline_oof=baseline, **{f"{k}_oof": v for k, v in candidates.items()}, **{f"{k}_test": v for k, v in test_candidates.items()})
if metrics["selected"]:
    pred = test_candidates[metrics["fixed_candidate"]]
    path = RESULTS / "submission_candidate.csv"
    pd.DataFrame({"id": labels["test_id"], "is_fraud": pred}).to_csv(path, index=False)
    check = pd.read_csv(path)
    assert len(check) == 299984 and check["id"].is_unique and np.isfinite(check["is_fraud"]).all() and check["is_fraud"].between(0, 1).all()
    metrics["submission"] = {"rows": len(check), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "min": float(check["is_fraud"].min()), "max": float(check["is_fraud"].max())}
(RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
print(json.dumps(metrics, indent=2), flush=True)
