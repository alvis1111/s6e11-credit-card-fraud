"""Summarize negative single-factor pilots and package exploratory EBM-weight candidates."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = Path(__file__).resolve().parents[1]
RESULTS = EXPERIMENT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
HIGH = np.load(ROOT / "experiments" / "2026-11-02_high_bin_ebm" / "results" / "high_bin_predictions.npz")
REFINED = np.load(ROOT / "experiments" / "2026-11-02_ebm_refine" / "results" / "predictions.npz")
y, fold = HIGH["y"], HIGH["fold"]
high_oof, high_test = HIGH["high_bin_both_oof"], HIGH["high_bin_both_test"]
ebm_oof, ebm_test = REFINED["refined_ebm_oof"], REFINED["refined_ebm_test"]
labels = np.load(ROOT / "experiments" / "2026-11-02_ebm_refine" / "runs" / "reference.npz")

metrics = {"weight_diagnosis": {}, "single_factor_pilots": {}, "exploratory": True}
base30 = 0.7 * high_oof + 0.3 * ebm_oof
base30_auc = roc_auc_score(y, base30)
base30_fold = {f: roc_auc_score(y[fold == f], base30[fold == f]) for f in range(5)}
for weight in (0.3, 0.4, 0.5, 0.6):
    oof = (1 - weight) * high_oof + weight * ebm_oof
    pred = (1 - weight) * high_test + weight * ebm_test
    auc = roc_auc_score(y, oof)
    fold_auc = {f: roc_auc_score(y[fold == f], oof[fold == f]) for f in range(5)}
    improved = [f for f in range(5) if fold_auc[f] > base30_fold[f]]
    key = str(int(weight * 100))
    metrics["weight_diagnosis"][key] = {
        "auc": auc, "delta_vs_30": auc - base30_auc, "improved_folds_vs_30": improved,
        "fold_auc": {str(f): fold_auc[f] for f in range(5)},
    }
    if weight in (0.4, 0.5) and auc > base30_auc and len(improved) >= 4:
        path = RESULTS / f"submission_candidate_ebm{key}.csv"
        pd.DataFrame({"id": labels["test_id"], "is_fraud": pred}).to_csv(path, index=False)
        check = pd.read_csv(path)
        test_ids = pd.read_csv(ROOT / "data" / "test.csv", usecols=["id"])
        sample_ids = pd.read_csv(ROOT / "data" / "sample_submission.csv", usecols=["id"])
        assert len(check) == 299984 and check["id"].is_unique
        assert check["id"].equals(test_ids["id"]) and check["id"].equals(sample_ids["id"])
        assert np.isfinite(check["is_fraud"]).all() and check["is_fraud"].between(0, 1).all()
        metrics["weight_diagnosis"][key]["submission"] = {
            "rows": len(check), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "min": float(check["is_fraud"].min()), "max": float(check["is_fraud"].max()),
        }

for name in ("interactions0", "xgb_spw2", "xgb_spw3"):
    result = json.loads((EXPERIMENT / "runs" / f"{name}_fold0.json").read_text())
    metrics["single_factor_pilots"][name] = {
        "fold0_base50_auc": result["base50_auc"],
        "fold0_candidate50_auc": result["candidate50_auc"],
        "delta": result["candidate50_auc"] - result["base50_auc"],
        "selected_for_full_cv": False,
    }
z = np.load(EXPERIMENT / "runs" / "bins2048_fold0.npz")
j = z["index"]
base50 = 0.5 * high_oof[j] + 0.5 * ebm_oof[j]
candidate50 = 0.5 * high_oof[j] + 0.5 * z["val"]
metrics["single_factor_pilots"]["bins2048"] = {
    "fold0_base50_auc": roc_auc_score(y[j], base50),
    "fold0_candidate50_auc": roc_auc_score(y[j], candidate50),
    "delta": roc_auc_score(y[j], candidate50) - roc_auc_score(y[j], base50),
    "selected_for_full_cv": False,
    "note": "Predictions saved; model serialization failed before later script fix.",
}
(RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
print(json.dumps(metrics, indent=2), flush=True)
