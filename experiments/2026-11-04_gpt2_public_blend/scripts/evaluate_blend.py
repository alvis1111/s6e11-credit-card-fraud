"""Verify public GPT-2 predictions and evaluate fixed 5/10/20% logit blends."""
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
PUBLIC = EXPERIMENT / "data" / "public"
RESULTS = EXPERIMENT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


manifest = json.loads((PUBLIC / "manifest.json").read_text(encoding="utf-8"))
train_hash = sha256(ROOT / "data" / "train.csv")
test_hash = sha256(ROOT / "data" / "test.csv")
assert train_hash == manifest["inputs"]["train_csv"]["sha256"]
assert test_hash == manifest["inputs"]["test_csv"]["sha256"]
for name in ("oof.npy", "test.npy"):
    assert sha256(PUBLIC / name) == manifest["sha256"][name]
assert sha256(PUBLIC / "fold_ids.npy") == manifest["inputs"]["fold_ids"]["sha256"]

train = pd.read_csv(ROOT / "data" / "train.csv", usecols=["is_fraud"])
test = pd.read_csv(ROOT / "data" / "test.csv", usecols=["id"])
y = train["is_fraud"].to_numpy(dtype=np.int8)
gpt_oof = np.load(PUBLIC / "oof.npy")
gpt_test = np.load(PUBLIC / "test.npy")
gpt_fold = np.load(PUBLIC / "fold_ids.npy")
assert gpt_oof.shape == (699960,) and gpt_test.shape == (299984,) and gpt_fold.shape == (699960,)
assert np.isfinite(gpt_oof).all() and np.isfinite(gpt_test).all()
expected_fold = np.empty(len(y), dtype=np.int8)
for fold, (_, val_idx) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y)):
    expected_fold[val_idx] = fold
assert np.array_equal(gpt_fold, expected_fold)

gpt_auc = roc_auc_score(y, gpt_oof)
assert abs(gpt_auc - manifest["auc"]["pooled"]) < 1e-12
gpt_fold_metrics = []
for fold in range(5):
    mask = gpt_fold == fold
    score = roc_auc_score(y[mask], gpt_oof[mask])
    expected = manifest["per_fold"][fold]["auc"]
    assert abs(score - expected) < 1e-12
    gpt_fold_metrics.append({"fold": fold, "rows": int(mask.sum()), "auc": score})

base = np.load(ROOT / "experiments" / "2026-11-04_te_logit50" / "results" / "predictions.npz")
meta_source = np.load(ROOT / "experiments" / "2026-11-03_digit_te_bag" / "results" / "production_predictions.npz")
base_oof, base_test, meta_fold = base["oof"], base["test"], meta_source["meta_fold"]
base_score = roc_auc_score(y, base_oof)
base_logit, gpt_test_logit = logit(base_oof), gpt_test.astype(np.float64)
base_test_logit = logit(base_test)
weights = (0.05, 0.10, 0.20)
weight_results = []
predictions = {}
for weight in weights:
    oof = expit((1 - weight) * base_logit + weight * gpt_oof)
    test_pred = expit((1 - weight) * base_test_logit + weight * gpt_test_logit)
    score = roc_auc_score(y, oof)
    folds = []
    for fold in range(5):
        mask = meta_fold == fold
        before = roc_auc_score(y[mask], base_oof[mask])
        after = roc_auc_score(y[mask], oof[mask])
        folds.append({"fold": fold, "base_auc": before, "blend_auc": after, "delta": after - before})
    result = {
        "gpt_weight": weight,
        "oof_auc": score,
        "delta_vs_te_logit50": score - base_score,
        "positive_meta_folds": sum(f["delta"] > 0 for f in folds),
        "meta_folds": folds,
    }
    result["passed"] = result["delta_vs_te_logit50"] >= 0.00005 and result["positive_meta_folds"] >= 4
    weight_results.append(result)
    predictions[f"oof_{int(weight * 100)}"] = oof
    predictions[f"test_{int(weight * 100)}"] = test_pred

passing = [r for r in weight_results if r["passed"]]
selected = max(passing, key=lambda r: r["oof_auc"]) if passing else None
candidate_info = None
if selected is not None:
    pct = int(selected["gpt_weight"] * 100)
    filename = f"submission_candidate_gpt2_logit{pct}_oof_{selected['oof_auc']:.6f}.csv"
    result_path = RESULTS / filename
    pd.DataFrame({"id": test["id"], "is_fraud": predictions[f"test_{pct}"]}).to_csv(result_path, index=False)
    archive_path = ROOT / "submissions" / filename
    shutil.copyfile(result_path, archive_path)
    check = pd.read_csv(archive_path)
    sample_ids = pd.read_csv(ROOT / "data" / "sample_submission.csv", usecols=["id"])
    assert len(check) == 299984 and check["id"].is_unique
    assert check["id"].equals(test["id"]) and check["id"].equals(sample_ids["id"])
    assert np.isfinite(check["is_fraud"]).all() and check["is_fraud"].between(0, 1).all()
    assert result_path.read_bytes() == archive_path.read_bytes()
    candidate_info = {
        "path": str(archive_path.relative_to(ROOT)),
        "rows": len(check),
        "sha256": sha256(archive_path),
        "min": float(check["is_fraud"].min()),
        "max": float(check["is_fraud"].max()),
        "root_submission_modified": False,
    }

metrics = {
    "source": "https://www.kaggle.com/datasets/masayakawamata/s6e11-gpt2-target-first-oof",
    "source_license": "CC BY 4.0; attribute Masaya Kawamata and retain method credits",
    "alignment": {
        "train_csv_sha256": train_hash,
        "test_csv_sha256": test_hash,
        "csv_hashes_match_manifest": True,
        "npy_hashes_match_manifest": True,
        "fold_ids_match_stratified_seed42": True,
    },
    "gpt2": {
        "output": "log-odds",
        "pooled_oof_auc": gpt_auc,
        "reverse_auc": roc_auc_score(y, -gpt_oof),
        "oof_min": float(gpt_oof.min()),
        "oof_max": float(gpt_oof.max()),
        "oof_mean": float(gpt_oof.mean()),
        "oof_std": float(gpt_oof.std()),
        "folds": gpt_fold_metrics,
    },
    "base": {"method": "TE logit50", "oof_auc": base_score},
    "protocol": {
        "formula": "expit((1-w) * logit(TE_logit50) + w * GPT2_log_odds)",
        "weights": list(weights),
        "minimum_delta": 0.00005,
        "minimum_positive_meta_folds": 4,
    },
    "results": weight_results,
    "selected": selected,
    "candidate": candidate_info,
    "validation_limit": "Public OOF and local production OOF use different base CV workflows. Blend scores are exploratory, not a new fully nested evaluation; weight selection and scoring use the same OOF.",
    "root_submission_sha256_at_evaluation": sha256(ROOT / "submission.csv"),
}
(RESULTS / "blend_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
np.savez_compressed(RESULTS / "predictions.npz", **predictions)
print(json.dumps({"gpt2_oof_auc": gpt_auc, "base_oof_auc": base_score, "results": weight_results, "candidate": candidate_info}, indent=2), flush=True)
