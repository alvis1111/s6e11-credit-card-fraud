"""Audit Part 12 wide-LM predictions and screen four predeclared rank-logit weights."""
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = Path(__file__).resolve().parents[1]
DATA = EXPERIMENT / "data"
RESULTS = EXPERIMENT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
PREVIOUS = ROOT / "experiments" / "2026-11-06_residual_mlp10"
WEIGHTS = (0.0, 0.5, 0.8, 1.0)
MIN_DELTA = 0.00005
MIN_POSITIVE_FOLDS = 4
REFERENCE_OOF = 0.9525651
CURRENT_BEST_SHA256 = "7910a4d172cf848077c7c08f8eca1bdc7d5d0cb5f64ae818483ea2ea158229ea"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rank_logit(x):
    x = np.asarray(x, dtype=np.float64)
    return logit(rankdata(x, method="average") / (len(x) + 1.0))


def evaluate_view(y, baseline, candidate, fold_ids, fold_name):
    folds = []
    for fold in range(5):
        mask = fold_ids == fold
        before = roc_auc_score(y[mask], baseline[mask])
        after = roc_auc_score(y[mask], candidate[mask])
        folds.append({fold_name: fold, "base_auc": before, "blend_auc": after, "delta": after - before})
    base_auc = roc_auc_score(y, baseline)
    blend_auc = roc_auc_score(y, candidate)
    return {
        "base_auc": base_auc,
        "blend_auc": blend_auc,
        "delta": blend_auc - base_auc,
        "positive_folds": sum(row["delta"] > 0 for row in folds),
        "folds": folds,
    }


train = pd.read_csv(ROOT / "data" / "train.csv", usecols=["is_fraud"])
test = pd.read_csv(ROOT / "data" / "test.csv", usecols=["id"])
y = train["is_fraud"].to_numpy(dtype=np.int8)
assert sha256(ROOT / "submissions" / "submission_best_0.95186.csv") == CURRENT_BEST_SHA256

paths = {
    "oof": DATA / "wide_lm_stack_nested.npy",
    "test": DATA / "wide_lm_stack_test.npy",
    "members": DATA / "wide_lm_stack_members.csv",
    "metadata": DATA / "dataset-metadata.json",
}
for path in paths.values():
    assert path.is_file(), path
part12_oof = np.load(paths["oof"], allow_pickle=False).astype(np.float64)
part12_test = np.load(paths["test"], allow_pickle=False).astype(np.float64)
assert part12_oof.shape == (len(y),) and part12_test.shape == (len(test),)
assert len(y) == 699960 and len(test) == 299984
assert np.isfinite(part12_oof).all() and np.isfinite(part12_test).all()
assert ((part12_oof >= 0) & (part12_oof <= 1)).all()
assert ((part12_test >= 0) & (part12_test <= 1)).all()
part12_auc = roc_auc_score(y, part12_oof)
assert abs(part12_auc - REFERENCE_OOF) < 0.00005, part12_auc

members = pd.read_csv(paths["members"])
assert len(members) == 201 and members["member"].is_unique
assert "megayak:lm" in set(members["member"])

public_fold = np.empty(len(y), dtype=np.int8)
for fold, (_, val_idx) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y)):
    public_fold[val_idx] = fold
coverage = []
for fold in range(5):
    values = part12_oof[public_fold == fold]
    assert np.isfinite(values).all() and np.unique(values).size > 1
    assert np.count_nonzero(values) > 0
    coverage.append({
        "fold": fold,
        "rows": len(values),
        "unique_values": int(np.unique(values).size),
        "zero_rows": int(np.count_nonzero(values == 0)),
        "min": float(values.min()),
        "max": float(values.max()),
        "auc": roc_auc_score(y[public_fold == fold], values),
    })

previous = np.load(PREVIOUS / "results" / "predictions.npz")
base_oof = previous["oof"].astype(np.float64)
base_test = previous["test"].astype(np.float64)
outer_base = previous["outer_oof"].astype(np.float64)
assert base_oof.shape == (len(y),) and base_test.shape == (len(test),) and outer_base.shape == (len(y),)
assert abs(roc_auc_score(y, base_oof) - 0.9517463604311548) < 1e-12
assert abs(roc_auc_score(y, outer_base) - 0.9515835678286411) < 1e-12

meta_source = np.load(ROOT / "experiments" / "2026-11-03_digit_te_bag" / "results" / "production_predictions.npz")
meta_fold = meta_source["meta_fold"]
outer_fold = np.empty(len(y), dtype=np.int8)
for fold, (_, val_idx) in enumerate(StratifiedKFold(5, shuffle=True, random_state=314159).split(np.zeros(len(y)), y)):
    outer_fold[val_idx] = fold

base_oof_logit = rank_logit(base_oof)
base_test_logit = rank_logit(base_test)
outer_base_logit = rank_logit(outer_base)
part12_oof_logit = rank_logit(part12_oof)
part12_test_logit = rank_logit(part12_test)
results = {}
predictions = {}
for weight in WEIGHTS:
    blend_oof = expit((1 - weight) * base_oof_logit + weight * part12_oof_logit)
    blend_test = expit((1 - weight) * base_test_logit + weight * part12_test_logit)
    outer_blend = expit((1 - weight) * outer_base_logit + weight * part12_oof_logit)
    production = evaluate_view(y, base_oof, blend_oof, meta_fold, "meta_fold")
    outer = evaluate_view(y, outer_base, outer_blend, outer_fold, "outer_fold")
    passed = bool(
        weight > 0
        and production["delta"] >= MIN_DELTA and production["positive_folds"] >= MIN_POSITIVE_FOLDS
        and outer["delta"] >= MIN_DELTA and outer["positive_folds"] >= MIN_POSITIVE_FOLDS
    )
    key = f"w{int(weight * 100):03d}"
    results[key] = {"weight": weight, "production": production, "outer": outer, "passed": passed}
    predictions[key] = {"oof": blend_oof, "test": blend_test, "outer_oof": outer_blend}

passing = [key for key, result in results.items() if result["passed"]]
selected = max(passing, key=lambda key: results[key]["production"]["delta"]) if passing else None
candidate_info = None
if selected is not None:
    score = results[selected]["production"]["blend_auc"]
    weight_percent = int(results[selected]["weight"] * 100)
    filename = f"submission_candidate_part12_wide_lm_ranklogit{weight_percent}_oof_{score:.6f}.csv"
    result_path = RESULTS / filename
    pd.DataFrame({"id": test["id"], "is_fraud": predictions[selected]["test"]}).to_csv(result_path, index=False)
    archive_path = ROOT / "submissions" / filename
    shutil.copyfile(result_path, archive_path)
    check = pd.read_csv(archive_path)
    sample_ids = pd.read_csv(ROOT / "data" / "sample_submission.csv", usecols=["id"])
    assert len(check) == 299984 and check["id"].is_unique
    assert check["id"].equals(test["id"]) and check["id"].equals(sample_ids["id"])
    assert np.isfinite(check["is_fraud"]).all() and check["is_fraud"].between(0, 1).all()
    assert result_path.read_bytes() == archive_path.read_bytes()
    candidate_info = {
        "weight": results[selected]["weight"],
        "path": str(archive_path.relative_to(ROOT)),
        "rows": len(check),
        "sha256": sha256(archive_path),
        "min": float(check["is_fraud"].min()),
        "max": float(check["is_fraud"].max()),
        "root_submission_modified": False,
    }

metrics = {
    "source": "https://www.kaggle.com/datasets/goodpjw2008/s6e11-fraud-series-artifacts",
    "source_license": "CC0-1.0",
    "downloaded_at": "2026-11-11 Asia/Shanghai",
    "files": {
        key: {
            "name": path.name,
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
        for key, path in paths.items()
    },
    "audit": {
        "oof_dtype_on_disk": str(np.load(paths["oof"], mmap_mode="r", allow_pickle=False).dtype),
        "test_dtype_on_disk": str(np.load(paths["test"], mmap_mode="r", allow_pickle=False).dtype),
        "oof_rows": len(part12_oof),
        "test_rows": len(part12_test),
        "oof_min": float(part12_oof.min()),
        "oof_max": float(part12_oof.max()),
        "test_min": float(part12_test.min()),
        "test_max": float(part12_test.max()),
        "local_oof_auc": part12_auc,
        "reference_oof_auc_from_review": REFERENCE_OOF,
        "member_count": len(members),
        "spearman_with_current_best": float(spearmanr(base_oof, part12_oof).statistic),
        "public_seed42_fold_coverage": coverage,
        "row_order_basis": "Dataset metadata declares train.csv/test.csv row order; arrays contain no explicit IDs, so test row order is not independently proven by the arrays themselves.",
        "training_scope": "Author describes a converged logistic stack over 201 same-fold members, including megayak target-first LM. This audit does not independently reconstruct upstream member training or prove fully nested source selection.",
    },
    "base": {
        "public_lb": 0.95186,
        "production_oof_auc": roc_auc_score(y, base_oof),
        "outer_pooled_auc": roc_auc_score(y, outer_base),
        "sha256": sha256(ROOT / "submissions" / "submission_best_0.95186.csv"),
    },
    "protocol": {
        "transform": "expit((1-w) * logit(rankdata(base)/(n+1)) + w * logit(rankdata(part12)/(n+1)))",
        "weights": WEIGHTS,
        "minimum_delta_each_nonzero_view": MIN_DELTA,
        "minimum_positive_folds_each_nonzero_view": MIN_POSITIVE_FOLDS,
        "candidate_selection": "Highest production OOF delta among nonzero weights passing both views; no other weights tested.",
    },
    "results": results,
    "selected": selected,
    "candidate": candidate_info,
    "validation_limit": "Exploratory blend of public and local OOF predictions, not a new fully nested evaluation. The outer view reuses public OOF and is not independent confirmation of Part 12 source selection.",
}
(RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
if selected is not None:
    np.savez_compressed(
        RESULTS / "predictions.npz",
        oof=predictions[selected]["oof"],
        test=predictions[selected]["test"],
        outer_oof=predictions[selected]["outer_oof"],
        base_oof=base_oof,
        base_test=base_test,
        outer_base=outer_base,
        part12_oof=part12_oof,
        part12_test=part12_test,
    )
print(json.dumps({
    "audit": metrics["audit"],
    "base": metrics["base"],
    "results": results,
    "selected": selected,
    "candidate": candidate_info,
}, indent=2), flush=True)
