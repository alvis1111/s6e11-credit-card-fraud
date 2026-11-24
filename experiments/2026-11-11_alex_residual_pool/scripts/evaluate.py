"""Screen the three Alex members absent from Part 12 at a fixed 10% rank-logit weight."""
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
PREVIOUS = ROOT / "experiments" / "2026-11-11_part12_wide_lm"
MEMBERS = {
    "catboost_tuned": "336839113ad09b30",
    "knn_rate": "989e37e5bd1f1063",
    "spline_glm": "spline_glm_88df84742d",
}
WEIGHT = 0.10
MIN_DELTA = 0.00005
MIN_POSITIVE_FOLDS = 4
CURRENT_BEST_SHA256 = "ec61a3c82c6b4c71cf5a1e4c269c8ebae6f55d951f53f7c180a1f6e10a558679"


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
assert len(y) == 699960 and len(test) == 299984
assert sha256(ROOT / "submissions" / "submission_best_0.95285.csv") == CURRENT_BEST_SHA256
manifest = json.loads((DATA / "oof_manifest.json").read_text(encoding="utf-8"))
dedup = json.loads((RESULTS / "dedup.json").read_text(encoding="utf-8"))
assert set(MEMBERS.values()) == {row["key"] for row in dedup["absent_from_part12"]}

previous = np.load(PREVIOUS / "results" / "predictions.npz")
base_oof = previous["oof"].astype(np.float64)
base_test = previous["test"].astype(np.float64)
outer_base = previous["outer_oof"].astype(np.float64)
assert base_oof.shape == (len(y),) and base_test.shape == (len(test),) and outer_base.shape == (len(y),)
assert abs(roc_auc_score(y, base_oof) - 0.9525651344492125) < 1e-12
assert abs(roc_auc_score(y, outer_base) - 0.9525651344492125) < 1e-12

meta_source = np.load(ROOT / "experiments" / "2026-11-03_digit_te_bag" / "results" / "production_predictions.npz")
meta_fold = meta_source["meta_fold"]
outer_fold = np.empty(len(y), dtype=np.int8)
public_fold = np.empty(len(y), dtype=np.int8)
for fold, (_, val_idx) in enumerate(StratifiedKFold(5, shuffle=True, random_state=314159).split(np.zeros(len(y)), y)):
    outer_fold[val_idx] = fold
for fold, (_, val_idx) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y)):
    public_fold[val_idx] = fold

spline_reference_path = DATA / "oof_glm_sb.npy"
spline_reference = np.load(spline_reference_path, allow_pickle=False).astype(np.float64)
assert spline_reference.shape == (len(y),) and np.isfinite(spline_reference).all()
loaded = {}
for name, key in MEMBERS.items():
    oof_path = DATA / f"oof_{key}.npy"
    test_path = DATA / f"test_{key}.npy"
    oof = np.load(oof_path, allow_pickle=False).astype(np.float64)
    test_pred = np.load(test_path, allow_pickle=False).astype(np.float64)
    assert oof.shape == (len(y),) and test_pred.shape == (len(test),)
    assert np.isfinite(oof).all() and np.isfinite(test_pred).all()
    assert ((oof >= 0) & (oof <= 1)).all() and ((test_pred >= 0) & (test_pred <= 1)).all()
    local_auc = roc_auc_score(y, oof)
    expected_auc = manifest[key]["oof_auc"]
    assert abs(local_auc - expected_auc) <= 0.000005, (name, local_auc, expected_auc)
    coverage = []
    for fold in range(5):
        values = oof[public_fold == fold]
        assert np.unique(values).size > 1 and np.isfinite(values).all()
        coverage.append({
            "fold": fold,
            "unique_values": int(np.unique(values).size),
            "zero_rows": int(np.count_nonzero(values == 0)),
            "auc": roc_auc_score(y[public_fold == fold], values),
        })
    duplicate_of = None
    duplicate_spearman = None
    duplicate_max_abs = None
    if name == "spline_glm":
        duplicate_spearman = float(spearmanr(oof, spline_reference).statistic)
        duplicate_max_abs = float(np.max(np.abs(oof - spline_reference)))
        if np.array_equal(rankdata(oof, method="average"), rankdata(spline_reference, method="average")):
            duplicate_of = "goodpjw2008:glm_sb"
    loaded[name] = {
        "key": key,
        "model": manifest[key]["name"],
        "oof": oof,
        "test": test_pred,
        "oof_auc": local_auc,
        "manifest_oof_auc": expected_auc,
        "spearman_with_part12": float(spearmanr(base_oof, oof).statistic),
        "oof_sha256": sha256(oof_path),
        "test_sha256": sha256(test_path),
        "public_seed42_fold_coverage": coverage,
        "duplicate_of": duplicate_of,
        "glm_sb_spearman": duplicate_spearman,
        "glm_sb_max_abs_difference": duplicate_max_abs,
    }

base_oof_logit = rank_logit(base_oof)
base_test_logit = rank_logit(base_test)
outer_base_logit = rank_logit(outer_base)
results = {}
predictions = {}
for name, value in loaded.items():
    member_oof_logit = rank_logit(value["oof"])
    member_test_logit = rank_logit(value["test"])
    blend_oof = expit((1 - WEIGHT) * base_oof_logit + WEIGHT * member_oof_logit)
    blend_test = expit((1 - WEIGHT) * base_test_logit + WEIGHT * member_test_logit)
    outer_blend = expit((1 - WEIGHT) * outer_base_logit + WEIGHT * member_oof_logit)
    production = evaluate_view(y, base_oof, blend_oof, meta_fold, "meta_fold")
    outer = evaluate_view(y, outer_base, outer_blend, outer_fold, "outer_fold")
    passed = bool(
        value["duplicate_of"] is None
        and production["delta"] >= MIN_DELTA and production["positive_folds"] >= MIN_POSITIVE_FOLDS
        and outer["delta"] >= MIN_DELTA and outer["positive_folds"] >= MIN_POSITIVE_FOLDS
    )
    results[name] = {
        "weight": WEIGHT,
        "eligible": value["duplicate_of"] is None,
        "production": production,
        "outer": outer,
        "passed": passed,
    }
    predictions[name] = {"oof": blend_oof, "test": blend_test, "outer_oof": outer_blend}

passing = [name for name, result in results.items() if result["passed"]]
selected = max(passing, key=lambda name: results[name]["production"]["delta"]) if passing else None
candidate_info = None
if selected is not None:
    score = results[selected]["production"]["blend_auc"]
    filename = f"submission_candidate_alex_{selected}_ranklogit10_oof_{score:.6f}.csv"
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
        "member": selected,
        "path": str(archive_path.relative_to(ROOT)),
        "rows": len(check),
        "sha256": sha256(archive_path),
        "min": float(check["is_fraud"].min()),
        "max": float(check["is_fraud"].max()),
        "root_submission_modified": False,
    }

metrics = {
    "source": "https://www.kaggle.com/datasets/alexchilton/s6e11-oof-predictions",
    "source_license": "CC0-1.0",
    "base": {
        "method": "Part 12 wide_lm_stack standalone",
        "public_lb": 0.95285,
        "production_oof_auc": roc_auc_score(y, base_oof),
        "outer_pooled_auc": roc_auc_score(y, outer_base),
    },
    "protocol": {
        "formula": "expit(0.90 * rank_logit(Part12) + 0.10 * rank_logit(Alex_member))",
        "weight": WEIGHT,
        "minimum_delta_each_view": MIN_DELTA,
        "minimum_positive_folds_each_view": MIN_POSITIVE_FOLDS,
        "candidate_selection": "Highest production OOF delta among nonduplicate members passing both views; no weight tuning or pooling.",
    },
    "members": {
        name: {k: v for k, v in value.items() if k not in ("oof", "test")}
        for name, value in loaded.items()
    },
    "spline_reference": {
        "file": spline_reference_path.name,
        "sha256": sha256(spline_reference_path),
        "auc": roc_auc_score(y, spline_reference),
    },
    "results": results,
    "selected": selected,
    "candidate": candidate_info,
    "validation_limit": "Exploratory fixed-weight blend of public OOF predictions, not a new fully nested evaluation. Both views reuse public OOF and are not independent confirmation of source selection.",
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
    )
summary = {
    "base": metrics["base"],
    "members": {
        name: {
            "oof_auc": value["oof_auc"],
            "spearman_with_part12": value["spearman_with_part12"],
            "duplicate_of": value["duplicate_of"],
            "glm_sb_spearman": value["glm_sb_spearman"],
            "glm_sb_max_abs_difference": value["glm_sb_max_abs_difference"],
        }
        for name, value in loaded.items()
    },
    "results": results,
    "selected": selected,
    "candidate": candidate_info,
}
print(json.dumps(summary, indent=2), flush=True)
