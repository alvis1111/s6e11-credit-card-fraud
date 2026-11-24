"""Screen fixed 10% rank blends with public GLM-boost and residual-MLP predictions."""
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = Path(__file__).resolve().parents[1]
PUBLIC = EXPERIMENT / "data" / "public"
RESULTS = EXPERIMENT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
SOURCE = "https://www.kaggle.com/datasets/goodpjw2008/s6e11-fraud-series-artifacts"
MEMBERS = {
    "gb_bag5": {"expected_auc": 0.951506},
    "gbn_bag5_w512": {"expected_auc": 0.951223},
    "gbn_bag5_w128": {"expected_auc": 0.951220},
}
WEIGHT = 0.10
MIN_DELTA = 0.00005
MIN_POSITIVE_FOLDS = 4


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def rank01(x):
    return rankdata(np.asarray(x), method="average") / len(x)


def fold_rows(y, fold_ids, baseline, candidate, fold_name):
    rows = []
    for fold in range(5):
        mask = fold_ids == fold
        before = roc_auc_score(y[mask], baseline[mask])
        after = roc_auc_score(y[mask], candidate[mask])
        rows.append({fold_name: fold, "base_auc": before, "blend_auc": after, "delta": after - before})
    return rows


def view_metrics(y, baseline, candidate, fold_ids, fold_name):
    rows = fold_rows(y, fold_ids, baseline, candidate, fold_name)
    return {
        "base_auc": roc_auc_score(y, baseline),
        "blend_auc": roc_auc_score(y, candidate),
        "delta": roc_auc_score(y, candidate) - roc_auc_score(y, baseline),
        "positive_folds": sum(row["delta"] > 0 for row in rows),
        "folds": rows,
    }


train = pd.read_csv(ROOT / "data" / "train.csv", usecols=["is_fraud"])
test = pd.read_csv(ROOT / "data" / "test.csv", usecols=["id"])
y = train["is_fraud"].to_numpy(dtype=np.int8)
assert len(y) == 699960 and len(test) == 299984

# Frozen public-best recipe: TE logit50 + 20% GPT-2 log-odds.
gpt30 = np.load(ROOT / "experiments" / "2026-11-04_gpt2_logit30" / "results" / "predictions.npz")
base_oof = gpt30["current20_oof"].astype(np.float64)
base_test = gpt30["current20_test"].astype(np.float64)
meta_source = np.load(ROOT / "experiments" / "2026-11-03_digit_te_bag" / "results" / "production_predictions.npz")
meta_fold = meta_source["meta_fold"]
assert meta_fold.shape == (len(y),)

# Existing outer-fold baseline, reconstructed exactly as in the GPT-2 30% review.
gpt_oof = np.load(ROOT / "experiments" / "2026-11-04_gpt2_public_blend" / "data" / "public" / "oof.npy")
outer_base = np.empty(len(y), dtype=np.float64)
outer_fold = np.empty(len(y), dtype=np.int8)
outer_splits = list(StratifiedKFold(5, shuffle=True, random_state=314159).split(np.zeros(len(y)), y))
for fold, (_, outer_val) in enumerate(outer_splits):
    z = np.load(ROOT / "experiments" / "2026-11-03_digit_te_bag" / "results" / f"outer{fold}_digit_te_stacked.npz")
    assert np.array_equal(z["outer_index"], outer_val)
    nested_te50 = expit(0.5 * logit(z["stacked"]) + 0.5 * logit(z["digit_te_bag"]))
    outer_base[outer_val] = expit(0.8 * logit(nested_te50) + 0.2 * gpt_oof[outer_val])
    outer_fold[outer_val] = fold

base_rank_oof = rank01(base_oof)
base_rank_test = rank01(base_test)
outer_base_rank = rank01(outer_base)
loaded = {}
for name, info in MEMBERS.items():
    oof_path = PUBLIC / f"{name}_oof.npy"
    test_path = PUBLIC / f"{name}_full.npy"
    oof = np.load(oof_path, allow_pickle=False).astype(np.float64)
    test_pred = np.load(test_path, allow_pickle=False).astype(np.float64)
    assert oof.shape == (len(y),) and test_pred.shape == (len(test),)
    assert np.isfinite(oof).all() and np.isfinite(test_pred).all()
    assert ((oof >= 0) & (oof <= 1)).all() and ((test_pred >= 0) & (test_pred <= 1)).all()
    auc = roc_auc_score(y, oof)
    assert abs(auc - info["expected_auc"]) < 1e-6, (name, auc)
    loaded[name] = {
        "oof_rank": rank01(oof),
        "test_rank": rank01(test_pred),
        "diagnostics": {
            "oof_auc": auc,
            "expected_rounded_auc": info["expected_auc"],
            "spearman_with_current20_oof": float(spearmanr(base_oof, oof).statistic),
            "oof_min": float(oof.min()), "oof_max": float(oof.max()),
            "test_min": float(test_pred.min()), "test_max": float(test_pred.max()),
            "oof_sha256": sha256(oof_path), "test_sha256": sha256(test_path),
        },
    }

# Three individual members plus an equal-rank pool of all three, all at one fixed 10% weight.
candidates = {name: (value["oof_rank"], value["test_rank"]) for name, value in loaded.items()}
candidates["residual_pool"] = (
    np.mean([value["oof_rank"] for value in loaded.values()], axis=0),
    np.mean([value["test_rank"] for value in loaded.values()], axis=0),
)
results = {}
predictions = {}
for name, (member_oof, member_test) in candidates.items():
    blend_oof = (1 - WEIGHT) * base_rank_oof + WEIGHT * member_oof
    blend_test = (1 - WEIGHT) * base_rank_test + WEIGHT * member_test
    outer_blend = (1 - WEIGHT) * outer_base_rank + WEIGHT * member_oof
    production = view_metrics(y, base_oof, blend_oof, meta_fold, "meta_fold")
    outer = view_metrics(y, outer_base, outer_blend, outer_fold, "outer_fold")
    passed = bool(
        production["delta"] >= MIN_DELTA and production["positive_folds"] >= MIN_POSITIVE_FOLDS
        and outer["delta"] >= MIN_DELTA and outer["positive_folds"] >= MIN_POSITIVE_FOLDS
    )
    results[name] = {"weight": WEIGHT, "production": production, "outer": outer, "passed": passed}
    predictions[name] = {"oof": blend_oof, "test": blend_test, "outer_oof": outer_blend}

passing = [name for name, result in results.items() if result["passed"]]
selected = max(passing, key=lambda name: results[name]["production"]["delta"]) if passing else None
candidate_info = None
if selected is not None:
    score = results[selected]["production"]["blend_auc"]
    filename = f"submission_candidate_public_{selected}_rank10_oof_{score:.6f}.csv"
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
        "member": selected, "path": str(archive_path.relative_to(ROOT)), "rows": len(check),
        "sha256": sha256(archive_path), "min": float(check["is_fraud"].min()),
        "max": float(check["is_fraud"].max()), "root_submission_modified": False,
    }

metrics = {
    "source": SOURCE,
    "source_license": "CC0-1.0, as reported by Kaggle CLI on 2026-11-06",
    "method_credits": "goodpjw2008 S6E11 Fraud Series Artifacts; GLM-boost built on megayak; residual MLP and other credits are documented in the source notebook",
    "protocol": {
        "formula": "0.90 * rank01(current20) + 0.10 * rank01(public_member)",
        "weight": WEIGHT, "minimum_delta_each_view": MIN_DELTA,
        "minimum_positive_folds_each_view": MIN_POSITIVE_FOLDS,
        "candidate_selection": "highest production OOF delta among candidates passing both views; no weight tuning",
    },
    "alignment": {
        "rows": {"train": len(y), "test": len(test)},
        "published_rounded_auc_checks_passed": True,
        "arrays_finite_and_in_unit_interval": True,
        "outer_baseline_expected_auc": 0.9512735395,
        "outer_baseline_actual_auc": roc_auc_score(y, outer_base),
    },
    "members": {name: value["diagnostics"] for name, value in loaded.items()},
    "results": results,
    "selected": selected,
    "candidate": candidate_info,
    "validation_limit": "Public member OOF predictions and local OOF are aligned by row and checked against published AUC, but this is an exploratory fixed-weight blend, not a new fully nested evaluation. The outer view reuses public OOF predictions and is not independent confirmation of source selection.",
    "root_submission_sha256_at_evaluation": sha256(ROOT / "submission.csv"),
}
(RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
if selected is not None:
    np.savez_compressed(
        RESULTS / "predictions.npz",
        oof=predictions[selected]["oof"], test=predictions[selected]["test"],
        outer_oof=predictions[selected]["outer_oof"], base_oof=base_oof,
        base_test=base_test, outer_base=outer_base,
    )
print(json.dumps({
    "members": metrics["members"], "results": results,
    "selected": selected, "candidate": candidate_info,
}, indent=2), flush=True)
