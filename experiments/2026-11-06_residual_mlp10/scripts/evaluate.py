"""Screen fixed 10% residual-MLP additions on top of the confirmed GLM-Boost blend."""
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = Path(__file__).resolve().parents[1]
PREVIOUS = ROOT / "experiments" / "2026-11-06_public_residual_blend"
PUBLIC = PREVIOUS / "data" / "public"
RESULTS = EXPERIMENT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
MEMBERS = ("gbn_bag5_w512", "gbn_bag5_w128")
WEIGHT = 0.10
MIN_DELTA = 0.00005
MIN_POSITIVE_FOLDS = 4


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rank01(x):
    return rankdata(np.asarray(x), method="average") / len(x)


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
        "base_auc": base_auc, "blend_auc": blend_auc, "delta": blend_auc - base_auc,
        "positive_folds": sum(row["delta"] > 0 for row in folds), "folds": folds,
    }


train = pd.read_csv(ROOT / "data" / "train.csv", usecols=["is_fraud"])
test = pd.read_csv(ROOT / "data" / "test.csv", usecols=["id"])
y = train["is_fraud"].to_numpy(dtype=np.int8)
previous_predictions = np.load(PREVIOUS / "results" / "predictions.npz")
base_oof = previous_predictions["oof"].astype(np.float64)
base_test = previous_predictions["test"].astype(np.float64)
outer_base = previous_predictions["outer_oof"].astype(np.float64)
assert base_oof.shape == (len(y),) and base_test.shape == (len(test),) and outer_base.shape == (len(y),)
assert sha256(ROOT / "submissions" / "submission_best_0.95179.csv") == "8d6486e9a5204ebd95da5f5004c7aedbb435ee182dbe4dfec4f4dc926f8cde9a"

meta_source = np.load(ROOT / "experiments" / "2026-11-03_digit_te_bag" / "results" / "production_predictions.npz")
meta_fold = meta_source["meta_fold"]
outer_fold = np.empty(len(y), dtype=np.int8)
for fold, (_, val_idx) in enumerate(StratifiedKFold(5, shuffle=True, random_state=314159).split(np.zeros(len(y)), y)):
    outer_fold[val_idx] = fold

previous_metrics = json.loads((PREVIOUS / "results" / "metrics.json").read_text(encoding="utf-8"))
loaded = {}
for name in MEMBERS:
    oof_path = PUBLIC / f"{name}_oof.npy"
    test_path = PUBLIC / f"{name}_full.npy"
    assert sha256(oof_path) == previous_metrics["members"][name]["oof_sha256"]
    assert sha256(test_path) == previous_metrics["members"][name]["test_sha256"]
    oof = np.load(oof_path, allow_pickle=False).astype(np.float64)
    test_pred = np.load(test_path, allow_pickle=False).astype(np.float64)
    assert oof.shape == (len(y),) and test_pred.shape == (len(test),)
    assert np.isfinite(oof).all() and np.isfinite(test_pred).all()
    loaded[name] = {
        "oof_rank": rank01(oof), "test_rank": rank01(test_pred),
        "oof_auc": roc_auc_score(y, oof),
        "spearman_with_glm_boost_blend": float(spearmanr(base_oof, oof).statistic),
    }

candidates = {name: (value["oof_rank"], value["test_rank"]) for name, value in loaded.items()}
candidates["mlp_pool"] = (
    np.mean([value["oof_rank"] for value in loaded.values()], axis=0),
    np.mean([value["test_rank"] for value in loaded.values()], axis=0),
)
base_rank_oof = rank01(base_oof)
base_rank_test = rank01(base_test)
outer_base_rank = rank01(outer_base)
results = {}
predictions = {}
for name, (member_oof, member_test) in candidates.items():
    blend_oof = (1 - WEIGHT) * base_rank_oof + WEIGHT * member_oof
    blend_test = (1 - WEIGHT) * base_rank_test + WEIGHT * member_test
    outer_blend = (1 - WEIGHT) * outer_base_rank + WEIGHT * member_oof
    production = evaluate_view(y, base_oof, blend_oof, meta_fold, "meta_fold")
    outer = evaluate_view(y, outer_base, outer_blend, outer_fold, "outer_fold")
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
    filename = f"submission_candidate_residual_{selected}_rank10_oof_{score:.6f}.csv"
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
    "source": previous_metrics["source"], "source_license": previous_metrics["source_license"],
    "base": {
        "method": "public-best TE logit50 + 20% GPT-2, then fixed 10% GLM-Boost rank blend",
        "public_lb": 0.95179, "production_oof_auc": roc_auc_score(y, base_oof),
        "outer_pooled_auc": roc_auc_score(y, outer_base),
    },
    "protocol": {
        "formula": "0.90 * rank01(GLM_Boost_blend) + 0.10 * rank01(residual_MLP)",
        "weight": WEIGHT, "minimum_delta_each_view": MIN_DELTA,
        "minimum_positive_folds_each_view": MIN_POSITIVE_FOLDS,
        "candidate_selection": "highest production OOF delta among candidates passing both views; no weight tuning",
    },
    "members": {
        name: {k: v for k, v in value.items() if k not in ("oof_rank", "test_rank")}
        for name, value in loaded.items()
    },
    "results": results, "selected": selected, "candidate": candidate_info,
    "validation_limit": "Exploratory fixed-weight blend of public and local OOF predictions, not a new fully nested evaluation. The outer view reuses public OOF and is not independent confirmation of source selection.",
    "root_submission_sha256_at_evaluation": sha256(ROOT / "submission.csv"),
}
(RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
if selected is not None:
    np.savez_compressed(
        RESULTS / "predictions.npz", oof=predictions[selected]["oof"],
        test=predictions[selected]["test"], outer_oof=predictions[selected]["outer_oof"],
        base_oof=base_oof, base_test=base_test, outer_base=outer_base,
    )
print(json.dumps({"base": metrics["base"], "results": results, "selected": selected, "candidate": candidate_info}, indent=2), flush=True)
