"""Evaluate an independent original-data model on top of the cached five-fold candidate."""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "experiments" / "2026-11-01_lb_0.94762" / "runs"
D2_PATH = ROOT / "experiments" / "2026-11-01_continue" / "runs" / "experiment3.npz"
CAT_COLS = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]


def load_previous(variant, n_train, n_test):
    oof = np.zeros(n_train)
    pred = np.zeros(n_test)
    for fold in range(5):
        z = np.load(RUNS / f"{variant}_fold{fold}.npz")
        oof[z["index"]] = z["val"]
        pred += z["pred"] / 5
    return oof, pred


def main():
    started = time.time()
    train = pd.read_csv(ROOT / "data" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv")
    source = pd.read_csv(ROOT / "data" / "original" / "credit_card_fraud_2026.csv")
    y = train["is_fraud"].to_numpy(dtype=np.int8)
    features = [c for c in train.columns if c not in ("id", "is_fraud")]

    combined = pd.concat([source[features], train[features], test[features]], ignore_index=True)
    for col in CAT_COLS:
        codes, categories = pd.factorize(combined[col])
        combined[col] = pd.Categorical.from_codes(codes, categories=categories)
    x_source = combined.iloc[: len(source)].copy()
    x_train = combined.iloc[len(source) : len(source) + len(train)].copy()
    x_test = combined.iloc[len(source) + len(train) :].copy()

    params = {
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "tree_method": "hist",
        "learning_rate": 0.03,
        "max_depth": 2,
        "min_child_weight": 20,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "seed": 42,
        "device": "cpu",
    }
    model = xgb.train(
        params,
        xgb.DMatrix(x_source, source["is_fraud"].to_numpy(), enable_categorical=True),
        num_boost_round=2000,
    )
    source_train_pred = model.predict(xgb.DMatrix(x_train, enable_categorical=True))
    source_test_pred = model.predict(xgb.DMatrix(x_test, enable_categorical=True))

    d2 = np.load(D2_PATH)
    old = {name: load_previous(name, len(train), len(test)) for name in ("lgb_old", "xgb_old", "cat_old")}
    base_oof = 0.125 * old["lgb_old"][0] + 0.175 * old["xgb_old"][0] + 0.20 * old["cat_old"][0] + 0.50 * d2["d2_s42_oof"]
    base_test = 0.125 * old["lgb_old"][1] + 0.175 * old["xgb_old"][1] + 0.20 * old["cat_old"][1] + 0.50 * d2["d2_s42_pred"]

    metrics = {
        "base_oof_auc": roc_auc_score(y, base_oof),
        "source_only_target_train_auc": roc_auc_score(y, source_train_pred),
        "source_rows": len(source),
        "source_fraud_rate": float(source["is_fraud"].mean()),
        "probability_blends": {},
        "rank_blends": {},
    }
    print(f"base: {metrics['base_oof_auc']:.9f}", flush=True)
    print(f"source only: {metrics['source_only_target_train_auc']:.9f}", flush=True)

    best = {"name": "base", "auc": metrics["base_oof_auc"], "pred": base_test, "weight": 0.0, "mode": "probability"}
    for weight in (0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10):
        oof = (1 - weight) * base_oof + weight * source_train_pred
        pred = (1 - weight) * base_test + weight * source_test_pred
        auc = roc_auc_score(y, oof)
        metrics["probability_blends"][str(weight)] = auc
        print(f"probability w={weight:.3f}: {auc:.9f}", flush=True)
        if auc > best["auc"]:
            best = {"name": f"source_probability_{weight:.3f}", "auc": auc, "pred": pred, "weight": weight, "mode": "probability"}

    base_rank = rankdata(base_oof) / len(base_oof)
    source_rank = rankdata(source_train_pred) / len(source_train_pred)
    base_test_rank = rankdata(base_test) / len(base_test)
    source_test_rank = rankdata(source_test_pred) / len(source_test_pred)
    for weight in (0.005, 0.01, 0.02, 0.03, 0.05):
        oof = (1 - weight) * base_rank + weight * source_rank
        auc = roc_auc_score(y, oof)
        metrics["rank_blends"][str(weight)] = auc
        print(f"rank w={weight:.3f}: {auc:.9f}", flush=True)
        if auc > best["auc"]:
            pred = (1 - weight) * base_test_rank + weight * source_test_rank
            best = {"name": f"source_rank_{weight:.3f}", "auc": auc, "pred": pred, "weight": weight, "mode": "rank"}

    (OUT / "results").mkdir(parents=True, exist_ok=True)
    np.savez(
        OUT / "results" / "source_predictions.npz",
        source_oof=source_train_pred,
        source_test=source_test_pred,
        base_oof=base_oof,
        base_test=base_test,
        selected_test=best["pred"],
    )
    serializable_metrics = dict(metrics)
    serializable_metrics["selected"] = {k: v for k, v in best.items() if k != "pred"}
    serializable_metrics["elapsed_seconds"] = time.time() - started
    (OUT / "results" / "metrics.json").write_text(json.dumps(serializable_metrics, indent=2), encoding="utf-8")

    if best["name"] != "base":
        submission = pd.DataFrame({"id": test["id"], "is_fraud": best["pred"]})
        submission.to_csv(OUT / "results" / "submission_candidate.csv", index=False)
    print(f"selected: {best['name']} OOF {best['auc']:.9f}", flush=True)
    print(f"elapsed: {time.time() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
