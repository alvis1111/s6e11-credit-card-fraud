"""Test scale_pos_weight on the fixed depth-2, max_bin=4096 XGBoost model."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = Path(__file__).resolve().parents[1]
OUT = EXPERIMENT / "runs"
OUT.mkdir(parents=True, exist_ok=True)
HIGH_RUNS = ROOT / "experiments" / "2026-11-02_high_bin_ebm" / "runs"
REFINED = np.load(ROOT / "experiments" / "2026-11-02_ebm_refine" / "results" / "predictions.npz")
CAT = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]

parser = argparse.ArgumentParser()
parser.add_argument("--weight", type=float, choices=(2.0, 3.0), required=True)
parser.add_argument("--folds", type=int, nargs="+", required=True)
args = parser.parse_args()
raw = pd.read_csv(ROOT / "data" / "train.csv")
test = pd.read_csv(ROOT / "data" / "test.csv")
y = raw["is_fraud"].to_numpy(dtype=np.int8)
x = raw.drop(columns=["id", "is_fraud"])
xt = test.drop(columns="id")
levels = {}
for col in CAT:
    codes, unique = pd.factorize(pd.concat([x[col], xt[col]]))
    levels[col] = unique
    x[col] = codes[: len(x)]
    xt[col] = codes[len(x) :]
splits = list(StratifiedKFold(5, shuffle=True, random_state=42).split(x, y))
refined_oof = REFINED["refined_ebm_oof"]

for fold in args.folds:
    name = f"xgb_spw{int(args.weight)}"
    dest = OUT / f"{name}_fold{fold}.npz"
    if dest.exists():
        print(f"CACHED {name} fold={fold}", flush=True)
        continue
    train_idx, val_idx = splits[fold]
    lgb = np.load(HIGH_RUNS / f"lgb2047_fold{fold}.npz")
    old_xgb = np.load(HIGH_RUNS / f"xgb_bin4096_fold{fold}.npz")
    base50 = 0.25 * old_xgb["val"] + 0.25 * lgb["val"] + 0.5 * refined_oof[val_idx]
    started = time.time()
    a, b, c = x.iloc[train_idx].copy(), x.iloc[val_idx].copy(), xt.copy()
    for col in CAT:
        dtype = pd.CategoricalDtype(categories=np.arange(len(levels[col])))
        for frame in (a, b, c):
            frame[col] = frame[col].astype(dtype)
    params = {
        "objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist",
        "device": "cpu", "max_depth": 2, "min_child_weight": 20,
        "learning_rate": 0.03, "subsample": 1.0, "colsample_bytree": 1.0,
        "reg_alpha": 0.1, "reg_lambda": 1.0, "seed": 42, "nthread": 8,
        "max_bin": 4096, "scale_pos_weight": args.weight,
    }
    da = xgb.DMatrix(a, y[train_idx], enable_categorical=True, nthread=8)
    db = xgb.DMatrix(b, y[val_idx], enable_categorical=True, nthread=8)
    dc = xgb.DMatrix(c, enable_categorical=True, nthread=8)
    model = xgb.train(params, da, num_boost_round=8000, evals=[(db, "valid")], early_stopping_rounds=400, verbose_eval=False)
    best = model.best_iteration + 1
    val_pred = model.predict(db, iteration_range=(0, best))
    test_pred = model.predict(dc, iteration_range=(0, best))
    candidate50 = 0.25 * val_pred + 0.25 * lgb["val"] + 0.5 * refined_oof[val_idx]
    result = {
        "variant": name, "fold": fold, "seconds": time.time() - started,
        "best_iteration": model.best_iteration, "auc": roc_auc_score(y[val_idx], val_pred),
        "base50_auc": roc_auc_score(y[val_idx], base50),
        "candidate50_auc": roc_auc_score(y[val_idx], candidate50),
        "params": params,
    }
    np.savez_compressed(dest, index=val_idx, val=val_pred, pred=test_pred)
    model.save_model(dest.with_suffix(".ubj"))
    dest.with_suffix(".json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("RESULT " + json.dumps({k: v for k, v in result.items() if k != "params"}), flush=True)
    del a, b, c, da, db, dc, model
