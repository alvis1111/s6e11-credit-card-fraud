"""Train selected folds of the depth-2 XGBoost seed ensemble."""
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
OUT = Path(__file__).resolve().parents[1] / "runs"
OUT.mkdir(parents=True, exist_ok=True)
CAT_COLS = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--folds", type=int, nargs="+", required=True)
args = parser.parse_args()

train = pd.read_csv(ROOT / "data" / "train.csv")
test = pd.read_csv(ROOT / "data" / "test.csv")
y = train["is_fraud"].to_numpy(dtype=np.int8)
features = [c for c in train.columns if c not in ("id", "is_fraud")]
x = train[features].copy()
x_test = test[features].copy()
for col in CAT_COLS:
    codes, _ = pd.factorize(pd.concat([x[col], x_test[col]]))
    x[col] = codes[: len(x)]
    x_test[col] = codes[len(x) :]
splits = list(StratifiedKFold(5, shuffle=True, random_state=42).split(x, y))

for fold in args.folds:
    destination = OUT / f"d2_s{args.seed}_fold{fold}.npz"
    if destination.exists():
        print(f"skip existing {destination.name}", flush=True)
        continue
    started = time.time()
    train_idx, val_idx = splits[fold]
    xa, xb, xt = x.iloc[train_idx].copy(), x.iloc[val_idx].copy(), x_test.copy()
    for col in CAT_COLS:
        dtype = pd.CategoricalDtype(categories=np.sort(x[col].unique()))
        for frame in (xa, xb, xt):
            frame[col] = frame[col].astype(dtype)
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
        "seed": args.seed,
        "device": "cpu",
    }
    model = xgb.train(
        params,
        xgb.DMatrix(xa, y[train_idx], enable_categorical=True),
        num_boost_round=6000,
        evals=[(xgb.DMatrix(xb, y[val_idx], enable_categorical=True), "validation")],
        early_stopping_rounds=300,
        verbose_eval=False,
    )
    best = model.best_iteration + 1
    val_pred = model.predict(xgb.DMatrix(xb, enable_categorical=True), iteration_range=(0, best))
    test_pred = model.predict(xgb.DMatrix(xt, enable_categorical=True), iteration_range=(0, best))
    auc = roc_auc_score(y[val_idx], val_pred)
    np.savez(destination, index=val_idx, val=val_pred, pred=test_pred)
    metadata = {
        "seed": args.seed,
        "fold": fold,
        "auc": auc,
        "best_iteration": model.best_iteration,
        "seconds": time.time() - started,
        "params": params,
    }
    (OUT / f"d2_s{args.seed}_fold{fold}.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(
        f"seed={args.seed} fold={fold} auc={auc:.9f} rounds={best} seconds={time.time() - started:.1f}",
        flush=True,
    )
