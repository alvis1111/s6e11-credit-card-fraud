"""Fold-0 pilot for regularization around the cached depth-2 XGBoost model."""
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
train_idx, val_idx = next(StratifiedKFold(5, shuffle=True, random_state=42).split(x, y))

cached = np.load(ROOT / "experiments" / "2026-11-01_continue" / "runs" / "experiment3.npz")["d2_s42_oof"]
print(f"cached_d2 fold0: {roc_auc_score(y[val_idx], cached[val_idx]):.9f}", flush=True)

variants = {
    "mcw5": {"min_child_weight": 5},
    "mcw50": {"min_child_weight": 50},
    "mcw100": {"min_child_weight": 100},
    "lambda5": {"reg_lambda": 5.0},
}
metrics = {}
for name, changes in variants.items():
    started = time.time()
    xa, xb = x.iloc[train_idx].copy(), x.iloc[val_idx].copy()
    for col in CAT_COLS:
        dtype = pd.CategoricalDtype(categories=np.sort(x[col].unique()))
        xa[col] = xa[col].astype(dtype)
        xb[col] = xb[col].astype(dtype)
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
        **changes,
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
    pred = model.predict(xgb.DMatrix(xb, enable_categorical=True), iteration_range=(0, best))
    auc = roc_auc_score(y[val_idx], pred)
    metrics[name] = {"auc": auc, "best_iteration": model.best_iteration, "seconds": time.time() - started, "changes": changes}
    np.savez(OUT / f"{name}_fold0.npz", index=val_idx, val=pred)
    print(f"{name}: {auc:.9f}; rounds={best}; seconds={time.time() - started:.1f}", flush=True)
(OUT / "pilot_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
