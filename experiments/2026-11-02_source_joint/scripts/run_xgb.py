"""One-fold high-bin XGBoost with low-weight original data added to competition training."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = Path(__file__).resolve().parents[1]
RUNS = EXPERIMENT / "runs"
RESULTS = EXPERIMENT / "results"
RUNS.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)
CAT = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]

parser = argparse.ArgumentParser()
parser.add_argument("--weight", type=float, required=True, choices=(0.1, 0.3))
args = parser.parse_args()
weight_label = str(args.weight).replace(".", "p")
dest = RUNS / f"xgb_source_w{weight_label}_fold0.npz"
if dest.exists():
    print(f"CACHED weight={args.weight}", flush=True)
    raise SystemExit
train = pd.read_csv(ROOT / "data" / "train.csv")
test = pd.read_csv(ROOT / "data" / "test.csv")
source = pd.read_csv(ROOT / "data" / "original" / "credit_card_fraud_2026.csv")
y = train["is_fraud"].to_numpy(dtype=np.int8)
features = [c for c in train.columns if c not in ("id", "is_fraud")]
base = np.load(ROOT / "experiments" / "2026-11-02_repeated_cv" / "runs" / "xgb_fold0.npz")
lgb = np.load(ROOT / "experiments" / "2026-11-02_repeated_cv" / "runs" / "lgb_fold0.npz")
ebm = np.load(ROOT / "experiments" / "2026-11-02_repeated_cv_full_ebm" / "results" / "predictions.npz")
stacking = np.load(ROOT / "experiments" / "2026-11-02_regularized_stacking" / "results" / "predictions.npz")
val_idx = base["index"]
train_idx = np.setdiff1d(np.arange(len(y)), val_idx)
assert np.array_equal(val_idx, lgb["index"])
combined = pd.concat([source[features], train[features], test[features]], ignore_index=True)
for col in CAT:
    codes, unique = pd.factorize(combined[col])
    combined[col] = codes
    dtype = pd.CategoricalDtype(categories=np.arange(len(unique)))
    combined[col] = combined[col].astype(dtype)
x_source = combined.iloc[:len(source)]
x_comp = combined.iloc[len(source):len(source) + len(train)]
x_test = combined.iloc[len(source) + len(train):]
a = pd.concat([x_comp.iloc[train_idx], x_source], ignore_index=True)
b = x_comp.iloc[val_idx]
y_a = np.concatenate([y[train_idx], source["is_fraud"].to_numpy(dtype=np.int8)])
weights = np.concatenate([np.ones(len(train_idx)), np.full(len(source), args.weight)])
params = {
    "objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist",
    "device": "cpu", "max_depth": 2, "min_child_weight": 20,
    "learning_rate": 0.03, "subsample": 1.0, "colsample_bytree": 1.0,
    "reg_alpha": 0.1, "reg_lambda": 1.0, "seed": 42, "nthread": 8,
    "max_bin": 4096,
}
started = time.time()
da = xgb.DMatrix(a, y_a, weight=weights, enable_categorical=True, nthread=8)
db = xgb.DMatrix(b, y[val_idx], enable_categorical=True, nthread=8)
dc = xgb.DMatrix(x_test, enable_categorical=True, nthread=8)
model = xgb.train(params, da, num_boost_round=8000, evals=[(db, "valid")], early_stopping_rounds=400, verbose_eval=False)
best = model.best_iteration + 1
val_pred = model.predict(db, iteration_range=(0, best))
test_pred = model.predict(dc, iteration_range=(0, best))
y_val = y[val_idx]
base_xgb_auc = roc_auc_score(y_val, base["val"])
new40_baseline = 0.6 * (0.5 * base["val"] + 0.5 * lgb["val"]) + 0.4 * ebm["full_ebm_oof"][val_idx]
new40_joint = 0.6 * (0.5 * val_pred + 0.5 * lgb["val"]) + 0.4 * ebm["full_ebm_oof"][val_idx]
baseline_auc = roc_auc_score(y_val, new40_baseline)
joint_auc = roc_auc_score(y_val, new40_joint)
result = {
    "fold": 0, "cv_seed": 2026, "source_weight": args.weight,
    "source_rows": len(source), "effective_source_weight": args.weight * len(source),
    "competition_rows": len(train_idx), "best_iteration": int(best),
    "seconds": time.time() - started,
    "xgb_auc": roc_auc_score(y_val, val_pred), "baseline_xgb_auc": base_xgb_auc,
    "xgb_delta": roc_auc_score(y_val, val_pred) - base_xgb_auc,
    "new40_baseline_auc": baseline_auc, "new40_joint_auc": joint_auc,
    "new40_delta": joint_auc - baseline_auc,
    "stacking_baseline_auc_for_reference": roc_auc_score(y_val, stacking["oof"][val_idx]),
    "selected_for_five_fold": joint_auc > baseline_auc,
    "params": params,
}
np.savez_compressed(dest, index=val_idx, val=val_pred, pred=test_pred)
model.save_model(dest.with_suffix(".ubj"))
(RESULTS / f"xgb_source_w{weight_label}_fold0.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
print("RESULT " + json.dumps({k: v for k, v in result.items() if k != "params"}), flush=True)
