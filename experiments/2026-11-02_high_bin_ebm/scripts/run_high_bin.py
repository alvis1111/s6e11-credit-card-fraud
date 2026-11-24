"""Screen higher-resolution histogram binning against the pure dual-model average."""
import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1] / "runs"
OUT.mkdir(parents=True, exist_ok=True)
PREVIOUS = ROOT / "experiments" / "2026-11-01_bins_and_small_trees" / "runs"
CAT = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
VARIANTS = ["xgb_bin2048", "xgb_bin4096", "lgb1023", "lgb2047"]

parser = argparse.ArgumentParser()
parser.add_argument("--variants", nargs="+", choices=VARIANTS, required=True)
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

for fold in args.folds:
    train_idx, val_idx = splits[fold]
    xgb_old = np.load(PREVIOUS / f"xgb_full_fold{fold}.npz")
    lgb_old = np.load(PREVIOUS / f"lgb4_fold{fold}.npz")
    assert np.array_equal(xgb_old["index"], val_idx) and np.array_equal(lgb_old["index"], val_idx)
    dual_val = 0.5 * xgb_old["val"] + 0.5 * lgb_old["val"]
    print(f"fold={fold} dual_baseline={roc_auc_score(y[val_idx], dual_val):.9f}", flush=True)
    for variant in args.variants:
        dest = OUT / f"{variant}_fold{fold}.npz"
        if dest.exists():
            print(f"CACHED {variant} fold={fold}", flush=True)
            continue
        started = time.time()
        print(f"START {variant} fold={fold}", flush=True)
        a, b, c = x.iloc[train_idx].copy(), x.iloc[val_idx].copy(), xt.copy()
        if variant.startswith("xgb"):
            max_bin = int(variant.replace("xgb_bin", ""))
            for col in CAT:
                dtype = pd.CategoricalDtype(categories=np.arange(len(levels[col])))
                for frame in (a, b, c):
                    frame[col] = frame[col].astype(dtype)
            params = {
                "objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist",
                "device": "cpu", "max_depth": 2, "min_child_weight": 20,
                "learning_rate": 0.03, "subsample": 1.0, "colsample_bytree": 1.0,
                "reg_alpha": 0.1, "reg_lambda": 1.0, "seed": 42, "nthread": 8,
                "max_bin": max_bin,
            }
            da = xgb.DMatrix(a, y[train_idx], enable_categorical=True, nthread=8)
            db = xgb.DMatrix(b, y[val_idx], enable_categorical=True, nthread=8)
            dc = xgb.DMatrix(c, enable_categorical=True, nthread=8)
            model = xgb.train(params, da, num_boost_round=8000, evals=[(db, "valid")], early_stopping_rounds=400, verbose_eval=False)
            best = model.best_iteration + 1
            val_pred = model.predict(db, iteration_range=(0, best))
            test_pred = model.predict(dc, iteration_range=(0, best))
            model.save_model(dest.with_suffix(".ubj"))
            del da, db, dc
        else:
            max_bin = int(variant.replace("lgb", ""))
            params = {
                "objective": "binary", "metric": "auc", "num_leaves": 4, "max_depth": -1,
                "learning_rate": 0.025, "min_child_samples": 100,
                "bagging_fraction": 0.9, "bagging_freq": 1, "feature_fraction": 0.9,
                "lambda_l1": 0.1, "lambda_l2": 1.0, "max_bin": max_bin,
                "verbosity": -1, "num_threads": 8, "seed": 42,
            }
            model = lgb.train(
                params, lgb.Dataset(a, y[train_idx], categorical_feature=CAT),
                num_boost_round=10000, valid_sets=[lgb.Dataset(b, y[val_idx], categorical_feature=CAT)],
                callbacks=[lgb.early_stopping(500, verbose=False)],
            )
            best = model.best_iteration
            val_pred = model.predict(b)
            test_pred = model.predict(c)
            dest.with_suffix(".model.txt").write_text(model.model_to_string(), encoding="utf-8")
        counterpart = lgb_old["val"] if variant.startswith("xgb") else xgb_old["val"]
        replacement_dual = 0.5 * val_pred + 0.5 * counterpart
        blend50 = 0.5 * val_pred + 0.5 * dual_val
        result = {
            "variant": variant, "fold": fold, "best_iteration": int(best),
            "seconds": time.time() - started,
            "auc": roc_auc_score(y[val_idx], val_pred),
            "replacement_dual_auc": roc_auc_score(y[val_idx], replacement_dual),
            "blend50_with_dual_auc": roc_auc_score(y[val_idx], blend50),
            "dual_baseline_auc": roc_auc_score(y[val_idx], dual_val),
            "params": params,
        }
        np.savez_compressed(dest, index=val_idx, val=val_pred, pred=test_pred)
        dest.with_suffix(".json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print("RESULT " + json.dumps({k: v for k, v in result.items() if k != "params"}), flush=True)
        del a, b, c, model
