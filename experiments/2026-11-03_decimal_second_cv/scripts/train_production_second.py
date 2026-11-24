"""Train production decimal LightGBM predictions for the second CV (seed=2026)."""
import argparse
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = Path(__file__).resolve().parents[1]
RUNS = EXPERIMENT / "production_runs"
RUNS.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "experiments" / "2026-11-03_decimal_frequency" / "scripts"))
from run_ablation import CAT, NUMERIC, decimal_features


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = parser.parse_args()
    raw = pd.read_csv(ROOT / "data" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv")
    train_text = pd.read_csv(ROOT / "data" / "train.csv", usecols=NUMERIC, dtype=str)
    test_text = pd.read_csv(ROOT / "data" / "test.csv", usecols=NUMERIC, dtype=str)
    y = raw["is_fraud"].to_numpy(dtype=np.int8)
    x = raw.drop(columns=["id", "is_fraud"])
    xt = test.drop(columns="id")
    for col in CAT:
        codes, _ = pd.factorize(pd.concat([x[col], xt[col]]))
        x[col] = codes[: len(x)]
        xt[col] = codes[len(x):]
    x = pd.concat([x, decimal_features(train_text)], axis=1)
    xt = pd.concat([xt, decimal_features(test_text)], axis=1)
    splits = list(StratifiedKFold(5, shuffle=True, random_state=2026).split(x, y))

    for fold in args.folds:
        dest = RUNS / f"second_decimal_lgb_fold{fold}.npz"
        meta_path = RUNS / f"second_decimal_lgb_fold{fold}.json"
        if dest.exists() and meta_path.exists():
            print(f"CACHED fold={fold}", flush=True)
            continue
        train_idx, val_idx = splits[fold]
        a, b = x.iloc[train_idx], x.iloc[val_idx]
        params = {
            "objective": "binary", "metric": "auc", "num_leaves": 4, "max_depth": -1,
            "learning_rate": 0.025, "min_child_samples": 100,
            "bagging_fraction": 0.9, "bagging_freq": 1, "feature_fraction": 0.9,
            "lambda_l1": 0.1, "lambda_l2": 1.0, "max_bin": 2047,
            "verbosity": -1, "num_threads": 8, "seed": 42,
        }
        started = time.time()
        print(f"START production second decimal fold={fold}", flush=True)
        model = lgb.train(
            params, lgb.Dataset(a, y[train_idx], categorical_feature=CAT),
            num_boost_round=10000,
            valid_sets=[lgb.Dataset(b, y[val_idx], categorical_feature=CAT)],
            callbacks=[lgb.early_stopping(500, verbose=False)],
        )
        val_pred = model.predict(b)
        test_pred = model.predict(xt)
        assert np.isfinite(val_pred).all() and np.isfinite(test_pred).all()
        tmp = dest.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, index=val_idx, val=val_pred, pred=test_pred)
        tmp.replace(dest)
        result = {
            "fold": fold, "cv_seed": 2026, "feature_count": int(x.shape[1]),
            "best_iteration": int(model.best_iteration), "seconds": time.time() - started,
            "auc": roc_auc_score(y[val_idx], val_pred), "params": params,
        }
        meta_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print("RESULT " + json.dumps({k: v for k, v in result.items() if k != "params"}), flush=True)


if __name__ == "__main__":
    main()
