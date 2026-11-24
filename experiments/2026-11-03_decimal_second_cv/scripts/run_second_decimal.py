"""Extend CSV-decimal features to the second-CV LightGBM on frozen nested folds."""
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
RUNS = EXPERIMENT / "runs"
RUNS.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "experiments" / "2026-11-03_decimal_frequency" / "scripts"))
from run_ablation import CAT, NUMERIC, decimal_features


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outer-folds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--max-models", type=int, default=4)
    args = parser.parse_args()
    raw = pd.read_csv(ROOT / "data" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv")
    text = pd.read_csv(ROOT / "data" / "train.csv", usecols=NUMERIC, dtype=str)
    y = raw["is_fraud"].to_numpy(dtype=np.int8)
    x = raw.drop(columns=["id", "is_fraud"])
    xt = test.drop(columns="id")
    for col in CAT:
        codes, _ = pd.factorize(pd.concat([x[col], xt[col]]))
        x[col] = codes[: len(x)]
    x = pd.concat([x, decimal_features(text)], axis=1)
    outer_splits = list(StratifiedKFold(5, shuffle=True, random_state=314159).split(x, y))
    tasks = [(outer, inner) for outer in args.outer_folds for inner in range(4)]
    completed = 0

    for outer_fold, inner_fold in tasks:
        stem = f"outer{outer_fold}_second_decimal_inner{inner_fold}"
        dest = RUNS / f"{stem}.npz"
        meta_path = RUNS / f"{stem}.json"
        if dest.exists() and meta_path.exists():
            print(f"CACHED {stem}", flush=True)
            continue
        if completed >= args.max_models:
            break
        completed += 1
        outer_train, outer_val = outer_splits[outer_fold]
        inner_splits = list(StratifiedKFold(4, shuffle=True, random_state=2026).split(
            x.iloc[outer_train], y[outer_train]
        ))
        inner_train_pos, inner_val_pos = inner_splits[inner_fold]
        inner_train = outer_train[inner_train_pos]
        inner_val = outer_train[inner_val_pos]
        a, b, v = x.iloc[inner_train], x.iloc[inner_val], x.iloc[outer_val]
        params = {
            "objective": "binary", "metric": "auc", "num_leaves": 4, "max_depth": -1,
            "learning_rate": 0.025, "min_child_samples": 100,
            "bagging_fraction": 0.9, "bagging_freq": 1, "feature_fraction": 0.9,
            "lambda_l1": 0.1, "lambda_l2": 1.0, "max_bin": 2047,
            "verbosity": -1, "num_threads": 8, "seed": 42,
        }
        started = time.time()
        print(f"START {stem} train={len(inner_train)}", flush=True)
        model = lgb.train(
            params, lgb.Dataset(a, y[inner_train], categorical_feature=CAT),
            num_boost_round=10000,
            valid_sets=[lgb.Dataset(b, y[inner_val], categorical_feature=CAT)],
            callbacks=[lgb.early_stopping(500, verbose=False)],
        )
        inner_pred = model.predict(b)
        outer_pred = model.predict(v)
        assert np.isfinite(inner_pred).all() and np.isfinite(outer_pred).all()
        tmp = dest.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, inner_index=inner_val, outer_index=outer_val,
                            inner_val=inner_pred, outer_val=outer_pred)
        tmp.replace(dest)
        result = {
            "outer_fold": outer_fold, "inner_fold": inner_fold,
            "outer_seed": 314159, "repeat_seed": 2026,
            "feature_count": int(x.shape[1]), "seconds": time.time() - started,
            "best_iteration": int(model.best_iteration),
            "inner_auc": roc_auc_score(y[inner_val], inner_pred), "params": params,
        }
        meta_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print("RESULT " + json.dumps({k: v for k, v in result.items() if k != "params"}), flush=True)
        del a, b, v, model

    remaining = sum(
        not ((RUNS / f"outer{outer}_second_decimal_inner{inner}.npz").exists()
             and (RUNS / f"outer{outer}_second_decimal_inner{inner}.json").exists())
        for outer, inner in tasks
    )
    print(f"PROGRESS remaining={remaining} total={len(tasks)}", flush=True)


if __name__ == "__main__":
    main()
