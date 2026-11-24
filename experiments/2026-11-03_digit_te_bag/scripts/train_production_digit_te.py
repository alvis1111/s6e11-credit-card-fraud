"""Train production three-TE-seed digit LGBM predictions on five CV folds."""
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
from sklearn.preprocessing import TargetEncoder

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = Path(__file__).resolve().parents[1]
RUNS = EXPERIMENT / "production_runs"
RUNS.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(EXPERIMENT / "scripts"))
from run_digit_te import CAT, NUMERIC, TE_SEEDS, SMOOTH, decimal_features, te_keys


def save_json(path, value):
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--max-models", type=int, default=3)
    args = parser.parse_args()
    raw = pd.read_csv(ROOT / "data" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv")
    train_text = pd.read_csv(ROOT / "data" / "train.csv", usecols=NUMERIC, dtype=str)
    test_text = pd.read_csv(ROOT / "data" / "test.csv", usecols=NUMERIC, dtype=str)
    y = raw["is_fraud"].to_numpy(dtype=np.int8)
    x = raw.drop(columns=["id", "is_fraud"])
    xt = test.drop(columns="id")
    keys, keys_test = te_keys(x), te_keys(xt)
    decimals, decimals_test = decimal_features(train_text), decimal_features(test_text)
    for col in CAT:
        codes, _ = pd.factorize(pd.concat([x[col], xt[col]]))
        x[col] = codes[: len(x)]
        xt[col] = codes[len(x):]
    splits = list(StratifiedKFold(5, shuffle=True, random_state=2026).split(x, y))
    tasks = [(fold, seed) for fold in args.folds for seed in TE_SEEDS]
    completed = 0

    for fold, te_seed in tasks:
        stem = f"digit_te_fold{fold}_seed{te_seed}"
        dest = RUNS / f"{stem}.npz"
        meta_path = RUNS / f"{stem}.json"
        if dest.exists() and meta_path.exists():
            print(f"CACHED {stem}", flush=True)
            continue
        if completed >= args.max_models:
            break
        completed += 1
        started = time.time()
        train_idx, val_idx = splits[fold]
        print(f"START production {stem} train={len(train_idx)} val={len(val_idx)}", flush=True)
        encoder = TargetEncoder(target_type="binary", smooth=SMOOTH, cv=5, shuffle=True, random_state=te_seed)
        a_te = encoder.fit_transform(keys.iloc[train_idx], y[train_idx]).astype(np.float32)
        b_te = encoder.transform(keys.iloc[val_idx]).astype(np.float32)
        t_te = encoder.transform(keys_test).astype(np.float32)
        names = [f"te_{col}" for col in keys.columns]
        a = pd.concat([x.iloc[train_idx].reset_index(drop=True), decimals.iloc[train_idx].reset_index(drop=True),
                       pd.DataFrame(a_te, columns=names)], axis=1)
        b = pd.concat([x.iloc[val_idx].reset_index(drop=True), decimals.iloc[val_idx].reset_index(drop=True),
                       pd.DataFrame(b_te, columns=names)], axis=1)
        t = pd.concat([xt.reset_index(drop=True), decimals_test.reset_index(drop=True),
                       pd.DataFrame(t_te, columns=names)], axis=1)
        assert a.shape[1] == b.shape[1] == t.shape[1] == 120
        del a_te, b_te, t_te, encoder
        params = {
            "objective": "binary", "metric": "auc", "num_leaves": 4, "max_depth": -1,
            "learning_rate": 0.025, "min_child_samples": 100,
            "bagging_fraction": 0.9, "bagging_freq": 1, "feature_fraction": 0.9,
            "lambda_l1": 0.1, "lambda_l2": 1.0, "max_bin": 2047,
            "verbosity": -1, "num_threads": 8, "seed": 42,
        }
        model = lgb.train(
            params, lgb.Dataset(a, y[train_idx], categorical_feature=CAT), num_boost_round=10000,
            valid_sets=[lgb.Dataset(b, y[val_idx], categorical_feature=CAT)],
            callbacks=[lgb.early_stopping(500, verbose=False)],
        )
        val_pred, test_pred = model.predict(b), model.predict(t)
        assert np.isfinite(val_pred).all() and np.isfinite(test_pred).all()
        tmp = dest.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, index=val_idx, val=val_pred, pred=test_pred)
        tmp.replace(dest)
        result = {
            "fold": fold, "cv_seed": 2026, "te_seed": te_seed, "te_cv": 5, "te_smooth": SMOOTH,
            "raw_feature_count": 60, "te_feature_count": 60, "feature_count": int(a.shape[1]),
            "best_iteration": int(model.best_iteration), "seconds": time.time() - started,
            "auc": roc_auc_score(y[val_idx], val_pred), "params": params,
        }
        save_json(meta_path, result)
        print("RESULT " + json.dumps({k: v for k, v in result.items() if k != "params"}), flush=True)
        del a, b, t, model

    remaining = sum(
        not ((RUNS / f"digit_te_fold{fold}_seed{seed}.npz").exists()
             and (RUNS / f"digit_te_fold{fold}_seed{seed}.json").exists())
        for fold, seed in tasks
    )
    print(f"PROGRESS remaining={remaining} total={len(tasks)}", flush=True)


if __name__ == "__main__":
    main()
