"""Train depth-3 CatBoost on CSV-decimal features using frozen nested folds."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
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
    parser.add_argument("--max-models", type=int, default=3)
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
        stem = f"outer{outer_fold}_decimal_cat_inner{inner_fold}"
        dest = RUNS / f"{stem}.npz"
        meta_path = RUNS / f"{stem}.json"
        if dest.exists() and meta_path.exists():
            print(f"CACHED {stem}", flush=True)
            continue
        if completed >= args.max_models:
            break
        completed += 1
        outer_train, outer_val = outer_splits[outer_fold]
        inner_splits = list(StratifiedKFold(4, shuffle=True, random_state=42).split(
            x.iloc[outer_train], y[outer_train]
        ))
        inner_train_pos, inner_val_pos = inner_splits[inner_fold]
        inner_train = outer_train[inner_train_pos]
        inner_val = outer_train[inner_val_pos]
        a, b, v = x.iloc[inner_train], x.iloc[inner_val], x.iloc[outer_val]
        params = {
            "iterations": 8000, "depth": 3, "learning_rate": 0.03,
            "l2_leaf_reg": 3, "loss_function": "Logloss", "eval_metric": "AUC",
            "task_type": "GPU", "devices": "0", "gpu_ram_part": 0.5,
            "thread_count": 8, "cat_features": CAT, "one_hot_max_size": 20,
            "random_seed": 42, "early_stopping_rounds": 500,
            "allow_writing_files": False, "verbose": False,
        }
        started = time.time()
        print(f"START {stem} train={len(inner_train)}", flush=True)
        model = CatBoostClassifier(**params)
        model.fit(a, y[inner_train], eval_set=(b, y[inner_val]), use_best_model=True)
        inner_pred = model.predict_proba(b)[:, 1]
        outer_pred = model.predict_proba(v)[:, 1]
        assert np.isfinite(inner_pred).all() and np.isfinite(outer_pred).all()
        tmp = dest.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, inner_index=inner_val, outer_index=outer_val,
                            inner_val=inner_pred, outer_val=outer_pred)
        tmp.replace(dest)
        result = {
            "outer_fold": outer_fold, "inner_fold": inner_fold,
            "outer_seed": 314159, "repeat_seed": 42,
            "feature_count": int(x.shape[1]), "seconds": time.time() - started,
            "best_iteration": int(model.tree_count_),
            "inner_auc": roc_auc_score(y[inner_val], inner_pred), "params": params,
        }
        meta_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print("RESULT " + json.dumps({k: v for k, v in result.items() if k != "params"}), flush=True)
        del a, b, v, model

    remaining = sum(
        not ((RUNS / f"outer{outer}_decimal_cat_inner{inner}.npz").exists()
             and (RUNS / f"outer{outer}_decimal_cat_inner{inner}.json").exists())
        for outer, inner in tasks
    )
    print(f"PROGRESS remaining={remaining} total={len(tasks)}", flush=True)


if __name__ == "__main__":
    main()
