"""Screen label-free decimal and frequency features on frozen nested LGB folds.

The control predictions are the already saved repeat=42 LightGBM models from
2026-11-02_nested_stacking. Candidate models use exactly the same outer/inner
indices and hyperparameters. Frequency maps are fit on each inner-training
part only; outer labels are never used for fitting or early stopping.
"""
import argparse
import json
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
CAT = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
NUMERIC = [
    "amount_usd", "hours_since_last_txn", "distance_from_home_km",
    "account_balance_usd", "velocity_score", "merchant_risk_score",
]
OUTER_SEED = 314159
REPEAT_SEED = 42


def save_json(path, value):
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    tmp.replace(path)


def decimal_features(text):
    """Extract decimal information from CSV tokens, not binary floats."""
    out = {}
    for col in NUMERIC:
        s = text[col].str.strip()
        parts = s.str.partition(".")
        digits = parts[2]
        digit1 = digits.str.slice(0, 1).replace("", "0").astype(np.int8)
        digit2 = digits.str.slice(1, 2).replace("", "0").astype(np.int8)
        decimal_len = digits.str.len().astype(np.int8)
        numerator = digits.replace("", "0").astype(np.int64)
        denominator = np.power(10, decimal_len.to_numpy(dtype=np.int64))
        out[f"{col}__integer_part"] = parts[0].astype(np.float32)
        out[f"{col}__fractional_part"] = (numerator.to_numpy() / denominator).astype(np.float32)
        out[f"{col}__decimal_digit1"] = digit1.to_numpy()
        out[f"{col}__decimal_digit2"] = digit2.to_numpy()
        out[f"{col}__decimal_length"] = decimal_len.to_numpy()
        out[f"{col}__is_integer"] = (decimal_len == 0).to_numpy(dtype=np.int8)
    return pd.DataFrame(out, index=text.index)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outer-folds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--variants", nargs="+", choices=("decimal", "frequency", "combined"), default=["decimal", "frequency"])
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
    decimals = decimal_features(text)
    outer_splits = list(StratifiedKFold(5, shuffle=True, random_state=OUTER_SEED).split(x, y))
    tasks = [(outer, variant, inner) for outer in args.outer_folds for variant in args.variants for inner in range(4)]

    completed = 0
    for outer_fold, variant, inner_fold in tasks:
        stem = f"outer{outer_fold}_{variant}_inner{inner_fold}"
        dest = RUNS / f"{stem}.npz"
        meta_path = RUNS / f"{stem}.json"
        if dest.exists() and meta_path.exists():
            print(f"CACHED {stem}", flush=True)
            continue
        if completed >= args.max_models:
            break
        completed += 1
        outer_train, outer_val = outer_splits[outer_fold]
        inner_splits = list(StratifiedKFold(4, shuffle=True, random_state=REPEAT_SEED).split(
            x.iloc[outer_train], y[outer_train]
        ))
        inner_train_pos, inner_val_pos = inner_splits[inner_fold]
        inner_train = outer_train[inner_train_pos]
        inner_val = outer_train[inner_val_pos]
        started = time.time()
        print(f"START {stem} train={len(inner_train)} inner_val={len(inner_val)} outer_val={len(outer_val)}", flush=True)

        a = x.iloc[inner_train].copy()
        b = x.iloc[inner_val].copy()
        v = x.iloc[outer_val].copy()
        if variant in ("decimal", "combined"):
            a = pd.concat([a, decimals.iloc[inner_train]], axis=1)
            b = pd.concat([b, decimals.iloc[inner_val]], axis=1)
            v = pd.concat([v, decimals.iloc[outer_val]], axis=1)
        if variant in ("frequency", "combined"):
            for col in NUMERIC:
                exact_map = x.iloc[inner_train][col].value_counts(dropna=False)
                round1_map = x.iloc[inner_train][col].round(1).value_counts(dropna=False)
                for frame in (a, b, v):
                    frame[f"{col}__exact_count"] = frame[col].map(exact_map).fillna(0).astype(np.float32)
                    frame[f"{col}__round1_count"] = frame[col].round(1).map(round1_map).fillna(0).astype(np.float32)

        params = {
            "objective": "binary", "metric": "auc", "num_leaves": 4, "max_depth": -1,
            "learning_rate": 0.025, "min_child_samples": 100,
            "bagging_fraction": 0.9, "bagging_freq": 1, "feature_fraction": 0.9,
            "lambda_l1": 0.1, "lambda_l2": 1.0, "max_bin": 2047,
            "verbosity": -1, "num_threads": 8, "seed": 42,
        }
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
            "outer_fold": outer_fold, "outer_seed": OUTER_SEED,
            "repeat_seed": REPEAT_SEED, "inner_fold": inner_fold,
            "variant": variant, "feature_count": int(a.shape[1]),
            "feature_names": list(a.columns), "seconds": time.time() - started,
            "inner_auc": roc_auc_score(y[inner_val], inner_pred),
            "best_iteration": int(model.best_iteration), "params": params,
            "frequency_fit_rows": int(len(inner_train)) if variant in ("frequency", "combined") else None,
        }
        save_json(meta_path, result)
        print("RESULT " + json.dumps({k: v for k, v in result.items() if k not in ("params", "feature_names")}), flush=True)
        del a, b, v, model

    remaining = sum(
        not ((RUNS / f"outer{outer}_{variant}_inner{inner}.npz").exists()
             and (RUNS / f"outer{outer}_{variant}_inner{inner}.json").exists())
        for outer, variant, inner in tasks
    )
    print(f"PROGRESS remaining={remaining} total={len(tasks)}", flush=True)


if __name__ == "__main__":
    main()
