"""Paired two-fold screen for unsupervised transaction-profile features."""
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
RUNS = EXPERIMENT / "runs"
RUNS.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "experiments" / "2026-11-03_digit_te_bag" / "scripts"))
from run_digit_te import CAT, NUMERIC, decimal_features, te_keys

OUTER_SEED = 314159
REPEAT_SEED = 2026
TE_SEED = 0
SMOOTH = 20.0
PROFILE_NUMERIC = [
    "amount_usd", "merchant_risk_score", "velocity_score",
    "txn_count_last_24h", "distance_from_home_km", "hours_since_last_txn",
]
PROFILE_GROUPS = {
    "merchant": ["merchant_category"],
    "channel": ["channel"],
    "device": ["device_type"],
    "auth": ["auth_method"],
    "card": ["card_type"],
    "merchant_channel": ["merchant_category", "channel"],
    "merchant_auth": ["merchant_category", "auth_method"],
    "channel_device": ["channel", "device_type"],
}


def save_json(path, value):
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    tmp.replace(path)


def make_profiles(train, test):
    """Use features only: combined train/test group means, never labels."""
    combined = pd.concat(
        [train[PROFILE_NUMERIC + CAT], test[PROFILE_NUMERIC + CAT]],
        ignore_index=True,
    )
    profiles = pd.DataFrame(index=train.index)
    for group_name, group_cols in PROFILE_GROUPS.items():
        means = combined.groupby(group_cols, observed=True)[PROFILE_NUMERIC].transform("mean")
        for col in PROFILE_NUMERIC:
            prefix = f"profile_{group_name}_{col}"
            profiles[f"{prefix}_mean"] = means[col].iloc[:len(train)].to_numpy(dtype=np.float32)
            delta = combined[col] - means[col]
            profiles[f"{prefix}_delta"] = delta.iloc[:len(train)].to_numpy(dtype=np.float32)
        print(f"PROFILES {group_name} columns={profiles.shape[1]}", flush=True)
    expected = len(PROFILE_GROUPS) * len(PROFILE_NUMERIC) * 2
    assert profiles.shape[1] == expected == 96
    assert np.isfinite(profiles.to_numpy()).all()
    return profiles


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outer-folds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--max-models", type=int, default=100000)
    args = parser.parse_args()

    raw = pd.read_csv(ROOT / "data" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv")
    text = pd.read_csv(ROOT / "data" / "train.csv", usecols=NUMERIC, dtype=str)
    y = raw["is_fraud"].to_numpy(dtype=np.int8)
    profiles = make_profiles(raw, test)
    save_json(EXPERIMENT / "results" / "profile_feature_spec.json", {
        "numeric": PROFILE_NUMERIC, "groups": PROFILE_GROUPS,
        "feature_count": int(profiles.shape[1]),
        "statistics": ["group_mean", "value_minus_group_mean"],
        "label_use": "none; group means are computed from combined train/test input features",
    })

    x = raw.drop(columns=["id", "is_fraud"])
    keys = te_keys(x)
    decimals = decimal_features(text)
    for col in CAT:
        codes, _ = pd.factorize(pd.concat([x[col], test[col]]))
        x[col] = codes[: len(x)]
    outer_splits = list(StratifiedKFold(5, shuffle=True, random_state=OUTER_SEED).split(x, y))
    tasks = [(outer, inner) for outer in args.outer_folds for inner in range(4)]
    completed = 0
    for outer_fold, inner_fold in tasks:
        stem = f"outer{outer_fold}_transaction_profiles_inner{inner_fold}_seed{TE_SEED}"
        dest = RUNS / f"{stem}.npz"
        meta_path = RUNS / f"{stem}.json"
        if dest.exists() and meta_path.exists():
            print(f"CACHED {stem}", flush=True)
            continue
        if completed >= args.max_models:
            break
        completed += 1
        started = time.time()
        outer_train, outer_val = outer_splits[outer_fold]
        inner_splits = list(StratifiedKFold(4, shuffle=True, random_state=REPEAT_SEED).split(
            x.iloc[outer_train], y[outer_train]
        ))
        inner_train_pos, inner_val_pos = inner_splits[inner_fold]
        inner_train = outer_train[inner_train_pos]
        inner_val = outer_train[inner_val_pos]
        print(f"START {stem} train={len(inner_train)} inner_val={len(inner_val)} outer_val={len(outer_val)}", flush=True)

        encoder = TargetEncoder(target_type="binary", smooth=SMOOTH, cv=5, shuffle=True, random_state=TE_SEED)
        a_te = encoder.fit_transform(keys.iloc[inner_train], y[inner_train]).astype(np.float32)
        b_te = encoder.transform(keys.iloc[inner_val]).astype(np.float32)
        v_te = encoder.transform(keys.iloc[outer_val]).astype(np.float32)
        names = [f"te_{col}" for col in keys.columns]
        a = pd.concat([x.iloc[inner_train].reset_index(drop=True), decimals.iloc[inner_train].reset_index(drop=True),
                       pd.DataFrame(a_te, columns=names), profiles.iloc[inner_train].reset_index(drop=True)], axis=1)
        b = pd.concat([x.iloc[inner_val].reset_index(drop=True), decimals.iloc[inner_val].reset_index(drop=True),
                       pd.DataFrame(b_te, columns=names), profiles.iloc[inner_val].reset_index(drop=True)], axis=1)
        v = pd.concat([x.iloc[outer_val].reset_index(drop=True), decimals.iloc[outer_val].reset_index(drop=True),
                       pd.DataFrame(v_te, columns=names), profiles.iloc[outer_val].reset_index(drop=True)], axis=1)
        assert a.shape[1] == 216 and b.shape[1] == 216 and v.shape[1] == 216
        del a_te, b_te, v_te, encoder

        params = {
            "objective": "binary", "metric": "auc", "num_leaves": 4, "max_depth": -1,
            "learning_rate": 0.025, "min_child_samples": 100,
            "bagging_fraction": 0.9, "bagging_freq": 1, "feature_fraction": 0.9,
            "lambda_l1": 0.1, "lambda_l2": 1.0, "max_bin": 2047,
            "verbosity": -1, "num_threads": 8, "seed": 42,
        }
        model = lgb.train(
            params, lgb.Dataset(a, y[inner_train], categorical_feature=CAT), num_boost_round=10000,
            valid_sets=[lgb.Dataset(b, y[inner_val], categorical_feature=CAT)],
            callbacks=[lgb.early_stopping(500, verbose=False)],
        )
        inner_pred, outer_pred = model.predict(b), model.predict(v)
        assert np.isfinite(inner_pred).all() and np.isfinite(outer_pred).all()
        tmp = dest.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, inner_index=inner_val, outer_index=outer_val,
                            inner_val=inner_pred, outer_val=outer_pred)
        tmp.replace(dest)
        result = {
            "variant": "transaction_profiles", "outer_fold": outer_fold, "inner_fold": inner_fold,
            "outer_seed": OUTER_SEED, "repeat_seed": REPEAT_SEED,
            "te_seed": TE_SEED, "te_cv": 5, "te_smooth": SMOOTH,
            "profile_groups": PROFILE_GROUPS, "profile_numeric": PROFILE_NUMERIC,
            "profile_statistics_source": "combined train/test input features; no labels",
            "base_feature_count": 120, "profile_feature_count": 96,
            "feature_count": int(a.shape[1]), "seconds": time.time() - started,
            "best_iteration": int(model.best_iteration),
            "inner_auc": roc_auc_score(y[inner_val], inner_pred), "params": params,
        }
        save_json(meta_path, result)
        print("RESULT " + json.dumps({k: v for k, v in result.items() if k not in ("params", "profile_groups", "profile_numeric")}), flush=True)
        del a, b, v, model

    remaining = sum(
        not ((RUNS / f"outer{outer}_transaction_profiles_inner{inner}_seed{TE_SEED}.npz").exists()
             and (RUNS / f"outer{outer}_transaction_profiles_inner{inner}_seed{TE_SEED}.json").exists())
        for outer, inner in tasks
    )
    print(f"PROGRESS remaining={remaining} total={len(tasks)}", flush=True)


if __name__ == "__main__":
    main()
