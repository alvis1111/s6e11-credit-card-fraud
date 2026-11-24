"""Train fold-safe digit-TE models with original-data lookup features."""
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
ORIGINAL_SMOOTH = 20.0
ORIGINAL_MODEL_PARAMS = {
    "n_estimators": 300, "learning_rate": 0.05, "num_leaves": 31,
    "n_jobs": 8, "verbose": -1,
}


def save_json(path, value):
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outer-folds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--max-models", type=int, default=100000)
    args = parser.parse_args()

    raw = pd.read_csv(ROOT / "data" / "train.csv")
    original = pd.read_csv(ROOT / "data" / "original" / "credit_card_fraud_2026.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv", usecols=CAT)
    text = pd.read_csv(ROOT / "data" / "train.csv", usecols=NUMERIC, dtype=str)
    y = raw["is_fraud"].to_numpy(dtype=np.int8)
    bool_columns = raw.select_dtypes("bool").columns.tolist()
    lookup_columns = ["merchant_risk_score", "velocity_score", "customer_age"] + CAT + bool_columns
    assert len(lookup_columns) == 14
    original_y = original["is_fraud"].to_numpy(dtype=np.int8)
    prior = float(original_y.mean())

    # These features use original-data labels only, never competition labels.
    original_features = pd.DataFrame(index=raw.index)
    for col in lookup_columns:
        stats = original.groupby(original[col].astype(str))["is_fraud"].agg(["sum", "size"])
        rate = (stats["sum"] + ORIGINAL_SMOOTH * prior) / (stats["size"] + ORIGINAL_SMOOTH)
        original_features[f"orig_{col}"] = raw[col].astype(str).map(rate).fillna(prior).astype(np.float32)

    feature_columns = [col for col in raw.columns if col not in ("id", "is_fraud")]
    def prep(frame):
        out = frame[feature_columns].copy()
        out[bool_columns] = out[bool_columns].astype(np.int8)
        for col in CAT:
            out[col] = pd.Categorical(out[col], categories=sorted(raw[col].unique()))
        return out

    original_model = lgb.LGBMClassifier(**ORIGINAL_MODEL_PARAMS)
    original_model.fit(prep(original), original_y)
    original_features["orig_model"] = original_model.predict_proba(prep(raw))[:, 1].astype(np.float32)
    assert original_features.shape[1] == 15 and np.isfinite(original_features.to_numpy()).all()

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
        stem = f"outer{outer_fold}_original_lookup_inner{inner_fold}_seed{TE_SEED}"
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
                       pd.DataFrame(a_te, columns=names), original_features.iloc[inner_train].reset_index(drop=True)], axis=1)
        b = pd.concat([x.iloc[inner_val].reset_index(drop=True), decimals.iloc[inner_val].reset_index(drop=True),
                       pd.DataFrame(b_te, columns=names), original_features.iloc[inner_val].reset_index(drop=True)], axis=1)
        v = pd.concat([x.iloc[outer_val].reset_index(drop=True), decimals.iloc[outer_val].reset_index(drop=True),
                       pd.DataFrame(v_te, columns=names), original_features.iloc[outer_val].reset_index(drop=True)], axis=1)
        assert a.shape[1] == 135 and b.shape[1] == 135 and v.shape[1] == 135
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
            "variant": "original_lookup", "outer_fold": outer_fold, "inner_fold": inner_fold,
            "outer_seed": OUTER_SEED, "repeat_seed": REPEAT_SEED,
            "te_seed": TE_SEED, "te_cv": 5, "te_smooth": SMOOTH,
            "original_rows": len(original), "original_prior": prior,
            "original_lookup_smoothing": ORIGINAL_SMOOTH,
            "original_model_params": ORIGINAL_MODEL_PARAMS,
            "raw_feature_count": 60, "te_feature_count": 60, "original_feature_count": 15,
            "feature_count": int(a.shape[1]), "seconds": time.time() - started,
            "best_iteration": int(model.best_iteration),
            "inner_auc": roc_auc_score(y[inner_val], inner_pred), "params": params,
        }
        save_json(meta_path, result)
        print("RESULT " + json.dumps({k: v for k, v in result.items() if k != "params" and k != "original_model_params"}), flush=True)
        del a, b, v, model

    remaining = sum(
        not ((RUNS / f"outer{outer}_original_lookup_inner{inner}_seed{TE_SEED}.npz").exists()
             and (RUNS / f"outer{outer}_original_lookup_inner{inner}_seed{TE_SEED}.json").exists())
        for outer, inner in tasks
    )
    print(f"PROGRESS remaining={remaining} total={len(tasks)}", flush=True)


if __name__ == "__main__":
    main()
