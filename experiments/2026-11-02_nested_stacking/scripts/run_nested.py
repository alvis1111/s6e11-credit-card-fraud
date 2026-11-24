"""Fully nested base-model training for the frozen six-feature stacking pipeline.

Each inner-fold model predicts both its inner validation rows and the untouched
outer validation rows. Outer predictions are averaged over inner folds, matching
the fold-ensemble prediction strategy used for the test set. No outer labels are
read by this training script.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vendor"))
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = Path(__file__).resolve().parents[1]
RUNS = EXPERIMENT / "runs"
RUNS.mkdir(parents=True, exist_ok=True)
CAT = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
REPEAT_SEEDS = (42, 2026, 777)
OUTER_SEED = 314159
INNER_FOLDS = 4


def save_json(path, value):
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outer-fold", type=int, required=True, choices=range(5))
    parser.add_argument("--max-models", type=int, default=1)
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
        xt[col] = codes[len(x):]

    outer_train, outer_val = list(
        StratifiedKFold(5, shuffle=True, random_state=OUTER_SEED).split(x, y)
    )[args.outer_fold]
    x_outer = x.iloc[outer_train]
    y_outer = y[outer_train]
    tasks = []
    for repeat_seed in REPEAT_SEEDS:
        inner_splits = list(
            StratifiedKFold(INNER_FOLDS, shuffle=True, random_state=repeat_seed).split(x_outer, y_outer)
        )
        for inner_fold, (inner_train_pos, inner_val_pos) in enumerate(inner_splits):
            variants = ["xgb", "lgb"]
            if repeat_seed == 42:
                variants.append("ebm_native")
            else:
                variants.extend(f"ebm_bag{bag}" for bag in range(4))
            for variant in variants:
                tasks.append((repeat_seed, inner_fold, inner_train_pos, inner_val_pos, variant))

    completed = 0
    for repeat_seed, inner_fold, inner_train_pos, inner_val_pos, variant in tasks:
        stem = f"outer{args.outer_fold}_repeat{repeat_seed}_inner{inner_fold}_{variant}"
        dest = RUNS / f"{stem}.npz"
        meta_path = RUNS / f"{stem}.json"
        if dest.exists() and meta_path.exists():
            continue
        if completed >= args.max_models:
            break
        completed += 1
        inner_train = outer_train[inner_train_pos]
        inner_val = outer_train[inner_val_pos]
        started = time.time()
        print(f"START {stem} train={len(inner_train)} inner_val={len(inner_val)} outer_val={len(outer_val)}", flush=True)
        best_iteration = None
        interaction_count = None
        if variant in ("xgb", "lgb"):
            a = x.iloc[inner_train].copy()
            b = x.iloc[inner_val].copy()
            v = x.iloc[outer_val].copy()
            if variant == "xgb":
                for col in CAT:
                    dtype = pd.CategoricalDtype(categories=np.arange(len(levels[col])))
                    for frame in (a, b, v):
                        frame[col] = frame[col].astype(dtype)
                params = {
                    "objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist",
                    "device": "cpu", "max_depth": 2, "min_child_weight": 20,
                    "learning_rate": 0.03, "subsample": 1.0, "colsample_bytree": 1.0,
                    "reg_alpha": 0.1, "reg_lambda": 1.0, "seed": 42, "nthread": 8,
                    "max_bin": 4096,
                }
                da = xgb.DMatrix(a, y[inner_train], enable_categorical=True, nthread=8)
                db = xgb.DMatrix(b, y[inner_val], enable_categorical=True, nthread=8)
                dv = xgb.DMatrix(v, enable_categorical=True, nthread=8)
                model = xgb.train(
                    params, da, num_boost_round=8000, evals=[(db, "inner_valid")],
                    early_stopping_rounds=400, verbose_eval=False,
                )
                best_iteration = model.best_iteration + 1
                inner_pred = model.predict(db, iteration_range=(0, best_iteration))
                outer_pred = model.predict(dv, iteration_range=(0, best_iteration))
                del da, db, dv
            else:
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
                best_iteration = model.best_iteration
                inner_pred = model.predict(b)
                outer_pred = model.predict(v)
            del a, b, v, model
        else:
            import joblib
            native = variant == "ebm_native"
            bag = None if native else int(variant.replace("ebm_bag", ""))
            params = {
                "interactions": 10, "max_bins": 1024, "max_interaction_bins": 64,
                "outer_bags": 4 if native else 1, "learning_rate": 0.02,
                "max_rounds": 8000, "early_stopping_rounds": 100,
                "min_samples_leaf": 20, "reg_lambda": 1.0, "n_jobs": 4 if native else 16,
                "random_state": 42 if native else 42 + bag,
            }
            model_path = RUNS / f"{stem}.joblib"
            if model_path.exists():
                model = joblib.load(model_path)
                print(f"LOADED_FIT {stem}", flush=True)
            else:
                model = ExplainableBoostingClassifier(**params)
                model.fit(x.iloc[inner_train], y[inner_train])
                print(f"FIT_DONE {stem} seconds={time.time() - started:.3f}", flush=True)
                model_tmp = model_path.with_suffix(".tmp.joblib")
                joblib.dump(model, model_tmp)
                model_tmp.replace(model_path)
            inner_pred = model.predict_proba(x.iloc[inner_val])[:, 1]
            outer_pred = model.predict_proba(x.iloc[outer_val])[:, 1]
            best_iteration = np.asarray(model.best_iteration_).tolist()
            interaction_count = sum(" & " in term for term in model.term_names_)
            assert interaction_count == 10
            del model
            model_path.unlink(missing_ok=True)

        assert np.isfinite(inner_pred).all() and np.isfinite(outer_pred).all()
        tmp = dest.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, inner_index=inner_val, outer_index=outer_val,
                            inner_val=inner_pred, outer_val=outer_pred)
        tmp.replace(dest)
        result = {
            "outer_fold": args.outer_fold, "outer_seed": OUTER_SEED,
            "repeat_seed": repeat_seed, "inner_fold": inner_fold,
            "inner_folds": INNER_FOLDS, "variant": variant,
            "seconds": time.time() - started,
            "inner_auc": roc_auc_score(y[inner_val], inner_pred),
            "best_iteration": best_iteration,
            "interaction_count": interaction_count, "params": params,
        }
        save_json(meta_path, result)
        print("RESULT " + json.dumps({k: v for k, v in result.items() if k != "params"}), flush=True)

    remaining = sum(
        not ((RUNS / f"outer{args.outer_fold}_repeat{seed}_inner{fold}_{variant}.npz").exists()
             and (RUNS / f"outer{args.outer_fold}_repeat{seed}_inner{fold}_{variant}.json").exists())
        for seed in REPEAT_SEEDS
        for fold in range(INNER_FOLDS)
        for variant in (["xgb", "lgb", "ebm_native"] if seed == 42
                        else ["xgb", "lgb", "ebm_bag0", "ebm_bag1", "ebm_bag2", "ebm_bag3"])
    )
    print(f"PROGRESS outer_fold={args.outer_fold} remaining={remaining} total=60", flush=True)


if __name__ == "__main__":
    main()
