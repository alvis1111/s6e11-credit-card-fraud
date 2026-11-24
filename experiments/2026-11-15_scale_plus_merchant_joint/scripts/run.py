"""Joint version of the two weak-positive digit features (2026-11-15 plan, auxiliary).

Both were previously tested alone and missed the gate but were not negative:
  scale-aware nine keys      two-fold self-built delta +0.00002203
  merchant-conditional keys  two-fold self-built delta +0.00002951
They are not copies of each other (two-fold correlation 0.105 / 0.070), so the joint
hypothesis is worth one run -- but the two AUC deltas must not be added.

Fixed design:
  keys       base 60 (24 raw + 36 digit) + 9 scale-aware + 36 merchant-conditional = 105
  features   24 raw + 36 decimal + 105 TE = 165 columns
  folds      outer seed 314159, inner 4 folds seed 2026 (the self-built nested protocol)
  model      4 leaves, lr 0.025, min_child 100, max_bin 2047, ES 500 on the inner split
  control    the cached 120-column runs of 2026-11-03_digit_te_bag (same folds, same seed)
  gate       pooled two-fold delta >= +5e-5; otherwise stop and record the negative
"""

from __future__ import annotations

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
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "2026-11-03_digit_te_bag" / "scripts"))
sys.path.insert(0, str(ROOT / "experiments" / "2026-11-03_decimal_frequency" / "scripts"))
sys.path.insert(0, str(ROOT / "experiments" / "2026-11-15_scale_aware_digit_te" / "scripts"))
from run_digit_te import CAT, NUMERIC, SMOOTH, decimal_features, te_keys  # noqa: E402
from run_scale_aware import scale_aware_keys  # noqa: E402

OUTER_SEED = 314159
REPEAT_SEED = 2026
TE_SEED = 0
OUTER_FOLDS = (0, 1)
INNER_FOLDS = range(4)
CONTROL_RUNS = ROOT / "experiments" / "2026-11-03_digit_te_bag" / "runs"
RUNS = EXP / "runs"
PARAMS = {"objective": "binary", "metric": "auc", "num_leaves": 4, "max_depth": -1,
          "learning_rate": 0.025, "min_child_samples": 100,
          "bagging_fraction": 0.9, "bagging_freq": 1, "feature_fraction": 0.9,
          "lambda_l1": 0.1, "lambda_l2": 1.0, "max_bin": 2047,
          "verbosity": -1, "num_threads": 8, "seed": 42}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outer-folds", type=int, nargs="+", default=list(OUTER_FOLDS))
    args = ap.parse_args()
    RUNS.mkdir(parents=True, exist_ok=True)
    (EXP / "results").mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(ROOT / "data" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv", usecols=CAT)
    text = pd.read_csv(ROOT / "data" / "train.csv", usecols=NUMERIC, dtype=str)
    y = raw["is_fraud"].to_numpy(np.int8)
    x = raw.drop(columns=["id", "is_fraud"])
    keys = te_keys(x)                                  # 24 raw + 36 digit
    scale = scale_aware_keys(x)                        # 9
    merchant = raw["merchant_category"].astype(str)
    cond = {f"cond_merchant_digit_{c}": merchant + "\x1f" + keys[c].astype(str)
            for c in keys.columns if c.startswith("te_")}   # 36
    keys = pd.concat([keys, scale, pd.DataFrame(cond, index=keys.index)], axis=1)
    assert keys.shape[1] == 105, keys.shape
    decimals = decimal_features(text)
    for col in CAT:
        codes, _ = pd.factorize(pd.concat([x[col], test[col]]))
        x[col] = codes[: len(x)]

    splits = list(StratifiedKFold(5, shuffle=True, random_state=OUTER_SEED).split(x, y))
    rows = []
    for outer in args.outer_folds:
        outer_train, outer_val = splits[outer]
        inner_splits = list(StratifiedKFold(4, shuffle=True, random_state=REPEAT_SEED).split(
            x.iloc[outer_train], y[outer_train]))
        for inner in INNER_FOLDS:
            dest = RUNS / f"outer{outer}_joint_inner{inner}_seed{TE_SEED}.npz"
            if dest.exists():
                print(f"CACHED {dest.name}", flush=True)
                continue
            t0 = time.time()
            itr, iva = outer_train[inner_splits[inner][0]], outer_train[inner_splits[inner][1]]
            enc = TargetEncoder(target_type="binary", smooth=SMOOTH, cv=5, shuffle=True, random_state=TE_SEED)
            te_a = enc.fit_transform(keys.iloc[itr], y[itr]).astype(np.float32)
            te_b = enc.transform(keys.iloc[iva]).astype(np.float32)
            te_v = enc.transform(keys.iloc[outer_val]).astype(np.float32)
            names = [f"te_{c}" for c in keys.columns]
            a = pd.concat([x.iloc[itr].reset_index(drop=True), decimals.iloc[itr].reset_index(drop=True),
                           pd.DataFrame(te_a, columns=names)], axis=1)
            b = pd.concat([x.iloc[iva].reset_index(drop=True), decimals.iloc[iva].reset_index(drop=True),
                           pd.DataFrame(te_b, columns=names)], axis=1)
            v = pd.concat([x.iloc[outer_val].reset_index(drop=True), decimals.iloc[outer_val].reset_index(drop=True),
                           pd.DataFrame(te_v, columns=names)], axis=1)
            assert a.shape[1] == 165, a.shape
            model = lgb.train(PARAMS, lgb.Dataset(a, y[itr], categorical_feature=CAT),
                              num_boost_round=10000,
                              valid_sets=[lgb.Dataset(b, y[iva], categorical_feature=CAT)],
                              callbacks=[lgb.early_stopping(500, verbose=False)])
            p_in, p_out = model.predict(b), model.predict(v)
            np.savez_compressed(dest, inner_index=iva, outer_index=outer_val,
                                inner_val=p_in, outer_val=p_out)
            rec = {"outer": outer, "inner": inner, "seconds": round(time.time() - t0, 1),
                   "best_iteration": int(model.best_iteration),
                   "inner_auc": float(roc_auc_score(y[iva], p_in)),
                   "outer_auc": float(roc_auc_score(y[outer_val], p_out)),
                   "features": int(a.shape[1]), "keys": int(keys.shape[1])}
            rows.append(rec)
            print("RESULT " + json.dumps(rec), flush=True)
            del a, b, v, model
            torch_free()

    # paired evaluation against the cached 120-column control on the same folds
    per_fold = []
    pooled_y, pooled_c, pooled_j = [], [], []
    for outer in args.outer_folds:
        if not (CONTROL_RUNS / f"outer{outer}_digitte_inner0_seed{TE_SEED}.npz").exists():
            print(f"no 120-column control for outer {outer}; member-level eval skipped", flush=True)
            continue
        outer_train, outer_val = splits[outer]
        ctrl = np.zeros((len(INNER_FOLDS), len(outer_val)))
        joint = np.zeros((len(INNER_FOLDS), len(outer_val)))
        for i, inner in enumerate(INNER_FOLDS):
            z = np.load(CONTROL_RUNS / f"outer{outer}_digitte_inner{inner}_seed{TE_SEED}.npz")
            assert np.array_equal(z["outer_index"], outer_val)
            ctrl[i] = z["outer_val"]
            j = np.load(RUNS / f"outer{outer}_joint_inner{inner}_seed{TE_SEED}.npz")
            assert np.array_equal(j["outer_index"], outer_val)
            joint[i] = j["outer_val"]
        c, jj = ctrl.mean(0), joint.mean(0)
        yv = y[outer_val]
        per_fold.append({"outer": outer, "control_auc": float(roc_auc_score(yv, c)),
                         "joint_auc": float(roc_auc_score(yv, jj)),
                         "delta": float(roc_auc_score(yv, jj) - roc_auc_score(yv, c))})
        pooled_y.append(yv); pooled_c.append(c); pooled_j.append(jj)
        print("FOLD " + json.dumps(per_fold[-1]), flush=True)

    yv, pc, pj = np.concatenate(pooled_y), np.concatenate(pooled_c), np.concatenate(pooled_j)
    pooled = {"control_auc": float(roc_auc_score(yv, pc)), "joint_auc": float(roc_auc_score(yv, pj))}
    pooled["delta"] = pooled["joint_auc"] - pooled["control_auc"]
    pooled["folds_better"] = int(sum(f["delta"] > 0 for f in per_fold))
    pooled["passed_gate"] = bool(pooled["delta"] >= 5e-5 and pooled["folds_better"] == 2)
    out = {"design": "105 keys / 165 columns; outer 314159, inner 2026, TE seed 0",
           "per_fold": per_fold, "pooled": pooled, "fits": rows,
           "note": "paired comparison, but only two outer folds: a screening result"}
    (EXP / "results" / "joint_screen.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("POOLED " + json.dumps(pooled), flush=True)


def torch_free():
    """Keep the GPU training run undisturbed: no CUDA use here, just free host memory."""
    import gc
    gc.collect()


if __name__ == "__main__":
    main()
