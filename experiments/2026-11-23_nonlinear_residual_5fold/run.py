"""Nonlinear residual on top of the pick: shallow LightGBM with init_score, nested 5-fold."""
from __future__ import annotations

import json, time
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
EXP = Path(__file__).resolve().parent
CAT = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
FLAGS = ["cvv_retry_count", "prior_disputes", "is_foreign_transaction", "is_new_merchant",
         "used_vpn", "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]
PARAMS = dict(objective="binary", metric="auc", learning_rate=0.03, num_leaves=7,
              min_child_samples=200, lambda_l2=10.0, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, max_bin=127, n_jobs=8,
              seed=42, verbosity=-1)
ROUNDS = [300]


def L(x):
    return logit(np.clip((rankdata(x) - 0.5) / len(x), 1e-7, 1 - 1e-7))


def main_oof(df):
    ids = df["id"].to_numpy()
    exp = ROOT / "experiments"
    p = exp / "2026-11-18_realmlp_v5_v28_transfer/data"
    v5 = pd.read_csv(p / "v5/oof_preds.csv")
    v28 = pd.read_csv(p / "v28/oof_preds.csv")
    k1 = np.load(exp / "2026-11-17_cv_replay_audit/results/K1_O.npy", allow_pickle=False)
    old = L(k1) + 0.15 * (L(v5.is_fraud.to_numpy()) - L(v28.is_fraud.to_numpy()))
    wall = pd.read_csv(exp / "2026-11-22_davut_wall_stack_blend/data/davut_wall/oof_wall_stack.csv",
                       usecols=["id", "fold", "stack_all"])
    return 0.65 * L(old) + 0.35 * L(wall.stack_all.to_numpy()), L(k1), L(wall.stack_all.to_numpy())


def build(df, k1L, wallL, llr):
    X = df.drop(columns=["id", "is_fraud"]).copy()
    for c in CAT:
        X[c] = pd.factorize(X[c])[0]
    X["flag_count"] = (df[FLAGS].to_numpy() > 0).sum(1)
    X["disagree"] = np.abs(k1L - wallL)
    X["llr"] = L(llr)
    return X.astype(np.float32)


def fit_predict(Xtr, ytr, Xva, init_tr, init_va, rounds):
    d = lgb.Dataset(Xtr, ytr, init_score=init_tr, categorical_feature=CAT, free_raw_data=False)
    m = lgb.train(PARAMS, d, num_boost_round=rounds)
    return m.predict(Xva, raw_score=True) + init_va


def main():
    t0 = time.time()
    df = pd.read_csv(ROOT / "data/playground-series-s6e11/train.csv")
    y = df["is_fraud"].to_numpy(np.int8)
    ids = df["id"].to_numpy()
    main_score, k1L, wallL = main_oof(df)
    assert abs(roc_auc_score(y, main_score) - 0.9527723622444482) < 1e-9
    llr = np.load(ROOT / "experiments/2026-11-14_llr_feature/results/llr_feature.npz")["train"]
    X = build(df, k1L, wallL, llr)
    init = L(main_score)
    folds = np.empty(len(y), dtype=int)
    for f, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(ids, y)):
        folds[va] = f

    oof = np.zeros(len(y))
    placebo = np.zeros(len(y))
    per = []
    for f in range(5):
        tr, va = folds != f, folds == f
        Xtr, ytr, Xva = X[tr], y[tr], X[va]
        itr, iva = init[tr], init[va]
        best_r = 300
        oof[va] = fit_predict(Xtr, ytr, Xva, itr, iva, best_r)
        rng = np.random.default_rng(500 + f)
        ysh = ytr.copy()
        rng.shuffle(ysh)
        placebo[va] = fit_predict(Xtr, ysh, Xva, itr, iva, 300)
        perf = float(roc_auc_score(y[va], oof[va]))
        pbase = float(roc_auc_score(y[va], init[va]))
        per.append({"fold": f, "rounds": best_r, "main": pbase, "residual": perf,
                    "delta": perf - pbase,
                    "placebo": float(roc_auc_score(y[va], placebo[va]))})
        print(json.dumps(per[-1]), flush=True)

    pooled = float(roc_auc_score(y, oof))
    base = float(roc_auc_score(y, init))
    res = {"base_auc": base, "residual_auc": pooled, "delta": pooled - base,
           "placebo_auc": float(roc_auc_score(y, placebo)),
           "wins": int(sum(p["delta"] > 0 for p in per)), "folds": per,
           "gate": "pooled >= +5e-5 and >=4/5 folds positive",
           "passed": bool(pooled - base >= 5e-5 and sum(p["delta"] > 0 for p in per) >= 4),
           "seconds": round(time.time() - t0, 1)}
    np.savez_compressed(EXP / "results" / "oof.npz", oof=oof.astype(np.float32),
                        placebo=placebo.astype(np.float32), init=init.astype(np.float32))
    (EXP / "results" / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "folds"}, indent=1))


if __name__ == "__main__":
    main()
