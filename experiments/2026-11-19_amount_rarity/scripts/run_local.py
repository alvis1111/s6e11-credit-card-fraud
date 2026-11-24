"""Local run of the amount-rarity screen (2026-11-19).

Identical protocol to scripts/kernel_template.py, with three substitutions forced by the host:
  * inputs read from the project instead of /kaggle/input,
  * the primary score loaded exactly (float32) instead of a 16-bit rank payload,
  * n_jobs=8 on this 16-core machine.
Everything else (10 quantile bins, LightGBM multiclass on the masked frame, 3 inner folds,
feature = -log(p_cond/p_marg), control vs experiment rerankers, folds 0 and 1) is unchanged.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
N_BINS, INNER_FOLDS, SEED, JOBS = 10, 3, 2026, 8

AMOUNT_PARAMS = dict(objective="multiclass", num_class=N_BINS, n_estimators=80, learning_rate=0.10,
                     num_leaves=31, min_child_samples=200, subsample=0.8, subsample_freq=1,
                     colsample_bytree=0.8, n_jobs=JOBS, verbose=-1)
RERANK_PARAMS = dict(objective="binary", n_estimators=300, learning_rate=0.05, num_leaves=15,
                     min_child_samples=200, subsample=0.8, subsample_freq=1,
                     colsample_bytree=1.0, n_jobs=JOBS, verbose=-1)


def amount_bins(amount_train: np.ndarray, amount_all: np.ndarray):
    edges = np.unique(np.quantile(amount_train, np.linspace(0, 1, N_BINS + 1)))
    assert len(edges) == N_BINS + 1, len(edges)
    return np.searchsorted(edges[1:-1], amount_all, side="right").astype(np.int16), edges


def rarity_feature(proba, bins, marg):
    p = np.clip(proba[np.arange(len(bins)), bins], 1e-6, 1.0)
    return -np.log(p / marg[bins])


def main() -> None:
    t0 = time.time()
    train = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "train.csv")
    y = train["is_fraud"].to_numpy(np.int64)
    n = len(train)
    rank = np.load(EXP / "data" / "kernel_input" / "primary_oof.npy").astype(np.float64)
    assert len(rank) == n
    amount = train["amount_usd"].to_numpy(np.float64)
    feats = train.drop(columns=["id", "is_fraud", "amount_usd"]).copy()
    for c in feats.columns:
        if feats[c].dtype == object or str(feats[c].dtype) == "bool":
            feats[c] = feats[c].astype("category")
    folds = np.empty(n, dtype=np.int8)
    for f, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(n), y)):
        folds[va] = f

    out = {"n": int(n), "exact_primary_auc": float(roc_auc_score(y, rank)),
           "params": {"bins": N_BINS, "inner_folds": INNER_FOLDS, "n_jobs": JOBS}, "folds": {}}
    for f in (0, 1):
        tf = time.time()
        tr, va = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
        b_all, edges = amount_bins(amount[tr], amount)
        b_tr, b_va = b_all[tr], b_all[va]
        marg = np.bincount(b_tr, minlength=N_BINS).astype(np.float64) / len(tr)
        print(f"[fold {f}] rows tr={len(tr)} va={len(va)} edges={np.round(edges, 2).tolist()}", flush=True)

        rarity_tr = np.empty(len(tr))
        for k, (itr, iva) in enumerate(StratifiedKFold(INNER_FOLDS, shuffle=True, random_state=SEED).split(tr, b_tr)):
            tk = time.time()
            m = lgb.LGBMClassifier(**AMOUNT_PARAMS)
            m.fit(feats.iloc[tr[itr]], b_tr[itr])
            rarity_tr[iva] = rarity_feature(m.predict_proba(feats.iloc[tr[iva]]), b_tr[iva], marg)
            print(f"[fold {f}] inner {k} {time.time()-tk:.0f}s", flush=True)
        m_full = lgb.LGBMClassifier(**AMOUNT_PARAMS)
        m_full.fit(feats.iloc[tr], b_tr)
        rarity_va = rarity_feature(m_full.predict_proba(feats.iloc[va]), b_va, marg)

        Xc_tr = np.column_stack([rank[tr], b_tr]); Xc_va = np.column_stack([rank[va], b_va])
        Xe_tr = np.column_stack([rank[tr], b_tr, rarity_tr]); Xe_va = np.column_stack([rank[va], b_va, rarity_va])
        ctrl = lgb.LGBMClassifier(**RERANK_PARAMS).fit(Xc_tr, y[tr])
        exp = lgb.LGBMClassifier(**RERANK_PARAMS).fit(Xe_tr, y[tr])
        p_ctrl, p_exp, p_pri = ctrl.predict_proba(Xc_va)[:, 1], exp.predict_proba(Xe_va)[:, 1], rank[va]

        rec = {"fold": f, "train": int(len(tr)), "val": int(len(va)),
               "auc_primary": float(roc_auc_score(y[va], p_pri)),
               "auc_control": float(roc_auc_score(y[va], p_ctrl)),
               "auc_experiment": float(roc_auc_score(y[va], p_exp)),
               "exp_minus_control": float(roc_auc_score(y[va], p_exp) - roc_auc_score(y[va], p_ctrl)),
               "exp_minus_primary": float(roc_auc_score(y[va], p_exp) - roc_auc_score(y[va], p_pri)),
               "control_minus_primary": float(roc_auc_score(y[va], p_ctrl) - roc_auc_score(y[va], p_pri)),
               "rarity_auc_alone": float(roc_auc_score(y[va], rarity_va)),
               "rarity_mean_fraud": float(rarity_va[y[va] == 1].mean()),
               "rarity_mean_legit": float(rarity_va[y[va] == 0].mean()),
               "rarity_q": [float(v) for v in np.quantile(rarity_va, [0.01, 0.5, 0.99])],
               "bin_counts_val": np.bincount(b_va, minlength=N_BINS).astype(int).tolist(),
               "seconds": round(time.time() - tf, 1)}
        print(json.dumps(rec), flush=True)
        out["folds"][str(f)] = rec

    out["two_fold_both_better"] = bool(all(out["folds"][str(f)]["exp_minus_control"] > 0 for f in (0, 1))
                                       and all(out["folds"][str(f)]["exp_minus_primary"] > 0 for f in (0, 1)))
    out["seconds_total"] = round(time.time() - t0, 1)
    (EXP / "results").mkdir(exist_ok=True)
    (EXP / "results" / "screen_local.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
