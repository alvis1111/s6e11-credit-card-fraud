"""Amount-rarity screen, run as a Kaggle script kernel (2026-11-19).

Question: for two transactions with similar amounts and similar primary scores, does it help that
one amount is unusual *in its own context* (merchant category, channel, transaction history)?

Design (fixed before the run):
  * 10 equal-frequency amount bins, edges fitted on the outer training rows only.
  * P(bin | context) from LightGBM multiclass on every column except id, is_fraud and amount_usd.
  * feature = -log( p_cond(actual bin) / p_marg(bin) ), p_marg = bin share of the outer training rows.
  * cross-fitting: within the outer training rows, 3 inner folds; the held-out outer fold is scored
    by the model fitted on all outer training rows.
  * control reranker: primary rank + amount bin.  experiment: the same plus the rarity feature.
  * same folds, same LightGBM settings for both rerankers; folds 0 and 1 only.

The primary score travels as a 16-bit rank permutation (a tree reranker only uses thresholds, so a
monotone encoding is equivalent). It is expanded here and never leaves the kernel.
"""

from __future__ import annotations

import base64
import json
import zlib

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

DATA = "/kaggle/input/playground-series-s6e11"
N_BINS = 10
INNER_FOLDS = 3
SEED = 2026
PRIMARY_RANK_B64 = "@@PRIMARY_RANK_B64@@"

AMOUNT_PARAMS = dict(objective="multiclass", num_class=N_BINS, n_estimators=80, learning_rate=0.10,
                     num_leaves=31, min_child_samples=200, subsample=0.8, subsample_freq=1,
                     colsample_bytree=0.8, n_jobs=4, verbose=-1)
RERANK_PARAMS = dict(objective="binary", n_estimators=300, learning_rate=0.05, num_leaves=15,
                     min_child_samples=200, subsample=0.8, subsample_freq=1,
                     colsample_bytree=1.0, n_jobs=4, verbose=-1)


def amount_bins(amount_train: np.ndarray, amount_all: np.ndarray):
    edges = np.unique(np.quantile(amount_train, np.linspace(0, 1, N_BINS + 1)))
    assert len(edges) == N_BINS + 1, f"degenerate quantile edges: {len(edges)}"
    inner = edges[1:-1]
    return np.searchsorted(inner, amount_all, side="right").astype(np.int16), edges


def rarity_feature(proba: np.ndarray, bins: np.ndarray, marg: np.ndarray) -> np.ndarray:
    p = np.clip(proba[np.arange(len(bins)), bins], 1e-6, 1.0)
    return -np.log(p / marg[bins])


def main() -> None:
    train = pd.read_csv(f"{DATA}/train.csv")
    y = train["is_fraud"].to_numpy(np.int64)
    n = len(train)
    rank = np.frombuffer(zlib.decompress(base64.b64decode(PRIMARY_RANK_B64)), dtype=np.uint16).astype(np.float64)
    assert len(rank) == n, (len(rank), n)

    amount = train["amount_usd"].to_numpy(np.float64)
    feats = train.drop(columns=["id", "is_fraud", "amount_usd"]).copy()
    for c in feats.columns:
        if feats[c].dtype == object or str(feats[c].dtype) == "bool":
            feats[c] = feats[c].astype("category")
    folds = np.empty(n, dtype=np.int8)
    for f, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(n), y)):
        folds[va] = f

    out = {"n": int(n), "params": {"bins": N_BINS, "inner_folds": INNER_FOLDS,
                                   "amount": {k: v for k, v in AMOUNT_PARAMS.items() if k != "n_jobs"},
                                   "rerank": {k: v for k, v in RERANK_PARAMS.items() if k != "n_jobs"}},
           "folds": {}}
    for f in (0, 1):
        tr = np.flatnonzero(folds != f)
        va = np.flatnonzero(folds == f)
        b_all, edges = amount_bins(amount[tr], amount)
        b_tr, b_va = b_all[tr], b_all[va]
        marg = np.bincount(b_tr, minlength=N_BINS).astype(np.float64) / len(tr)

        # cross-fitted rarity on the training rows
        rarity_tr = np.empty(len(tr))
        inner = StratifiedKFold(INNER_FOLDS, shuffle=True, random_state=SEED).split(tr, b_tr)
        for itr, iva in inner:
            m = lgb.LGBMClassifier(**AMOUNT_PARAMS)
            m.fit(feats.iloc[tr[itr]], b_tr[itr])
            rarity_tr[iva] = rarity_feature(m.predict_proba(feats.iloc[tr[iva]]), b_tr[iva], marg)
        m_full = lgb.LGBMClassifier(**AMOUNT_PARAMS)
        m_full.fit(feats.iloc[tr], b_tr)
        rarity_va = rarity_feature(m_full.predict_proba(feats.iloc[va]), b_va, marg)

        def fit_rerank(cols, y_tr):
            m = lgb.LGBMClassifier(**RERANK_PARAMS)
            m.fit(cols, y_tr)
            return m

        Xc_tr = np.column_stack([rank[tr], b_tr]); Xc_va = np.column_stack([rank[va], b_va])
        Xe_tr = np.column_stack([rank[tr], b_tr, rarity_tr]); Xe_va = np.column_stack([rank[va], b_va, rarity_va])
        ctrl = fit_rerank(Xc_tr, y[tr])
        exp = fit_rerank(Xe_tr, y[tr])
        p_ctrl = ctrl.predict_proba(Xc_va)[:, 1]
        p_exp = exp.predict_proba(Xe_va)[:, 1]
        p_pri = rank[va]

        rec = {
            "fold": f, "train": int(len(tr)), "val": int(len(va)),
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
        }
        print(json.dumps({"fold": f, **rec}), flush=True)
        out["folds"][str(f)] = rec

    out["two_fold_both_better"] = bool(
        all(out["folds"][str(f)]["exp_minus_control"] > 0 for f in (0, 1)) and
        all(out["folds"][str(f)]["exp_minus_primary"] > 0 for f in (0, 1)))
    with open("/kaggle/working/results_amount_rarity.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
