"""Amount-rarity screen, logistic-regression control (2026-11-19).

The GBDT control in run_local.py loses ~1e-3 against the primary on both folds — the model, not the
feature, dominates. This run keeps the identical folds and feature and replaces the reranker with
LogisticRegression, which is monotone in the score by construction:

  sanity : [L(primary)]
  control: [L(primary), amount-bin one-hot]
  experiment: control + standardized rarity

If the sanity model does not reproduce the primary's AUC to ~1e-6, the harness is wrong.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
N_BINS, INNER_FOLDS, SEED = 10, 3, 2026


def amount_bins(amount_train, amount_all):
    edges = np.unique(np.quantile(amount_train, np.linspace(0, 1, N_BINS + 1)))
    assert len(edges) == N_BINS + 1
    return np.searchsorted(edges[1:-1], amount_all, side="right").astype(np.int16), edges


def rarity_feature(proba, bins, marg):
    p = np.clip(proba[np.arange(len(bins)), bins], 1e-6, 1.0)
    return -np.log(p / marg[bins])


def onehot(b):
    return np.eye(N_BINS, dtype=np.float64)[b]


def main() -> None:
    import lightgbm as lgb
    t0 = time.time()
    train = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "train.csv")
    y = train["is_fraud"].to_numpy(np.int64)
    n = len(train)
    score = np.load(EXP / "data" / "kernel_input" / "primary_oof.npy").astype(np.float64)
    r = (np.argsort(np.argsort(score)) + 0.5) / n
    lscore = logit(np.clip(r, 1e-7, 1 - 1e-7))
    amount = train["amount_usd"].to_numpy(np.float64)
    feats = train.drop(columns=["id", "is_fraud", "amount_usd"]).copy()
    for c in feats.columns:
        if feats[c].dtype == object or str(feats[c].dtype) == "bool":
            feats[c] = feats[c].astype("category")
    folds = np.empty(n, dtype=np.int8)
    for f, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(n), y)):
        folds[va] = f

    params = dict(objective="multiclass", num_class=N_BINS, n_estimators=80, learning_rate=0.10,
                  num_leaves=31, min_child_samples=200, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.8, n_jobs=8, verbose=-1)
    out = {"n": n, "folds": {}}
    for f in (0, 1):
        tr, va = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
        b_all, edges = amount_bins(amount[tr], amount)
        b_tr, b_va = b_all[tr], b_all[va]
        marg = np.bincount(b_tr, minlength=N_BINS).astype(np.float64) / len(tr)
        rarity_tr = np.empty(len(tr))
        for itr, iva in StratifiedKFold(INNER_FOLDS, shuffle=True, random_state=SEED).split(tr, b_tr):
            m = lgb.LGBMClassifier(**params).fit(feats.iloc[tr[itr]], b_tr[itr])
            rarity_tr[iva] = rarity_feature(m.predict_proba(feats.iloc[tr[iva]]), b_tr[iva], marg)
        m_full = lgb.LGBMClassifier(**params).fit(feats.iloc[tr], b_tr)
        rarity_va = rarity_feature(m_full.predict_proba(feats.iloc[va]), b_va, marg)

        oh_tr, oh_va = onehot(b_tr), onehot(b_va)
        mu, sd = rarity_tr.mean(), rarity_tr.std()
        z_tr, z_va = (rarity_tr - mu) / sd, (rarity_va - mu) / sd

        def lr(Xtr, Xva):
            clf = LogisticRegression(C=1.0, max_iter=2000).fit(Xtr, y[tr])
            return clf.predict_proba(Xva)[:, 1], clf

        p_sane, _ = lr(lscore[tr, None], lscore[va, None])
        p_ctrl, c_ctrl = lr(np.column_stack([lscore[tr], oh_tr]), np.column_stack([lscore[va], oh_va]))
        p_exp, c_exp = lr(np.column_stack([lscore[tr], oh_tr, z_tr]), np.column_stack([lscore[va], oh_va, z_va]))

        auc = lambda p: float(roc_auc_score(y[va], p))
        rec = {"fold": f, "auc_primary": float(roc_auc_score(y[va], score[va])),
               "auc_sanity_score_only": auc(p_sane),
               "auc_control": auc(p_ctrl), "auc_experiment": auc(p_exp),
               "exp_minus_control": auc(p_exp) - auc(p_ctrl),
               "exp_minus_primary": auc(p_exp) - float(roc_auc_score(y[va], score[va])),
               "control_minus_primary": auc(p_ctrl) - float(roc_auc_score(y[va], score[va])),
               "sanity_minus_primary": auc(p_sane) - float(roc_auc_score(y[va], score[va])),
               "coef_rarity": float(c_exp.coef_[0][-1]),
               "rarity_auc_alone": float(roc_auc_score(y[va], rarity_va)),
               "seconds": round(time.time() - t0, 1)}
        print(json.dumps(rec), flush=True)
        out["folds"][str(f)] = rec
    (EXP / "results").mkdir(exist_ok=True)
    (EXP / "results" / "screen_lr.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
