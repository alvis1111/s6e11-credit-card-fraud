"""Diagnostics for the amount model behind the rarity feature (fold 0, 2026-11-19)."""

from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
N_BINS = 10
PARAMS = dict(objective="multiclass", num_class=N_BINS, n_estimators=80, learning_rate=0.10,
              num_leaves=31, min_child_samples=200, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.8, n_jobs=8, verbose=-1)


def main() -> None:
    train = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "train.csv")
    y = train["is_fraud"].to_numpy(np.int64)
    amount = train["amount_usd"].to_numpy(float)
    feats = train.drop(columns=["id", "is_fraud", "amount_usd"]).copy()
    for c in feats.columns:
        if feats[c].dtype == object or str(feats[c].dtype) == "bool":
            feats[c] = feats[c].astype("category")
    folds = np.empty(len(train), dtype=np.int8)
    for f, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y)):
        folds[va] = f
    tr, va = np.flatnonzero(folds != 0), np.flatnonzero(folds == 0)
    edges = np.unique(np.quantile(amount[tr], np.linspace(0, N_BINS + 1 and 1, N_BINS + 1)))
    b_tr = np.searchsorted(edges[1:-1], amount[tr], side="right")
    b_va = np.searchsorted(edges[1:-1], amount[va], side="right")
    m = lgb.LGBMClassifier(**PARAMS).fit(feats.iloc[tr], b_tr)
    p = m.predict_proba(feats.iloc[va])
    top1 = float((p.argmax(1) == b_va).mean())
    top3 = float(np.mean([b_va[i] in np.argsort(p[i])[-3:] for i in range(len(b_va))]))
    ll = float(log_loss(b_va, p, labels=list(range(N_BINS))))
    base_ll = float(log_loss(b_va, np.tile(np.bincount(b_tr, minlength=N_BINS) / len(tr), (len(va), 1)), labels=list(range(N_BINS))))
    rates = [float(y[va][b_va == b].mean()) for b in range(N_BINS)]
    counts = [int((b_va == b).sum()) for b in range(N_BINS)]
    out = {"fold": 0, "top1": top1, "top3": top3, "logloss": ll, "logloss_marginal": base_ll,
           "fraud_rate_by_amount_bin": rates, "count_by_bin": counts,
           "amount_edges": [float(e) for e in edges]}
    (EXP / "results" / "amount_model_diagnostics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
