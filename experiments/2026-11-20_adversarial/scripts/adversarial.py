"""Adversarial validation: can a model tell train from test (and the original 20k from both)?

Three probes, all 5-fold stratified on the concatenated rows:
  A. train vs test            (the one that decides whether the public slice differs from private)
  B. original 20k vs train
  C. original 20k vs test
Report per-fold AUC, mean, and the top features by gain for probe A.
"""

from __future__ import annotations

import json
from pathlib import Path

import warnings

import lightgbm as lgb

warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "playground-series-s6e11"
ORIG = ROOT / "data" / "original" / "credit_card_fraud_2026.csv"
CAT = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
PARAMS = dict(objective="binary", n_estimators=200, learning_rate=0.05, num_leaves=63,
              min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
              n_jobs=8, verbose=-1)


def probe(name: str, a: pd.DataFrame, b: pd.DataFrame, y_a: int, y_b: int) -> dict:
    cols = [c for c in a.columns if c in b.columns and c != "is_fraud"]
    X = pd.concat([a[cols], b[cols]], ignore_index=True)
    y = np.r_[np.full(len(a), y_a), np.full(len(b), y_b)]
    for c in CAT:
        X[c] = X[c].astype("category")
    oof = np.zeros(len(y))
    gains = []
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=42).split(X, y):
        m = lgb.LGBMClassifier(**PARAMS)
        m.fit(X.iloc[tr], y[tr], eval_set=[(X.iloc[va], y[va])], callbacks=[lgb.early_stopping(30, verbose=False)])
        oof[va] = m.predict_proba(X.iloc[va])[:, 1]
        gains.append(m.booster_.feature_importance("gain"))
    gains = np.mean(gains, axis=0)
    top = sorted(zip(cols, gains), key=lambda t: -t[1])[:8]
    return {"probe": name, "rows_a": len(a), "rows_b": len(b),
            "auc": float(roc_auc_score(y, oof)),
            "per_fold": [float(roc_auc_score(y[va], oof[va])) for _, va in
                         StratifiedKFold(5, shuffle=True, random_state=42).split(X, y)],
            "top_features": [{"feature": f, "gain": float(g)} for f, g in top]}


def main() -> None:
    train = pd.read_csv(DATA / "train.csv").drop(columns=["id"])
    test = pd.read_csv(DATA / "test.csv").drop(columns=["id"])
    out = {"probes": [probe("train_vs_test", train, test, 0, 1)]}
    if ORIG.exists():
        orig = pd.read_csv(ORIG)
        common = [c for c in train.columns if c in orig.columns and c != "is_fraud"]
        out["original_columns_matched"] = len(common) == len(train.columns) - 1
        if out["original_columns_matched"]:
            out["probes"].append(probe("original_vs_train", orig[common], train[common], 0, 1))
            out["probes"].append(probe("original_vs_test", orig[common], test[common], 0, 1))
    (EXP / "results").mkdir(parents=True, exist_ok=True)
    (EXP / "results" / "adversarial.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
