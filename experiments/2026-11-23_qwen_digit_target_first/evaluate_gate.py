"""Fold-0 gate for direction A, computed locally against the pick's OOF."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
EXP = Path(__file__).resolve().parent
MAIN_AUC = 0.9527723622444482
W_MAIN = 0.05
W_ALT = 0.08


def L(x):
    return logit(np.clip((rankdata(x) - 0.5) / len(x), 1e-7, 1 - 1e-7))


def main_oof(df, folds):
    ids = df["id"].to_numpy()
    exp = ROOT / "experiments"
    p = exp / "2026-11-18_realmlp_v5_v28_transfer/data"
    v5 = pd.read_csv(p / "v5/oof_preds.csv")
    v28 = pd.read_csv(p / "v28/oof_preds.csv")
    k1 = np.load(exp / "2026-11-17_cv_replay_audit/results/K1_O.npy", allow_pickle=False)
    old = L(k1) + 0.15 * (L(v5.is_fraud.to_numpy()) - L(v28.is_fraud.to_numpy()))
    wall = pd.read_csv(exp / "2026-11-22_davut_wall_stack_blend/data/davut_wall/oof_wall_stack.csv",
                       usecols=["id", "fold", "stack_all"])
    assert np.array_equal(wall.id.to_numpy(), ids) and np.array_equal(wall.fold.to_numpy(), folds)
    return 0.65 * L(old) + 0.35 * L(wall.stack_all.to_numpy())


def main():
    train = pd.read_csv(ROOT / "data/playground-series-s6e11/train.csv", usecols=["id", "is_fraud"])
    folds = np.empty(len(train), dtype=int)
    for f, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(train[["id"]], train.is_fraud)):
        folds[va] = f

    main_score = main_oof(train, folds)
    assert abs(roc_auc_score(train.is_fraud.to_numpy(), main_score) - MAIN_AUC) < 1e-9

    d = np.load(EXP / "results/d_fold0.npy")
    kid = np.load(EXP / "results/ids_fold0.npy")
    pos = pd.Series(np.arange(len(train)), index=train.id.to_numpy()).loc[kid].to_numpy()
    y = train.is_fraud.to_numpy()[pos]
    m = main_score[pos]
    assert np.array_equal(folds[pos], np.zeros(len(pos), dtype=int)), "scores are not fold 0"

    standalone = float(roc_auc_score(y, d))
    base_auc = float(roc_auc_score(y, m))
    out = {"val_rows": int(len(y)), "fraud": int(y.sum()), "auc_d": standalone, "auc_main_fold0": base_auc,
           "w": {}, "subfolds": {}}
    for w in (W_MAIN, W_ALT):
        blend = (1 - w) * m + w * L(d)
        out["w"][str(w)] = {"auc": float(roc_auc_score(y, blend)), "delta": float(roc_auc_score(y, blend) - base_auc)}

    deltas = []
    for _, sv in StratifiedKFold(5, shuffle=True, random_state=777).split(m.reshape(-1, 1), y):
        mb, db, yb = m[sv], d[sv], y[sv]
        b0 = roc_auc_score(yb, mb)
        b1 = roc_auc_score(yb, (1 - W_MAIN) * mb + W_MAIN * L(db))
        deltas.append(b1 - b0)
    out["subfolds"] = {"deltas": [float(x) for x in deltas], "positive": int(sum(x > 0 for x in deltas))}

    out["gate"] = {
        "standalone_ge_0.9490": bool(standalone >= 0.9490),
        "blend_w0.05_ge_5e-5": bool(out["w"][str(W_MAIN)]["delta"] >= 5e-5),
        "subfolds_ge_4of5": bool(out["subfolds"]["positive"] >= 4),
    }
    out["passed"] = all(out["gate"].values())
    (EXP / "results/gate.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
