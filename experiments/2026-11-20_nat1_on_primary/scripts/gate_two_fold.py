"""Two-fold bidirectional gate for the self-trained natural-text LM on the primary (2026-11-20).

nat1 OOF lives in experiments/2026-11-12_lm_member_v1/results/nat1/oof_{0,1}.npy, shape
(139,992, 10, 2) of log-probabilities; its score is the mean over the 10 orders of
log p(y=1) - log p(y=0). Primary is the stored OOF logit score.

Protocol: rank-logit both vectors inside each fold, fit a 2-column logistic on one fold, score
the other, compare with the primary's AUC on the scored fold. Two directions only.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
N = 699960
NAT = ROOT / "experiments" / "2026-11-12_lm_member_v1" / "results" / "nat1"


def L(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, np.float64).ravel()
    return logit(np.clip((rankdata(v) - 0.5) / len(v), 1e-7, 1 - 1e-7))


def main() -> None:
    y = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "train.csv", usecols=["is_fraud"]).is_fraud.to_numpy()
    folds = np.empty(N, dtype=np.int8)
    for f, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(N), y)):
        folds[va] = f
    prim = np.load(ROOT / "experiments" / "2026-11-19_amount_rarity" / "data" / "kernel_input" / "primary_oof.npy").astype(np.float64)

    data = {}
    for f in (0, 1):
        a = np.load(NAT / f"oof_{f}.npy").astype(np.float64)
        s = a[:, :, 1].mean(1) - a[:, :, 0].mean(1)
        yf = y[folds == f]
        data[f] = {"lp": L(prim[folds == f]), "ln": L(s), "y": yf,
                   "nat_auc": float(roc_auc_score(yf, s)),
                   "primary_auc": float(roc_auc_score(yf, prim[folds == f]))}

    rows = []
    for fit_f, sc_f in ((0, 1), (1, 0)):
        tr, te = data[fit_f], data[sc_f]
        m = LogisticRegression(C=1.0, max_iter=2000).fit(np.c_[tr["lp"], tr["ln"]], tr["y"])
        p = m.decision_function(np.c_[te["lp"], te["ln"]])
        base = te["primary_auc"]
        rows.append({"fit_fold": fit_f, "score_fold": sc_f, "base": base,
                     "blended": float(roc_auc_score(te["y"], p)),
                     "delta": float(roc_auc_score(te["y"], p) - base),
                     "coef": [float(c) for c in m.coef_[0]],
                     "nat_coef": float(m.coef_[0][1])})
    out = {"nat_auc_per_fold": {str(f): data[f]["nat_auc"] for f in (0, 1)},
           "primary_auc_per_fold": {str(f): data[f]["primary_auc"] for f in (0, 1)},
           "directions": rows,
           "both_negative": bool(all(r["delta"] < 0 for r in rows)),
           "gate": {"threshold": 5e-5, "folds_required": 2},
           "passed": bool(all(r["delta"] >= 5e-5 for r in rows))}
    (EXP / "results").mkdir(exist_ok=True)
    (EXP / "results" / "gate_two_fold.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
