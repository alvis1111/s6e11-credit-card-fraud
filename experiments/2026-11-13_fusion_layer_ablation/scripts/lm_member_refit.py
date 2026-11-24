"""Honest refit test of the language-model direction: add megayak's LM as a 71st member.

The 70-member bank has no language model in it, so the fold-0 gate we ran (fixed 10%
addition on top of Part 12) was never a test of "does an LM earn a place in a refitted
stack". This is that test, using the only LM with a complete five-fold OOF and a
matching test file (megayak, 0.950428 pooled).

Same protocol as stack_baseline.py: outer five folds, fit on four, score the fifth,
C fixed at 1e-2. The delta is the honest marginal value of the LM member; the proxy
version (add it at a fixed weight to the finished ranking) is reported alongside for
comparison, because refit_vs_proxy.py showed the two agree only 24% of the time.

Our own natural-text LM cannot enter this test: it has fold-0 OOF only, so it has no
values on the four folds the stacker would be fitted on.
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
DATA = EXP / "data"
C = 1e-2


def L(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).ravel()
    return logit((rankdata(v) - 0.5) / len(v))


def outer_fit(X, y, split):
    pred = np.zeros(len(y))
    for tr, va in split:
        clf = LogisticRegression(C=C, max_iter=2000, solver="lbfgs")
        clf.fit(X[tr], y[tr])
        pred[va] = clf.decision_function(X[va])
    return pred


def main() -> None:
    man = pd.read_csv(DATA / "manifest.csv")
    names = man["name"].tolist()
    y = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "train.csv", usecols=["is_fraud"])["is_fraud"].to_numpy(np.int8)
    split = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))

    X = np.empty((len(y), len(names)), dtype=np.float32)
    for j, n in enumerate(names):
        X[:, j] = L(np.load(DATA / f"oof_{n}.npy").ravel())
    lm = L(np.load(ROOT / "experiments" / "2026-11-11_lm_ladder_095346" / "data" / "mega" / "lm_oof.npy").ravel())

    base = outer_fit(X, y, split)
    base_auc = float(roc_auc_score(y, base))

    X2 = np.column_stack([X, lm.astype(np.float32)])
    with_lm = outer_fit(X2, y, split)
    with_auc = float(roc_auc_score(y, with_lm))

    per_fold = {}
    for k, (_, va) in enumerate(split):
        per_fold[k] = {
            "without_lm": float(roc_auc_score(y[va], base[va])),
            "with_lm": float(roc_auc_score(y[va], with_lm[va])),
        }
        per_fold[k]["delta"] = per_fold[k]["with_lm"] - per_fold[k]["without_lm"]

    # proxy: add the LM to the finished ranking at a few fixed weights, no refit
    proxy = {f"{w:.2f}": float(roc_auc_score(y, base + w * lm) - base_auc) for w in (0.02, 0.05, 0.10, 0.20)}

    out = {
        "coefficient": C,
        "bank_members": len(names),
        "honest_refit": {
            "without_lm": base_auc,
            "with_megayak_lm": with_auc,
            "delta": with_auc - base_auc,
            "per_fold": per_fold,
            "folds_improved": int(sum(v["delta"] > 0 for v in per_fold.values())),
        },
        "proxy_fixed_weight_on_final_ranking": proxy,
        "lm_member": {
            "source": "megayak/s6e11-target-first-lm lm_oof.npy",
            "own_oof_auc": float(roc_auc_score(y, lm)),
        },
        "limits": [
            "the bank is 70 tree/GLM/MLP members; goodpjw2008's 201-member Part 12 includes LMs and is 0.0011 stronger",
            "our own natural-text LM has fold-0 OOF only and cannot enter a five-fold refit",
            "one fixed regularisation point, no tuning on the scored rows",
        ],
    }
    (EXP / "results" / "lm_member_refit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
