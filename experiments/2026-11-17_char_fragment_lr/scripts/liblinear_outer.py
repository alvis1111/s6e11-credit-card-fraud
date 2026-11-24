"""Outer-fold evaluation with the stable solver (liblinear, C=1), folds 0 and 1.

Same 11 fields, same tokens, same hashing as the first run; the only change is the solver
that the solver_check showed to converge (17 iterations, margins inside +-14). This decides
whether the representation is worth a further, properly paired C0/C1 comparison.
"""

from __future__ import annotations

import importlib.util
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

EXP = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("run_char", EXP / "scripts" / "run_char.py")
rc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rc)
P12 = ROOT / "experiments" / "2026-11-11_part12_wide_lm" / "data" / "wide_lm_stack_nested.npy"
WEIGHT = 0.05


def L(v):
    v = np.asarray(v, dtype=np.float64).ravel()
    return logit(np.clip((rankdata(v) - 0.5) / len(v), 1e-7, 1 - 1e-7))


def main() -> None:
    t0 = time.time()
    tr = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "train.csv")
    text = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "train.csv", usecols=rc.NUM, dtype=str)
    y = tr["is_fraud"].to_numpy(np.int8)
    X_text = rc.tokens_for({c: text[c].to_numpy() for c in rc.NUM},
                           {c: tr[c].astype(str).to_numpy() for c in rc.CAT}, len(tr))
    splits = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))
    p12 = np.load(P12)
    vec = HashingVectorizer(n_features=rc.N_FEATURES, alternate_sign=False, norm=None,
                            analyzer="word", token_pattern=r"\S+", dtype=np.float64)

    out = {"solver": "liblinear C=1 tol=1e-4 max_iter=200", "weight": WEIGHT, "folds": []}
    pooled_y, pooled_base, pooled_blend = [], [], []
    for f in (0, 1):
        va = splits[f][1]
        fit = np.setdiff1d(np.arange(len(y)), va)
        t1 = time.time()
        clf = LogisticRegression(C=1.0, solver="liblinear", dual=False, tol=1e-4, max_iter=200)
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always", ConvergenceWarning)
            clf.fit(vec.transform([X_text[i] for i in fit]), y[fit])
            conv = not any(issubclass(w.category, ConvergenceWarning) for w in rec)
        m = clf.decision_function(vec.transform([X_text[i] for i in va]))
        base = p12[va]
        blend = (1 - WEIGHT) * L(base) + WEIGHT * L(m)
        rec_out = {"fold": f, "converged": conv, "n_iter": int(np.ravel(clf.n_iter_)[0]),
                   "own_auc": float(roc_auc_score(y[va], m)),
                   "part12_auc": float(roc_auc_score(y[va], base)),
                   "blend_auc": float(roc_auc_score(y[va], blend)),
                   "delta": float(roc_auc_score(y[va], blend) - roc_auc_score(y[va], base)),
                   "seconds": round(time.time() - t1, 1)}
        out["folds"].append(rec_out)
        pooled_y.append(y[va]); pooled_base.append(L(base)); pooled_blend.append(L(blend))
        print(json.dumps(rec_out), flush=True)

    yv = np.concatenate([np.asarray(a) for a in pooled_y])
    pb = np.concatenate([np.asarray(a) for a in pooled_base])
    pl = np.concatenate([np.asarray(a) for a in pooled_blend])
    pooled = {"part12_auc": float(roc_auc_score(yv, pb)), "blend_auc": float(roc_auc_score(yv, pl))}
    pooled["delta"] = pooled["blend_auc"] - pooled["part12_auc"]
    pooled["folds_better"] = int(sum(r["delta"] > 0 for r in out["folds"]))
    pooled["passed_gate"] = bool(pooled["folds_better"] == 2 and pooled["delta"] >= 5e-5)
    out["pooled"] = pooled
    out["seconds_total"] = round(time.time() - t0, 1)
    (EXP / "results" / "liblinear_outer.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("POOLED " + json.dumps(pooled), flush=True)


if __name__ == "__main__":
    main()
