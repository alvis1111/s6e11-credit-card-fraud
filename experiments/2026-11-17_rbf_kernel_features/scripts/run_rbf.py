"""RBF kernel-approximation features on top of the raw fields (2026-11-17 plan, option 1).

Question: does a fixed 256-dimensional RBF feature map of the numeric fields capture smooth
joint structure that a linear model on the raw columns cannot?

Fixed design, written before the run:
  inputs      24 raw fields: 19 numeric standardised inside each training fold, 5 categorical
              one-hot (levels fixed from the full column, an unsupervised choice)
  kernel      Nystroem(n_components=256, gamma = 1 / (19 * var(num_train))) -- the usual
              'scale' convention, fixed once; no bandwidth or component sweep
  model       LogisticRegression(C=1.0, solver='liblinear', dual=False, tol=1e-4, max_iter=200)
              fitted twice per fold: on the base matrix, and on base + 256 kernel columns
  folds       community seed-42 folds 0 and 1 only
  report      base AUC, base+kernel AUC, and the fixed 95% Part 12 + 5% kernel-model blend
  gate        both folds improve on Part 12 and the pooled delta is at least +5e-5

A model that scores better alone but does not lift the blend is a failure here.
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.exceptions import ConvergenceWarning
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

EXP = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[3]
P12 = ROOT / "experiments" / "2026-11-11_part12_wide_lm" / "data" / "wide_lm_stack_nested.npy"
CAT = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
WEIGHT = 0.05
N_COMP = 256
C_REG = 1.0


def L(v):
    v = np.asarray(v, dtype=np.float64).ravel()
    return logit(np.clip((rankdata(v) - 0.5) / len(v), 1e-7, 1 - 1e-7))


def fit_lr(X, y):
    clf = LogisticRegression(C=C_REG, solver="liblinear", dual=False, tol=1e-4, max_iter=200)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always", ConvergenceWarning)
        clf.fit(X, y)
        converged = not any(issubclass(w.category, ConvergenceWarning) for w in rec)
    return clf, converged


def main() -> None:
    t0 = time.time()
    tr = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "train.csv")
    te = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "test.csv", usecols=CAT)
    y = tr["is_fraud"].to_numpy(np.int8)
    num_cols = [c for c in tr.columns if c not in CAT + ["id", "is_fraud"]]
    # one-hot with a fixed level list from the full column (unsupervised, so no fold leakage)
    cats = pd.get_dummies(tr[CAT].astype(str), columns=CAT, dtype=np.float32)
    Xnum_all = tr[num_cols].to_numpy(np.float64)
    Xcat_all = cats.to_numpy(np.float32)

    splits = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))
    p12 = np.load(P12)
    out = {"design": "Nystroem 256 RBF + logistic regression; folds 0-1; fixed 95/5 blend",
           "gamma_rule": "1 / (n_numeric * var(train))", "n_components": N_COMP, "C": C_REG,
           "folds": []}
    pooled_y, pooled_base, pooled_blend = [], [], []
    for f in (0, 1):
        va = splits[f][1]
        fit = np.setdiff1d(np.arange(len(y)), va)
        t1 = time.time()
        sc = StandardScaler().fit(Xnum_all[fit])
        Ztr, Zva = sc.transform(Xnum_all[fit]), sc.transform(Xnum_all[va])
        gamma = 1.0 / (Ztr.shape[1] * Ztr.var())
        nys = Nystroem(gamma=gamma, n_components=N_COMP, random_state=0).fit(Ztr)
        Ktr, Kva = nys.transform(Ztr).astype(np.float32), nys.transform(Zva).astype(np.float32)

        Btr = np.hstack([Ztr.astype(np.float32), Xcat_all[fit]])
        Bva = np.hstack([Zva.astype(np.float32), Xcat_all[va]])
        clf_b, conv_b = fit_lr(Btr, y[fit])
        clf_k, conv_k = fit_lr(np.hstack([Btr, Ktr]), y[fit])

        pb = clf_b.predict_proba(Bva)[:, 1]
        pk = clf_k.predict_proba(np.hstack([Bva, Kva]))[:, 1]
        base12 = p12[va]
        blend = (1 - WEIGHT) * L(base12) + WEIGHT * L(pk)
        rec = {"fold": f, "gamma": float(gamma), "converged_base": conv_b, "converged_kernel": conv_k,
               "base_auc": float(roc_auc_score(y[va], pb)),
               "kernel_model_auc": float(roc_auc_score(y[va], pk)),
               "kernel_minus_base": float(roc_auc_score(y[va], pk) - roc_auc_score(y[va], pb)),
               "part12_auc": float(roc_auc_score(y[va], base12)),
               "blend_auc": float(roc_auc_score(y[va], blend)),
               "delta": float(roc_auc_score(y[va], blend) - roc_auc_score(y[va], base12)),
               "seconds": round(time.time() - t1, 1)}
        out["folds"].append(rec)
        pooled_y.append(y[va]); pooled_base.append(L(base12)); pooled_blend.append(L(blend))
        print(json.dumps(rec), flush=True)
        np.save(EXP / "results" / f"rbf_pred_fold{f}.npy", pk)
        (EXP / "results" / "rbf_features.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    yv = np.concatenate([np.asarray(a) for a in pooled_y])
    pb = np.concatenate([np.asarray(a) for a in pooled_base])
    pl = np.concatenate([np.asarray(a) for a in pooled_blend])
    pooled = {"part12_auc": float(roc_auc_score(yv, pb)), "blend_auc": float(roc_auc_score(yv, pl))}
    pooled["delta"] = pooled["blend_auc"] - pooled["part12_auc"]
    pooled["folds_better"] = int(sum(r["delta"] > 0 for r in out["folds"]))
    pooled["passed_gate"] = bool(pooled["folds_better"] == 2 and pooled["delta"] >= 5e-5)
    out["pooled"] = pooled
    out["seconds_total"] = round(time.time() - t0, 1)
    (EXP / "results" / "rbf_features.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("POOLED " + json.dumps(pooled), flush=True)


if __name__ == "__main__":
    main()
