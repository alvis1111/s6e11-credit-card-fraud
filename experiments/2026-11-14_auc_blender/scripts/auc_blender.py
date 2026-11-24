"""AUC-targeting blender vs log-loss blender, same members, folds and constraints.

Competition metric is AUC (a ranking statistic) while the standing blender minimises
row-wise log-loss. The 2026-11-14 review proposed a controlled screen: fit a small
convex combination of members with a smoothed pairwise-AUC objective and compare it
against a log-loss fit under identical constraints.

Pre-registered design:
  members    six fixed, all with matching OOF:
               part12, meta135, megayak LM, lm7 seed7 (5-fold), gpt2 seed2026, masaya GPT-2
             all rank-logit transformed; ranks are label-free
  weights    w = softmax(theta): non-negative, sum to 1, no intercept, no free scale
  folds      seed-42 five folds: weights fit on four folds, scored on the held-out fold
  control    minimise mean log-loss (analytic gradient, SLSQP)
  treatment  minimise the smoothed pairwise loss  sum log(1+exp(-(s+ - s-)/T))
             with T = 0.1, initialised from the control weights, Nelder-Mead.
             Exact evaluation through histograms + FFT convolution (no pair enumeration)
  gate       pooled AUC gain >= +5e-5 and at least 4/5 folds better than the control

Meta-level check over public OOF; not fully nested, and it says nothing about the
0.95388 submission, which has no matching OOF.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import fftconvolve
from scipy.special import logit, softmax
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
POOL = ROOT / "experiments" / "2026-11-14_public_lm_recheck"
BUNDLE = POOL / "data" / "bundle" / "rank1_q17_streams.npz"
TEMPERATURE = 0.1
NBINS = 4096
TARGET = os.environ.get("TARGET", "softplus")   # softplus (local) or sigmoid (the published S6E9 recipe)


def L(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).ravel()
    return logit((rankdata(v) - 0.5) / len(v))


def smoothed_pair_loss(z: np.ndarray, y: np.ndarray, temp: float = TEMPERATURE) -> float:
    """sum over positive/negative pairs of log(1 + exp(-(z_i - z_j)/temp)), via FFT."""
    lo, hi = float(z.min()), float(z.max())
    if hi - lo < 1e-12:
        return 1.0
    width = (hi - lo) / (NBINS - 1)
    edges = lo + width * (np.arange(NBINS + 1) - 0.5)
    pos = np.histogram(z[y == 1], bins=edges)[0].astype(np.float64)
    neg = np.histogram(z[y == 0], bins=edges)[0].astype(np.float64)
    d = (np.arange(2 * NBINS - 1) - (NBINS - 1)) * width
    kernel = np.logaddexp(0.0, -d / temp) if TARGET == "softplus" else 0.5 * (1 + np.tanh(-d / (2 * temp)))  # sigmoid(-d/T), stable
    conv = fftconvolve(neg, kernel)
    inner = conv[NBINS - 1: 2 * NBINS - 1]
    total = float(pos @ inner)
    return total / (pos.sum() * neg.sum())


def fit_logloss(X, y):
    k = X.shape[1]

    def unpack(theta):
        return softmax(np.append(theta, 0.0))

    def obj(theta):
        z = X @ unpack(theta)
        return float(np.mean(np.logaddexp(0, z) - y * z))

    res = minimize(obj, np.zeros(k - 1), method="L-BFGS-B", options={"maxiter": 500})
    return unpack(res.x), res


def fit_auc(X, y, w0, maxiter=250):
    def unpack(theta):
        return softmax(np.append(theta, 0.0))

    def obj(theta):
        return smoothed_pair_loss(X @ unpack(theta), y)

    theta0 = np.log(np.clip(w0[:-1], 1e-6, None) / np.clip(w0[-1], 1e-6, None))
    res = minimize(obj, theta0, method="Nelder-Mead",
                   options={"maxiter": maxiter, "xatol": 2e-4, "fatol": 1e-9})
    return unpack(res.x), res


def main() -> None:
    t0 = time.time()
    (EXP / "results").mkdir(parents=True, exist_ok=True)
    y = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "train.csv", usecols=["is_fraud"])["is_fraud"].to_numpy(np.int8)
    folds = [v for _, v in StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y)]

    z = np.load(BUNDLE, allow_pickle=False)
    members = {
        "part12": np.load(ROOT / "experiments" / "2026-11-11_part12_wide_lm" / "data" / "wide_lm_stack_nested.npy"),
        "meta135": np.load(POOL / "results" / "pool_all_meta_oof.npy"),
        "megayak_lm": z["oof_megayak_5f_lm"].ravel(),
        "lm7_5fold": z["oof_lm7_5fold"].ravel(),
        "gpt2_s2026": z["oof_gpt2_seed2026"].ravel(),
        "masaya_gpt2": z["oof_masaya_gpt2"].ravel(),
    }
    names = list(members)
    X = np.column_stack([L(v) for v in members.values()]).astype(np.float64)
    for n in names:
        print(f"member {n:12s} own AUC {roc_auc_score(y, members[n]):.6f}")

    res = {"members": names, "temperature": TEMPERATURE, "nbins": NBINS,
           "member_auc": {n: float(roc_auc_score(y, v)) for n, v in members.items()},
           "folds": [], "weights": {}}
    pred_c = np.zeros(len(y))
    pred_a = np.zeros(len(y))
    for k, va in enumerate(folds):
        tr = np.setdiff1d(np.arange(len(y)), va)
        wc, rc = fit_logloss(X[tr], y[tr])
        wa, ra = fit_auc(X[tr], y[tr], wc)
        pred_c[va] = X[va] @ wc
        pred_a[va] = X[va] @ wa
        ac = float(roc_auc_score(y[va], pred_c[va]))
        aa = float(roc_auc_score(y[va], pred_a[va]))
        res["folds"].append({"fold": k, "logloss_auc": ac, "auc_auc": aa, "delta": aa - ac,
                             "logloss_w": wc.tolist(), "auc_w": wa.tolist(),
                             "logloss_converged": bool(rc.success), "auc_converged": bool(ra.success),
                             "auc_evals": int(ra.nfev)})
        print(f"fold {k}: logloss {ac:.9f} | auc {aa:.9f} | delta {aa - ac:+.9f}")

    pooled_c = float(roc_auc_score(y, pred_c))
    pooled_a = float(roc_auc_score(y, pred_a))
    res["pooled"] = {"logloss_auc": pooled_c, "auc_auc": pooled_a, "delta": pooled_a - pooled_c,
                     "folds_better": int(sum(f["delta"] > 0 for f in res["folds"])),
                     "passed_gate": bool(pooled_a - pooled_c >= 5e-5 and sum(f["delta"] > 0 for f in res["folds"]) >= 4)}
    np.save(EXP / "results" / "blender_oof.npy", np.column_stack([pred_c, pred_a]))
    res["seconds"] = round(time.time() - t0, 1)
    (EXP / "results" / "auc_blender.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\npooled: logloss {pooled_c:.9f} | auc {pooled_a:.9f} | delta {pooled_a - pooled_c:+.9f} "
          f"| folds better {res['pooled']['folds_better']}/5 | gate {res['pooled']['passed_gate']} "
          f"({res['seconds']}s)")


if __name__ == "__main__":
    main()
