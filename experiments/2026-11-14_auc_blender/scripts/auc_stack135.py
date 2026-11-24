"""AUC-objective stacking on the 135-member pool, versus the log-loss stack.

The six-member screen showed that under a convex sum-to-1 constraint the log-loss fit is
far from AUC-optimal, but the AUC optimum simply collapses onto the single best member
(Part 12 / meta135). This script asks the same question where it could actually matter:
the 135-member pool, where the log-loss logistic stack reaches 0.952462 -- still 1.03e-4
below Part 12 alone (0.952565).

If an AUC objective concentrates the weights on the genuinely best members instead of
diluting them, it might close that gap. That is the hypothesis under test.

Implementation notes
  * objective: smoothed pairwise loss  sum_{pos,neg} log(1+exp(-(z+ - z-)/T)), T=0.1;
    evaluated through histograms + FFT convolution, so no pair enumeration;
  * gradient: exact w.r.t. z, with the class-sum evaluated on the binned distribution
    (same representation as the objective), then X^T dz;
  * optimiser: Adam, initialised at the log-loss logistic coefficients, small L2;
  * folds: seed-42 five folds, fit on four, score the held-out fold; the held-out fold
    is never touched during optimisation.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import fftconvolve
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
BANK = ROOT / "experiments" / "2026-11-13_fusion_layer_ablation" / "data"
ALEX = ROOT / "experiments" / "2026-11-14_public_lm_recheck" / "data" / "alex"
BUNDLE = ROOT / "experiments" / "2026-11-14_public_lm_recheck" / "data" / "bundle" / "rank1_q17_streams.npz"
GOLEM = ROOT / "experiments" / "2026-11-11_golem_screen" / "data"
AMAN = ROOT / "experiments" / "2026-11-11_part9_oof_audit" / "data" / "aman_vault"
T, NBINS, L2 = 0.1, 2048, 1e-4
C_LOGIT = 1e-2
STEPS, LR, PATIENCE = 80, 3e-3, 3


def L(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).ravel()
    return logit((rankdata(v) - 0.5) / len(v))


def build_pool(y):
    cols, names = [], []
    seen: list[np.ndarray] = []

    def add(name, arr):
        arr = np.asarray(arr, dtype=np.float64).ravel()
        if arr.shape != (len(y),) or not np.isfinite(arr).all():
            return
        col = L(arr)
        for s in seen:
            if np.array_equal(s, col):
                return
        seen.append(col)
        cols.append(col)
        names.append(name)

    man = pd.read_csv(BANK / "manifest.csv")
    for n in man["name"]:
        add(f"b:{n}", np.load(BANK / f"oof_{n}.npy"))
    add("megayak_lm", np.load(ROOT / "experiments" / "2026-11-11_lm_ladder_095346" / "data" / "mega" / "lm_oof.npy"))
    z = np.load(BUNDLE, allow_pickle=False)
    for s in [str(x) for x in z["stream_names"]]:
        if f"oof_{s}" in z.files and s not in set(man["name"]) | {"megayak_5f_lm", "megayak_lm"}:
            add(f"s:{s}", z[f"oof_{s}"])
    for p in sorted(ALEX.glob("oof_*.npy")):
        add(f"alex:{p.stem[4:]}", np.load(p))
    for p in sorted(GOLEM.glob("oof_*.npy")):
        add(f"golem:{p.stem[4:]}", np.load(p))
    for p in sorted(AMAN.glob("oof_*.npy")):
        add(f"aman:{p.stem[4:].replace('oof_', '')}", np.load(p))
    return np.column_stack(cols), names


def make_kernels(width: float, n: int):
    """Loss kernel and the two conjugate gradient kernels.

    K(s) = sum_j sigma(-(s - s_j)/T)   -> kernel expit(-d/T)
    for a NEGATIVE row the contribution is sum_j sigma(-(s_j - s)/T), which is the same
    kernel evaluated with the sign of d reversed: expit(+d/T). Using one kernel for both
    classes flips the sign of every negative-row gradient.
    """
    d = (np.arange(2 * n - 1) - (n - 1)) * width
    return np.logaddexp(0.0, -d / T), expit(-d / T), expit(d / T)


def hist(z, y, lo, width, n):
    edges = lo + width * (np.arange(n + 1) - 0.5)
    return (np.histogram(z[y == 1], bins=edges)[0].astype(np.float64),
            np.histogram(z[y == 0], bins=edges)[0].astype(np.float64))


def auc_objective(z, y, lo, width):
    """Smoothed pairwise loss plus its gradient with respect to z.

    Bins are centred on lo + k*width, so the lookup index is round((z - lo)/width); the
    earlier +NBINS//2 offset walked the lookup off the convolution and clipped masses
    into the last bin.
    """
    pos, neg = hist(z, y, lo, width, NBINS)
    k_f, k_minus, k_plus = make_kernels(width, NBINS)
    inner_neg = fftconvolve(neg, k_f)[NBINS - 1: 2 * NBINS - 1]
    n_pairs = pos.sum() * neg.sum()
    loss = float(pos @ inner_neg) / n_pairs
    # positive rows: -1/T * sum_neg sigma(-(z_i - z_j)/T); negative rows: +1/T * sum_pos sigma(+(z_i - z_j)/T)
    g_neg = fftconvolve(neg, k_minus)[NBINS - 1: 2 * NBINS - 1]
    g_pos = fftconvolve(pos, k_plus)[NBINS - 1: 2 * NBINS - 1]
    b = np.clip(np.rint((z - lo) / width).astype(np.int64), 0, NBINS - 1)
    dz = np.where(y == 1, -g_neg[b], g_pos[b]) / T / n_pairs
    return loss, dz


def fit_auc(X, y, w0):
    w = w0.copy()
    m = np.zeros_like(w)
    v = np.zeros_like(w)
    lo = float((X @ w).min()) - 1.0
    hi = float((X @ w).max()) + 1.0
    width = (hi - lo) / (NBINS - 1) * 2  # generous range for weight drift
    best_w, best_auc, stale = w.copy(), roc_auc_score(y, X @ w), 0
    for step in range(1, STEPS + 1):
        z = X @ w
        _, dz = auc_objective(z, y, lo, width)
        g = X.T @ dz + 2 * L2 * w
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        w -= LR * (m / (1 - 0.9 ** step)) / (np.sqrt(v / (1 - 0.999 ** step)) + 1e-8)
        if step % 10 == 0:
            auc = roc_auc_score(y, X @ w)
            if auc > best_auc + 1e-7:
                best_w, best_auc, stale = w.copy(), auc, 0
            else:
                stale += 1
                if stale >= PATIENCE:
                    break
    return best_w, best_auc, step


def main() -> None:
    t0 = time.time()
    (EXP / "results").mkdir(parents=True, exist_ok=True)
    y = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "train.csv", usecols=["is_fraud"])["is_fraud"].to_numpy(np.int8)
    folds = [v for _, v in StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y)]
    X, names = build_pool(y)
    print(f"pool {len(names)} members, {X.nbytes / 1e6:.0f} MB")

    pred_logit = np.zeros(len(y))
    pred_auc = np.zeros(len(y))
    rows = []
    for k, va in enumerate(folds):
        tr = np.setdiff1d(np.arange(len(y)), va)
        clf = LogisticRegression(C=C_LOGIT, tol=1e-6, max_iter=5000, solver="lbfgs")
        clf.fit(X[tr], y[tr])
        pred_logit[va] = clf.decision_function(X[va])
        w_auc, train_auc, steps = fit_auc(X[tr], y[tr], clf.coef_.ravel())
        pred_auc[va] = X[va] @ w_auc + clf.intercept_[0]  # keep the fold intercept so the pooled score is comparable
        a_l = float(roc_auc_score(y[va], pred_logit[va]))
        a_a = float(roc_auc_score(y[va], pred_auc[va]))
        rows.append({"fold": k, "logloss_auc": a_l, "auc_auc": a_a, "delta": a_a - a_l,
                     "steps": steps, "train_auc_after": train_auc, "logit_iter": int(clf.n_iter_[0]),
                     "weight_norm_logloss": float(np.linalg.norm(clf.coef_)),
                     "weight_norm_auc": float(np.linalg.norm(w_auc)),
                     "top_members_auc": [names[i] for i in np.argsort(-np.abs(w_auc))[:5]]})
        print(f"fold {k}: logloss {a_l:.9f} | auc {a_a:.9f} | delta {a_a - a_l:+.9f} | steps {steps}")

    pl = float(roc_auc_score(y, pred_logit))
    pa = float(roc_auc_score(y, pred_auc))
    p12 = np.load(ROOT / "experiments" / "2026-11-11_part12_wide_lm" / "data" / "wide_lm_stack_nested.npy")
    base12 = float(roc_auc_score(y, p12))
    out = {"n_members": len(names), "settings": {"T": T, "nbins": NBINS, "l2": L2, "C_logit": C_LOGIT,
                                                 "steps": STEPS, "lr": LR},
           "pooled": {"logloss_auc": pl, "auc_auc": pa, "delta": pa - pl, "part12": base12,
                      "auc_minus_part12": pa - base12,
                      "folds_better_than_logloss": int(sum(r["delta"] > 0 for r in rows))},
           "folds": rows, "seconds": round(time.time() - t0, 1)}
    np.save(EXP / "results" / "auc_stack_oof.npy", np.column_stack([pred_logit, pred_auc]))
    (EXP / "results" / "auc_stack135.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\npooled logloss {pl:.9f} | auc {pa:.9f} | delta {pa - pl:+.9f} | vs part12 {pa - base12:+.9f} "
          f"({out['seconds']}s)")


if __name__ == "__main__":
    main()
