"""Pairwise residual, with the ridge scale fixed (2026-11-18)

The reviewer's script minimises  mean(pair NLL) + 0.5*||coef||^2  with a hard-coded unit
penalty. Because the data term is averaged over ~6.5M weighted pairs, that penalty is about
seven orders of magnitude stronger than the C=1 equivalent in sklearn (which is
1/(2*C*N) on the summed loss, i.e. 1/(2N) on the averaged one), so the fitted correction is
pushed to ~0 and the run cannot say whether the fields carry ordering information.

This script keeps the feature construction, the paired sampling and the importance weights
exactly as written (imported from scripts/pairwise_residual_reviewer.py), and only reports a
few penalty scales, together with the size of the fitted correction:

    lam = 1      reviewer's setting (reference)
    lam = 1/N    equivalent to C=1 for this averaged objective
    lam = 100/N  equivalent to C=0.01

Gate unchanged: pooled delta >= +5e-5 and >= 4/5 folds.
"""

from __future__ import annotations

import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

EXP = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("rev", EXP / "scripts" / "pairwise_residual_reviewer.py")
rev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rev)


def objective(coef, matrix, base, pos, neg, weight, lam):
    score = base + matrix @ coef
    margin = score[pos] - score[neg]
    mass = weight / len(weight)
    g = mass * expit(-margin)
    g_row = np.bincount(neg, weights=g, minlength=len(base)) - np.bincount(pos, weights=g, minlength=len(base))
    loss = np.dot(mass, np.logaddexp(0, -margin)) + .5 * lam * np.dot(coef, coef)
    return loss, np.asarray(matrix.T @ g_row).ravel() + lam * coef


def main() -> None:
    t0 = time.time()
    train = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "train.csv")
    train.pop("id")
    y = train.pop("is_fraud").to_numpy()
    k1 = np.load(ROOT / "experiments" / "2026-11-17_cv_replay_audit" / "results" / "K1_O.npy")
    score = rev.rank_logit(k1)
    base_auc = roc_auc_score(y, score)
    assert abs(base_auc - 0.9526642487071364) < 1e-10

    splits = list(StratifiedKFold(5, shuffle=True, random_state=42).split(score, y))
    out = {"k1_auc": base_auc,
           "note": "features, sampling and weights identical to the reviewer script; only the ridge scale is varied",
           "configs": {}}
    for tag, lam_fn in (("lam=1 (reviewer)", lambda n: 1.0),
                        ("lam=1/N (C=1)", lambda n: 1.0 / n),
                        ("lam=10/N (C=0.1)", lambda n: 10.0 / n),
                        ("lam=100/N (C=0.01)", lambda n: 100.0 / n),
                        ("lam=1e4/N (C=1e-4)", lambda n: 1e4 / n)):
        oof = np.empty(len(y))
        per, norms, corr_sd, iters = [], [], [], []
        for f, (fit, val) in enumerate(splits):
            x, transformed = rev.bins_for_fold(train.iloc[fit], [train.iloc[val]])
            pos, neg, weight = rev.sample_pairs(y[fit], score[fit], 701 + f)
            lam = lam_fn(len(weight))
            res = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B",
                           args=(x, score[fit], pos, neg, weight, lam),
                           options={"maxiter": 200, "gtol": 1e-7})
            r = transformed[0] @ res.x
            oof[val] = score[val] + r
            per.append(float(roc_auc_score(y[val], oof[val]) - roc_auc_score(y[val], score[val])))
            norms.append(float(np.linalg.norm(res.x)))
            corr_sd.append(float(np.std(r)))
            iters.append(int(res.nit))
            print(f"{tag} fold {f}: delta {per[-1]:+.9f} |coef| {norms[-1]:.3e} sd(corr) {corr_sd[-1]:.3e} nit {iters[-1]}", flush=True)
        pooled = float(roc_auc_score(y, oof) - base_auc)
        out["configs"][tag] = {"pooled_delta": pooled, "per_fold_delta": per,
                               "folds_better": int(sum(d > 0 for d in per)),
                               "coef_norm": norms, "correction_sd": corr_sd, "n_iter": iters,
                               "passed": bool(pooled >= 5e-5 and sum(d > 0 for d in per) >= 4)}
        print(f"{tag}: pooled {pooled:+.9f} folds {out['configs'][tag]['folds_better']}/5", flush=True)
    out["seconds"] = round(time.time() - t0, 1)
    (EXP / "results" / "ridge_scale_check.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
