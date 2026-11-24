"""RBF extension to folds 2-4 (2026-11-17 review: exploratory follow-up).

The two-fold screen failed (fold 0 -3.9e-6, fold 1 +7.8e-5, pooled +3.7e-5, 1/2 folds), so
this run is recorded as an exploratory extension after a failed screen, not as a pass. The
design is frozen exactly as in run_rbf.py: 24 raw fields, fold-wise standardisation,
Nystroem(256, gamma=1/(19*var(train)), random_state=0), LogisticRegression(C=1, liblinear,
tol=1e-4, max_iter=200), fixed 95/5 rank-logit blend.

Reported for every fold and for the five-fold pool, against BOTH baselines:
  Part 12 (the frozen gate reference) and K1_O (the current CV candidate, rebuilt by
  replay_k1.py and verified there).
Folds 0-1 reuse the predictions saved by run_rbf.py, so they are not refitted.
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
K1 = ROOT / "experiments" / "2026-11-17_cv_replay_audit" / "results" / "K1_O.npy"
CAT = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
WEIGHT, N_COMP, C_REG, BOOT = 0.05, 256, 1.0, 300


def L(v):
    v = np.asarray(v, dtype=np.float64).ravel()
    return logit(np.clip((rankdata(v) - 0.5) / len(v), 1e-7, 1 - 1e-7))


def fit_lr(X, y):
    clf = LogisticRegression(C=C_REG, solver="liblinear", dual=False, tol=1e-4, max_iter=200)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always", ConvergenceWarning)
        clf.fit(X, y)
        return clf, not any(issubclass(w.category, ConvergenceWarning) for w in rec)


def boot_ci(base, blend, y, reps=BOOT, seed=0):
    rng = np.random.default_rng(seed)
    n = len(y)
    d = np.empty(reps)
    for r in range(reps):
        idx = rng.integers(0, n, n)
        d[r] = roc_auc_score(y[idx], blend[idx]) - roc_auc_score(y[idx], base[idx])
    return float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))


def main() -> None:
    t0 = time.time()
    tr = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "train.csv")
    y = tr["is_fraud"].to_numpy(np.int8)
    num_cols = [c for c in tr.columns if c not in CAT + ["id", "is_fraud"]]
    cats = pd.get_dummies(tr[CAT].astype(str), columns=CAT, dtype=np.float32)
    Xnum, Xcat = tr[num_cols].to_numpy(np.float64), cats.to_numpy(np.float32)
    p12 = np.load(P12)
    k1 = np.load(K1)
    assert len(p12) == len(k1) == len(y)
    assert abs(roc_auc_score(y, p12) - 0.9525651344492125) < 1e-12, "Part 12 row order changed"
    assert abs(roc_auc_score(y, k1) - 0.9526642487071364) < 1e-12, "K1_O row order changed"

    splits = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))
    preds, conv = {}, {}
    for f in range(5):
        cached = EXP / "results" / f"rbf_pred_fold{f}.npy"
        if cached.exists():
            preds[f] = np.load(cached)
            conv[f] = "reused"
            print(f"fold {f}: reused cached predictions", flush=True)
            continue
        va = splits[f][1]
        fit = np.setdiff1d(np.arange(len(y)), va)
        t1 = time.time()
        sc = StandardScaler().fit(Xnum[fit])
        Ztr, Zva = sc.transform(Xnum[fit]), sc.transform(Xnum[va])
        nys = Nystroem(gamma=1.0 / (Ztr.shape[1] * Ztr.var()), n_components=N_COMP, random_state=0).fit(Ztr)
        Btr = np.hstack([Ztr.astype(np.float32), Xcat[fit]])
        Bva = np.hstack([Zva.astype(np.float32), Xcat[va]])
        clf, ok = fit_lr(np.hstack([Btr, nys.transform(Ztr).astype(np.float32)]), y[fit])
        preds[f] = clf.predict_proba(np.hstack([Bva, nys.transform(Zva).astype(np.float32)]))[:, 1]
        conv[f] = ok
        np.save(cached, preds[f])
        print(f"fold {f}: fitted in {time.time()-t1:.1f}s converged={ok}", flush=True)

    out = {"design": "frozen RBF extension, folds 0-4, 24 raw fields + 256 Nystroem RBF columns",
           "weight": WEIGHT, "folds": [], "seconds_total": None}
    Lb, Lbl = {"part12": {}, "k1": {}}, {"part12": {}, "k1": {}}
    for f in range(5):
        va = splits[f][1]
        rec = {"fold": f, "converged": conv[f]}
        for tag, base in (("part12", p12), ("k1", k1)):
            lb = L(base[va])
            blend = (1 - WEIGHT) * lb + WEIGHT * L(preds[f])
            Lb[tag][f], Lbl[tag][f] = lb, blend
            rec[f"{tag}_auc"] = float(roc_auc_score(y[va], lb))
            rec[f"{tag}_blend_auc"] = float(roc_auc_score(y[va], blend))
            rec[f"{tag}_delta"] = rec[f"{tag}_blend_auc"] - rec[f"{tag}_auc"]
        rec["own_auc"] = float(roc_auc_score(y[va], preds[f]))
        out["folds"].append(rec)
        print(json.dumps({k: (round(v, 9) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
        (EXP / "results" / "rbf_five_fold.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    summary = {}
    idx2 = np.concatenate([splits[0][1], splits[1][1]])
    y2 = y[idx2]
    yv = np.concatenate([y[splits[f][1]] for f in range(5)])
    for tag in ("part12", "k1"):
        base = np.concatenate([Lb[tag][f] for f in range(5)])
        blend = np.concatenate([Lbl[tag][f] for f in range(5)])
        a_b, a_l = roc_auc_score(yv, base), roc_auc_score(yv, blend)
        lo, hi = boot_ci(base, blend, yv)
        per = [r[f"{tag}_delta"] for r in out["folds"]]
        b2 = np.concatenate([Lb[tag][0], Lb[tag][1]])
        l2 = np.concatenate([Lbl[tag][0], Lbl[tag][1]])
        summary[tag] = {"base_auc": float(a_b), "blend_auc": float(a_l), "delta": float(a_l - a_b),
                        "folds_better": int(sum(d > 0 for d in per)),
                        "per_fold_delta": [float(d) for d in per],
                        "boot95": [lo, hi],
                        "first_two_folds_delta": float(roc_auc_score(y2, l2) - roc_auc_score(y2, b2))}
        summary[tag]["passed"] = bool(summary[tag]["folds_better"] >= 4 and summary[tag]["delta"] >= 5e-5)
    out["summary"] = summary
    out["seconds_total"] = round(time.time() - t0, 1)
    (EXP / "results" / "rbf_five_fold.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("SUMMARY " + json.dumps({k: {kk: (round(vv, 9) if isinstance(vv, float) else vv)
                                       for kk, vv in v.items()} for k, v in summary.items()}), flush=True)


if __name__ == "__main__":
    main()
