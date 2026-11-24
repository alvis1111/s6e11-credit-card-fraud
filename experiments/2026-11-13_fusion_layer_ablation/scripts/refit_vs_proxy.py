"""Does "subtract a member from the final ranking" tell the same story as refitting
without that member? The 2026-11-13 review says no, and that the subtraction we used
on Part 12 was only a proxy. This measures the gap directly on the 70-member public
OOF bank, where a refit is affordable.

For every member m, with the stacker fixed at C=1e-2 and the outer split fixed at
seed 42:

  refit  : fit on four folds without m, predict the held-out fold, pooled AUC vs the
           full 70-member refit;
  proxy  : take the full model's own decision values and subtract that fold's fitted
           coefficient times the member's rank-logit column, pooled AUC diff.

Both are measured on the same scored rows. The comparison of interest is the sign and
the ranking of the two deltas across the 70 members, plus family-level ablations.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata, spearmanr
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


def fit_predict(X, y, split, cols=None):
    cols = np.arange(X.shape[1]) if cols is None else np.asarray(cols)
    pred = np.zeros(len(y))
    coefs = []
    for tr, va in split:
        clf = LogisticRegression(C=C, max_iter=2000, solver="lbfgs")
        clf.fit(X[np.ix_(tr, cols)], y[tr])
        pred[va] = clf.decision_function(X[np.ix_(va, cols)])
        coefs.append(clf.coef_.ravel())
    return pred, cols, coefs


def main() -> None:
    man = pd.read_csv(DATA / "manifest.csv")
    names = man["name"].tolist()
    y = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "train.csv", usecols=["is_fraud"])["is_fraud"].to_numpy(np.int8)
    split = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))

    X = np.empty((len(y), len(names)), dtype=np.float32)
    for j, n in enumerate(names):
        X[:, j] = L(np.load(DATA / f"oof_{n}.npy").ravel())

    t0 = time.time()
    base_pred, cols, coefs = fit_predict(X, y, split)
    base_auc = float(roc_auc_score(y, base_pred))
    print(f"full 70-member refit: {base_auc:.9f}  ({time.time() - t0:.1f}s)")

    # proxy deltas from the full model's own decision values
    proxy = np.zeros(len(names))
    for j in range(len(names)):
        p = np.empty(len(y))
        for k, (_, va) in enumerate(split):
            p[va] = base_pred[va] - coefs[k][j] * X[va, j]
        proxy[j] = roc_auc_score(y, p) - base_auc

    rows = []
    for j, n in enumerate(names):
        kept = [c for c in cols if c != j]
        pred, _, _ = fit_predict(X, y, split, kept)
        rows.append({
            "member": n,
            "family": str(man.loc[man.name == n, "family"].iloc[0]),
            "own_auc": float(man.loc[man.name == n, "oof_auc"].iloc[0]),
            "delta_refit": float(roc_auc_score(y, pred) - base_auc),
            "delta_proxy": float(proxy[j]),
        })
    abl = pd.DataFrame(rows).sort_values("delta_refit")
    abl["same_sign"] = np.sign(abl.delta_refit) == np.sign(abl.delta_proxy)

    out = {
        "coefficient": C,
        "n_members": len(names),
        "full_refit_auc": base_auc,
        "seconds": round(time.time() - t0, 1),
        "sign_agreement": float(abl.same_sign.mean()),
        "spearman_refit_vs_proxy": float(spearmanr(abl.delta_refit, abl.delta_proxy)[0]),
        "members": abl.to_dict(orient="records"),
    }

    # family-level refits
    fams = {}
    for fam, g in man.groupby("family"):
        idx = [names.index(n) for n in g["name"]]
        kept = [c for c in cols if c not in set(idx)]
        pred, _, _ = fit_predict(X, y, split, kept)
        fams[fam] = {"n_members": int(len(idx)), "delta_refit": float(roc_auc_score(y, pred) - base_auc)}
    out["family_ablations"] = fams

    (EXP / "results" / "refit_vs_proxy.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    abl.to_csv(EXP / "results" / "member_ablation.csv", index=False)

    print(f"\nsign agreement refit vs proxy: {out['sign_agreement']:.0%} | "
          f"spearman {out['spearman_refit_vs_proxy']:+.3f}")
    print("\nmembers whose removal helps most (refit):")
    print(abl.head(5)[["member", "family", "delta_refit", "delta_proxy"]].to_string(index=False))
    print("\nmembers whose removal hurts most (refit):")
    print(abl.tail(5)[["member", "family", "delta_refit", "delta_proxy"]].to_string(index=False))
    print("\nfamily ablations (refit):")
    print(json.dumps(fams, indent=1))


if __name__ == "__main__":
    main()
