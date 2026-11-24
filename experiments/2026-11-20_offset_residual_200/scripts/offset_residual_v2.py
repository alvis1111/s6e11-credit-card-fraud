"""Offset-residual test over the 200-member pool, v2 (2026-11-20).

v1 (offset_residual.py, abandoned) used L(primary) as the offset and a sum-form penalty; both
were wrong: primary_oof.npy is already a logit-scale score (range +-14.3, mean 0), not a
probability, and a sum-form penalty changes effective strength between the 315k-row inner fits
and the 420k-row refit, which made fold 0/1 lose 5e-4 while the inner folds looked neutral.

v2: offset = primary as stored (logit scale); X standardised on the training rows of each outer
fold; objective = mean BCE + (lambda/2)||w||^2; lambda in {1e-3, 1e-2, 1e-1} chosen by 4 inner
folds. lambda -> inf degenerates to the primary. Gate: +5e-5 pooled and >= 4/5 folds.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
N = 699960
LAMS = (1e-3, 1e-2, 1e-1)


def fit(Xs, y, off, lam, maxiter=80):
    """Xs standardised; off is the fixed logit offset; returns w."""
    n = len(y)
    w0 = np.zeros(Xs.shape[1])

    def fg(w):
        z = off + Xs @ w
        p = 1.0 / (1.0 + np.exp(-z))
        loss = (np.logaddexp(0, z) - y * z).mean() + 0.5 * lam * (w @ w)
        grad = Xs.T @ (p - y) / n + lam * w
        return float(loss), grad

    r = minimize(fg, w0, jac=True, method="L-BFGS-B", options={"maxiter": maxiter})
    return r.x


def main() -> None:
    sys.path.insert(0, str(ROOT / "experiments" / "2026-11-20_nested_stack" / "scripts"))
    import fit_two_level as f2

    meta = json.loads((ROOT / "experiments/2026-11-20_nested_stack/results/members.json").read_text(encoding="utf-8"))
    usable = {m["name"] for m in meta["members"] if m.get("usable") and "dup_of" not in m}
    y = pd.read_csv(ROOT / "data/playground-series-s6e11/train.csv", usecols=["is_fraud"]).is_fraud.to_numpy()
    folds = np.empty(N, dtype=np.int8)
    for f, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(N), y)):
        folds[va] = f

    cols, names = [], []
    t0 = time.time()
    for name, arr, fam in f2.iter_members():
        if name in usable:
            cols.append(f2.L(arr)); names.append(name)
    X = np.column_stack(cols).astype(np.float32)
    print(f"matrix {X.shape} in {time.time()-t0:.0f}s", flush=True)

    prim = np.load(ROOT / "experiments/2026-11-19_amount_rarity/data/kernel_input/primary_oof.npy").astype(np.float64)
    print(f"offset range {prim.min():.3f}..{prim.max():.3f}", flush=True)

    held, hy, per, chosen, wnorms, offsets_auc = [], [], [], [], [], []
    for f in range(5):
        tr_mask = folds != f
        Xtr_raw, Xva_raw = X[tr_mask], X[folds == f]
        mu, sd = Xtr_raw.mean(0), Xtr_raw.std(0) + 1e-9
        Xtr, Xva = (Xtr_raw - mu) / sd, (Xva_raw - mu) / sd
        ytr, yva = y[tr_mask], y[folds == f]
        otr, ova = prim[tr_mask], prim[folds == f]
        inner = list(StratifiedKFold(4, shuffle=True, random_state=7).split(np.zeros(tr_mask.sum()), ytr))
        best = None
        for lam in LAMS:
            preds, ys = [], []
            for itr, iva in inner:
                w = fit(Xtr[itr], ytr[itr].astype(np.float64), otr[itr], lam)
                preds.append(otr[iva] + Xtr[iva] @ w); ys.append(ytr[iva])
            auc = roc_auc_score(np.concatenate(ys), np.concatenate(preds))
            if best is None or auc > best[1]:
                best = (lam, auc)
        lam = best[0]
        w = fit(Xtr, ytr.astype(np.float64), otr, lam)
        z = ova + Xva @ w
        held.append((rankdata(z) - 0.5) / len(z)); hy.append(yva)
        per.append(float(roc_auc_score(yva, z) - roc_auc_score(yva, ova)))
        chosen.append(lam); wnorms.append(float(np.linalg.norm(w)))
        offsets_auc.append(float(roc_auc_score(yva, ova)))
        print(json.dumps({"fold": f, "lambda": lam, "inner_auc": best[1], "wnorm": wnorms[-1],
                          "offset_auc": offsets_auc[-1], "fold_delta": per[-1]}), flush=True)

    base = float(roc_auc_score(np.concatenate([y[folds == f] for f in range(5)]),
                               np.concatenate([(rankdata(prim[folds == f]) - 0.5) / (folds == f).sum() for f in range(5)])))
    pooled = float(roc_auc_score(np.concatenate(hy), np.concatenate(held)))
    out = {"version": 2, "members": len(names), "lambdas": LAMS, "chosen_lambda_per_fold": chosen,
           "weight_norm_per_fold": wnorms, "offset_auc_per_fold": offsets_auc,
           "primary_pooled_foldrank": base, "pooled": pooled, "pooled_delta": pooled - base,
           "per_fold": per, "folds_better": int(sum(d > 0 for d in per))}
    out["passed"] = bool(out["pooled_delta"] >= 5e-5 and out["folds_better"] >= 4)
    (EXP / "results").mkdir(exist_ok=True)
    (EXP / "results" / "offset_residual_v2.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("pooled", "pooled_delta", "per_fold", "folds_better", "passed")}, indent=2))


if __name__ == "__main__":
    main()
