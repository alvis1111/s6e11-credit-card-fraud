"""Offset-residual test over the 200-member pool (2026-11-20).

z = L(primary) + w'X, objective = sum BCE + lambda*||w||^2 (sum form, so lambda=1e3 is roughly
sklearn C=5e-4). L(primary) is a fixed offset and is never penalised, so lambda -> inf degenerates
to the primary. lambda in {1e3, 1e4, 1e5} chosen inside each outer training set by 4 inner folds;
the held-out fold never influences the choice.
Gate: +5e-5 pooled and >= 4/5 folds vs the primary.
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
LAMS = (1e3, 1e4, 1e5)


def fit(X, y, lam, maxiter=40):
    w0 = np.zeros(X.shape[1])

    def fg(w):
        z = X @ w
        p = 1.0 / (1.0 + np.exp(-z))
        loss = np.logaddexp(0, z) - y * z
        grad = X.T @ (p - y)
        return float(loss.sum() + lam * (w @ w)), grad + 2 * lam * w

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

    prim = np.load(ROOT / "experiments/2026-11-19_amount_rarity/data/kernel_input/primary_oof.npy").astype(float)
    off = f2.L(prim).astype(np.float32)  # L(primary): same rank-logit scale as the member columns

    held, hy, per, chosen, wnorms = [], [], [], [], []
    for f in range(5):
        tr_mask = folds != f
        ytr = y[tr_mask].astype(np.float32)
        Xtr, otr = X[tr_mask], off[tr_mask]
        inner = list(StratifiedKFold(4, shuffle=True, random_state=7).split(np.zeros(tr_mask.sum()), ytr))
        best = None
        for lam in LAMS:
            preds, ys = [], []
            for itr, iva in inner:
                w = fit(Xtr[itr], ytr[itr], lam)
                preds.append(otr[iva] + Xtr[iva] @ w); ys.append(ytr[iva])
            auc = roc_auc_score(np.concatenate(ys), np.concatenate(preds))
            if best is None or auc > best[1]:
                best = (lam, auc)
        lam = best[0]
        w = fit(Xtr, ytr, lam)
        z = off[folds == f] + X[folds == f] @ w
        held.append((rankdata(z) - 0.5) / len(z)); hy.append(y[folds == f])
        per.append(float(roc_auc_score(y[folds == f], z) - roc_auc_score(y[folds == f], prim[folds == f])))
        chosen.append(lam); wnorms.append(float(np.linalg.norm(w)))
        print(json.dumps({"fold": f, "lambda": lam, "inner_auc": best[1], "wnorm": wnorms[-1],
                          "fold_delta": per[-1]}), flush=True)

    base = float(roc_auc_score(np.concatenate([y[folds == f] for f in range(5)]),
                               np.concatenate([(rankdata(prim[folds == f]) - 0.5) / (folds == f).sum() for f in range(5)])))
    pooled = float(roc_auc_score(np.concatenate(hy), np.concatenate(held)))
    out = {"members": len(names), "lambdas": LAMS, "chosen_lambda_per_fold": chosen,
           "weight_norm_per_fold": wnorms, "primary_pooled_foldrank": base, "pooled": pooled,
           "pooled_delta": pooled - base, "per_fold": per,
           "folds_better": int(sum(d > 0 for d in per))}
    out["passed"] = bool(out["pooled_delta"] >= 5e-5 and out["folds_better"] >= 4)
    (EXP / "results").mkdir(exist_ok=True)
    (EXP / "results" / "offset_residual.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("pooled", "pooled_delta", "per_fold", "folds_better", "passed")}, indent=2))


if __name__ == "__main__":
    main()
