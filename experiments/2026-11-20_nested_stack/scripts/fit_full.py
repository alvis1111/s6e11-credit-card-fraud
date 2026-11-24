"""Nested logistic on the full 200-member OOF matrix (2026-11-20).

The equal-weight group compression destroyed too much (0.95176); this is the direct test of the
enlarged pool: one strongly regularised logistic per held-out fold, over all usable members.
Two C values are reported (1e-3, 1e-4) as a sensitivity, not as a search for adoption; both
variants (members only / members + K1) run on the same seed-42 folds.
"""

from __future__ import annotations

import json
import time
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
N = 699960


def L(a):
    a = np.asarray(a, np.float64).ravel()
    return logit(np.clip((rankdata(a) - 0.5) / len(a), 1e-7, 1 - 1e-7)).astype(np.float32)


def main() -> None:
    from fit_two_level import iter_members  # same enumeration as the inventory
    meta = json.loads((EXP / "results" / "members.json").read_text(encoding="utf-8"))
    usable = {m["name"] for m in meta["members"] if m.get("usable") and "dup_of" not in m}
    y = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "train.csv", usecols=["is_fraud"]).is_fraud.to_numpy()
    folds = np.empty(N, dtype=np.int8)
    for f, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(N), y)):
        folds[va] = f

    cols, names = [], []
    t0 = time.time()
    for name, arr, fam in iter_members():
        if name not in usable:
            continue
        cols.append(L(arr)); names.append(name)
        if len(cols) % 50 == 0:
            print(f"loaded {len(cols)} in {time.time()-t0:.0f}s", flush=True)
    X = np.column_stack(cols).astype(np.float32)
    del cols
    print(f"matrix {X.shape} in {time.time()-t0:.0f}s", flush=True)

    prim = np.load(ROOT / "experiments" / "2026-11-19_amount_rarity" / "data" / "kernel_input" / "primary_oof.npy").astype(float)
    k1 = L(np.load(ROOT / "experiments" / "2026-11-17_cv_replay_audit" / "results" / "K1_O.npy"))
    base_pooled = float(roc_auc_score(
        np.concatenate([y[folds == f] for f in range(5)]),
        np.concatenate([(rankdata(prim[folds == f]) - 0.5) / (folds == f).sum() for f in range(5)])))

    out = {"members": len(names), "primary_pooled_foldrank": base_pooled, "variants": []}
    for label, feats in (("members", X), ("members_plus_k1", np.column_stack([X, k1]))):
        for C in (1e-3, 1e-4):
            held, held_y, per = [], [], []
            t1 = time.time()
            for f in range(5):
                tr, va = folds != f, folds == f
                clf = LogisticRegression(C=C, max_iter=2000)
                clf.fit(feats[tr], y[tr])
                p = clf.decision_function(feats[va])
                held.append((rankdata(p) - 0.5) / len(p)); held_y.append(y[va])
                per.append(float(roc_auc_score(y[va], p) - roc_auc_score(y[va], prim[va])))
            pooled = float(roc_auc_score(np.concatenate(held_y), np.concatenate(held)))
            rec = {"name": f"{label}_C{C:g}", "pooled": pooled, "pooled_delta": pooled - base_pooled,
                   "per_fold": per, "folds_better": int(sum(d > 0 for d in per)),
                   "seconds": round(time.time() - t1, 1)}
            rec["passed"] = bool(rec["pooled_delta"] >= 5e-5 and rec["folds_better"] >= 4)
            print(json.dumps(rec), flush=True)
            out["variants"].append(rec)
    out["member_names"] = names
    (EXP / "results" / "full_stack.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
