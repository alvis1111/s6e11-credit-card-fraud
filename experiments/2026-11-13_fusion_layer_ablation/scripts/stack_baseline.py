"""Fusion-layer baseline: an honest outer 5-fold refit over the 70 public OOF members.

Why this exists: the 2026-11-13 review is right that subtracting a member from a final
ranking is only a proxy for removing it from a stack. This script builds the honest
version — fit the stacker on four folds, predict the held-out fold, never touching the
fold being scored — so later ablations can be compared against a refit, not a proxy.

Inputs: goodpjw2008/s6e11-oof-bank (70 members, one frozen seed-42 five-fold split).
Features: rank-logit of each member's OOF column, ranked globally over the 700k rows.
Fixed regularisation points are evaluated (C=1e-2, 1e-3); nothing is tuned on the
scored folds.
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
DATA = EXP / "data"


def L(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).ravel()
    return logit((rankdata(v) - 0.5) / len(v))


def main() -> None:
    (EXP / "results").mkdir(exist_ok=True)
    man = pd.read_csv(DATA / "manifest.csv")
    names = man["name"].tolist()

    y = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "train.csv", usecols=["is_fraud"])["is_fraud"].to_numpy(np.int8)
    ref = np.zeros(len(y), dtype=np.int8)
    for k, (_, v) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y)):
        ref[v] = k

    f = pd.read_csv(DATA / "folds.csv")
    fold_col = [c for c in f.columns if c != "id"][0]
    lib_folds = f[fold_col].to_numpy(np.int8)
    folds_match = bool((lib_folds == ref).all())

    X = np.empty((len(y), len(names)), dtype=np.float32)
    per_member = {}
    for j, n in enumerate(names):
        oof = np.load(DATA / f"oof_{n}.npy").ravel()
        assert len(oof) == len(y), n
        X[:, j] = L(oof)
        per_member[n] = {
            "oof_auc": float(roc_auc_score(y, oof)),
            "manifest_auc": float(man.loc[man.name == n, "oof_auc"].iloc[0]),
            "family": str(man.loc[man.name == n, "family"].iloc[0]),
        }
    auc_gap = max(abs(v["oof_auc"] - v["manifest_auc"]) for v in per_member.values())

    out = {
        "members": len(names),
        "rows": int(len(y)),
        "folds_match_seed42": folds_match,
        "max_abs_member_auc_gap_vs_manifest": auc_gap,
        "results": {},
    }

    split = [(tr, va) for tr, va in StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y)]
    for C in (1e-2, 1e-3):
        t0 = time.time()
        pred = np.zeros(len(y))
        per_fold = []
        for k, (tr, va) in enumerate(split):
            clf = LogisticRegression(C=C, max_iter=2000, solver="lbfgs")
            clf.fit(X[tr], y[tr])
            pred[va] = clf.decision_function(X[va])
            per_fold.append(float(roc_auc_score(y[va], pred[va])))
        out["results"][f"C={C}"] = {
            "pooled_outer_auc": float(roc_auc_score(y, pred)),
            "per_fold": per_fold,
            "seconds": round(time.time() - t0, 1),
        }
        print(f"C={C}: pooled {out['results'][f'C={C}']['pooled_outer_auc']:.9f} folds {np.round(per_fold, 6)} "
              f"({out['results'][f'C={C}']['seconds']}s)")

    # reference point: goodpjw2008's own 201-member stack, on the same rows
    p12 = np.load(ROOT / "experiments" / "2026-11-11_part12_wide_lm" / "data" / "wide_lm_stack_nested.npy")
    out["part12_oof_auc_same_rows"] = float(roc_auc_score(y, p12))

    (EXP / "results" / "stack_baseline.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("members", "folds_match_seed42", "part12_oof_auc_same_rows")}, indent=2))
    print("max |member AUC - manifest| =", round(auc_gap, 9))


if __name__ == "__main__":
    main()
