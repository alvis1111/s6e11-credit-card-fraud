"""Rebuild the 84-member pool the 2026-11-14 review reports, and check its numbers.

Pool = 70-member OOF bank + megayak LM + every q17-bundle stream whose name is not
already in that set. The review excludes three name duplicates (gb_bag5,
gbn_bag5_w512, megayak LM) and additionally checks for identical transformed columns;
this script does both, then runs the same meta-level cross-validation as the review:

  for each of the five seed-42 folds: fit logistic regression on the other four folds'
  OOF rows, predict the held-out fold; report pooled AUC and per-fold.

Two pools are compared under identical settings (C=1e-2, tol=1e-6):
  71  = bank + megayak LM            (the baseline used in earlier experiments)
  84  = 71 + the de-duplicated bundle streams

Plus the pre-fixed 90% Part 12 + 10% pool blend. Nothing here is a submission: all
numbers are meta-level OOF, and the upstream member OOFs are themselves stacked-OOF,
so this is exploratory screening rather than fully nested validation.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parent.parent
BANK = ROOT / "experiments" / "2026-11-13_fusion_layer_ablation" / "data"
BUNDLE = EXP / "data" / "bundle" / "rank1_q17_streams.npz"
C, TOL, WEIGHT = 1e-2, 1e-6, 0.10


def L(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).ravel()
    return logit((rankdata(v) - 0.5) / len(v))


def meta_cv(X, y, folds):
    pred = np.zeros(len(y))
    per_fold = []
    for k, va in enumerate(folds):
        tr = np.setdiff1d(np.arange(len(y)), va)
        clf = LogisticRegression(C=C, tol=TOL, max_iter=5000, solver="lbfgs")
        clf.fit(X[tr], y[tr])
        pred[va] = clf.decision_function(X[va])
        per_fold.append(float(roc_auc_score(y[va], pred[va])))
    return pred, per_fold


def main() -> None:
    (EXP / "results").mkdir(exist_ok=True)
    y = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "train.csv", usecols=["is_fraud"])["is_fraud"].to_numpy(np.int8)
    folds = [v for _, v in StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y)]

    man = pd.read_csv(BANK / "manifest.csv")
    bank_names = man["name"].tolist()
    cols, names = [], []
    for n in bank_names:
        cols.append(L(np.load(BANK / f"oof_{n}.npy").ravel()))
        names.append(f"b:{n}")
    mega = np.load(ROOT / "experiments" / "2026-11-11_lm_ladder_095346" / "data" / "mega" / "lm_oof.npy").ravel()
    cols.append(L(mega))
    names.append("megayak_lm")
    n71 = len(cols)

    z = np.load(BUNDLE, allow_pickle=False)
    streams = [str(s) for s in z["stream_names"]]
    added, dropped = [], []
    for s in streams:
        key = f"oof_{s}"
        if key not in z.files:
            dropped.append((s, "missing oof array"))
            continue
        if s in bank_names or s in ("megayak_5f_lm", "megayak_lm"):
            dropped.append((s, "name duplicate with bank/megayak"))
            continue
        arr = z[key].ravel()
        if arr.shape != (len(y),) or not np.isfinite(arr).all():
            dropped.append((s, "bad shape or non-finite"))
            continue
        col = L(arr)
        # identical transformed column check
        dup = next((names[i] for i, c in enumerate(cols) if np.array_equal(c, col)), None)
        if dup:
            dropped.append((s, f"identical column to {dup}"))
            continue
        cols.append(col)
        names.append(f"s:{s}")
        added.append(s)

    X = np.column_stack(cols).astype(np.float32)
    print(f"pool: {len(names)} members ({n71} baseline + {len(added)} bundle streams)")
    print("added:", added)
    print("dropped:", dropped)

    p71, f71 = meta_cv(X[:, :n71], y, folds)
    p84, f84 = meta_cv(X, y, folds)

    p12 = np.load(ROOT / "experiments" / "2026-11-11_part12_wide_lm" / "data" / "wide_lm_stack_nested.npy")
    base12 = float(roc_auc_score(y, p12))
    base12_folds = [float(roc_auc_score(y[v], p12[v])) for v in folds]

    au71, au84 = float(roc_auc_score(y, p71)), float(roc_auc_score(y, p84))
    blend = (1 - WEIGHT) * L(p12) + WEIGHT * L(p84)
    blend_auc = float(roc_auc_score(y, blend))
    blend_folds = [float(roc_auc_score(y[v], blend[v])) - b for v, b in zip(folds, base12_folds)]

    out = {
        "pool": {"n_members": len(names), "n_baseline": n71, "added": added, "dropped": dropped},
        "settings": {"C": C, "tol": TOL, "blend_weight": WEIGHT},
        "meta_oof": {
            "pool71": {"auc": au71, "per_fold": f71},
            "pool84": {"auc": au84, "per_fold": f84},
            "delta_84_vs_71": au84 - au71,
            "folds_84_better_than_71": int(sum(a > b for a, b in zip(f84, f71))),
        },
        "part12": {"auc": base12, "per_fold": base12_folds},
        "pool84_vs_part12": {"delta": au84 - base12,
                             "folds_better": int(sum(a > b for a, b in zip(f84, base12_folds)))},
        "blend_90_10": {"auc": blend_auc, "delta_vs_part12": blend_auc - base12,
                        "per_fold_delta": blend_folds,
                        "folds_better": int(sum(d > 0 for d in blend_folds))},
        "limits": [
            "meta-level OOF over public member predictions; not a fully nested validation",
            "the 0.95388 submission has no matching OOF, so none of this transfers to it",
        ],
    }
    (EXP / "results" / "pool84.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"pool71 {au71:.9f} | pool84 {au84:.9f} (delta {au84 - au71:+.9f}, folds better "
          f"{out['meta_oof']['folds_84_better_than_71']}/5)")
    print(f"part12 {base12:.9f} | pool84 {au84 - base12:+.9f} | 90/10 blend {blend_auc - base12:+.9f} "
          f"(folds {out['blend_90_10']['folds_better']}/5)")


if __name__ == "__main__":
    main()
