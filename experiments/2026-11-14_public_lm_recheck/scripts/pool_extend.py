"""Widen the retrainable pool: bank + megayak LM + bundle streams + Alex + golem + Aman.

The 2026-11-14 review showed the 84-member pool closes most of the gap to Part 12
(-1.4e-4) but still does not beat it, and recommended continuing to recover public
members. Every extra source available locally is added here, after the same two
de-duplication rules:

  * name duplicates against the bank / megayak LM are dropped;
  * columns that are identical after the rank-logit transform are dropped.

Then the same meta-level cross-validation runs (C=1e-2, tol=1e-6, seed-42 folds) and
the result is compared against Part 12 and against the fixed 90/10 blend.

All numbers are meta-level OOF over public member predictions: exploratory screening,
not fully nested validation, and nothing here transfers to the 0.95388 submission.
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
EXP = Path(__file__).resolve().parent.parent
BANK = ROOT / "experiments" / "2026-11-13_fusion_layer_ablation" / "data"
BUNDLE = EXP / "data" / "bundle" / "rank1_q17_streams.npz"
ALEX = EXP / "data" / "alex"
GOLEM = ROOT / "experiments" / "2026-11-11_golem_screen" / "data"
AMAN = ROOT / "experiments" / "2026-11-11_part9_oof_audit" / "data" / "aman_vault"
C, TOL, WEIGHT = 1e-2, 1e-6, 0.10


def L(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).ravel()
    return logit((rankdata(v) - 0.5) / len(v))


def meta_cv(X, y, folds):
    pred = np.zeros(len(y))
    per = []
    for va in folds:
        tr = np.setdiff1d(np.arange(len(y)), va)
        clf = LogisticRegression(C=C, tol=TOL, max_iter=5000, solver="lbfgs")
        clf.fit(X[tr], y[tr])
        pred[va] = clf.decision_function(X[va])
        per.append(float(roc_auc_score(y[va], pred[va])))
    return pred, per


def main() -> None:
    (EXP / "results").mkdir(exist_ok=True)
    t0 = time.time()
    y = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "train.csv", usecols=["is_fraud"])["is_fraud"].to_numpy(np.int8)
    folds = [v for _, v in StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y)]

    cols: list[np.ndarray] = []
    names: list[str] = []
    dropped: list[tuple[str, str]] = []

    def add(name: str, arr, check_dup: bool = True) -> bool:
        arr = np.asarray(arr, dtype=np.float64).ravel()
        if arr.shape != (len(y),) or not np.isfinite(arr).all():
            dropped.append((name, "bad shape or non-finite"))
            return False
        col = L(arr)
        if check_dup:
            for i, c in enumerate(cols):
                if np.array_equal(c, col):
                    dropped.append((name, f"identical column to {names[i]}"))
                    return False
        cols.append(col)
        names.append(name)
        return True

    man = pd.read_csv(BANK / "manifest.csv")
    bank_names = man["name"].tolist()
    for n in bank_names:
        add(f"b:{n}", np.load(BANK / f"oof_{n}.npy"))
    n71 = len(cols)
    add("megayak_lm", np.load(ROOT / "experiments" / "2026-11-11_lm_ladder_095346" / "data" / "mega" / "lm_oof.npy"))

    z = np.load(BUNDLE, allow_pickle=False)
    for s in [str(x) for x in z["stream_names"]]:
        key = f"oof_{s}"
        if key not in z.files or s in bank_names or s in ("megayak_5f_lm", "megayak_lm"):
            dropped.append((f"s:{s}", "duplicate or missing"))
            continue
        add(f"s:{s}", z[key])
    n84 = len(cols)

    for p in sorted(ALEX.glob("oof_*.npy")):
        add(f"alex:{p.stem[4:]}", np.load(p))
    for p in sorted(GOLEM.glob("oof_*.npy")):
        add(f"golem:{p.stem[4:]}", np.load(p))
    for p in sorted(AMAN.glob("oof_*.npy")):
        add(f"aman:{p.stem[4:].replace('oof_', '')}", np.load(p))

    X = np.column_stack(cols).astype(np.float32)
    print(f"pool {len(names)} members (baseline71={n71}, bundle84={n84}, dropped {len(dropped)})")
    print("dropped:", dropped)

    p_all, f_all = meta_cv(X, y, folds)
    auc_all = float(roc_auc_score(y, p_all))
    np.save(EXP / "results" / "pool_all_meta_oof.npy", p_all)

    p12 = np.load(ROOT / "experiments" / "2026-11-11_part12_wide_lm" / "data" / "wide_lm_stack_nested.npy")
    base12 = float(roc_auc_score(y, p12))
    base12_folds = [float(roc_auc_score(y[v], p12[v])) for v in folds]
    blend = (1 - WEIGHT) * L(p12) + WEIGHT * L(p_all)
    blend_auc = float(roc_auc_score(y, blend))
    blend_folds = [float(roc_auc_score(y[v], blend[v])) - b for v, b in zip(folds, base12_folds)]

    out = {
        "n_members": len(names), "n_baseline71": n71, "n_bundle84": n84,
        "per_source": {
            "bank": len(bank_names), "bundle_streams": n84 - n71 - 1,
            "alex_added": sum(1 for n in names if n.startswith("alex:")),
            "golem_added": sum(1 for n in names if n.startswith("golem:")),
            "aman_added": sum(1 for n in names if n.startswith("aman:")),
        },
        "dropped": dropped,
        "settings": {"C": C, "tol": TOL, "blend_weight": WEIGHT},
        "meta_oof": {"auc": auc_all, "per_fold": f_all,
                     "vs_part12": auc_all - base12,
                     "folds_better_than_part12": int(sum(a > b for a, b in zip(f_all, base12_folds)))},
        "part12": {"auc": base12, "per_fold": base12_folds},
        "blend_90_10": {"auc": blend_auc, "delta_vs_part12": blend_auc - base12,
                        "per_fold_delta": blend_folds, "folds_better": int(sum(d > 0 for d in blend_folds))},
        "seconds": round(time.time() - t0, 1),
        "limits": [
            "meta-level OOF over public member predictions; not fully nested",
            "test-side arrays were not assembled here",
            "the 0.95388 submission has no matching OOF",
        ],
    }
    (EXP / "results" / "pool_all.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"pool {len(names)}: meta OOF {auc_all:.9f} | part12 {base12:.9f} | delta {auc_all - base12:+.9f} "
          f"| folds better {out['meta_oof']['folds_better_than_part12']}/5")
    print(f"90/10 blend {blend_auc - base12:+.9f}  folds {out['blend_90_10']['folds_better']}/5  "
          f"({out['seconds']}s)")


if __name__ == "__main__":
    main()
