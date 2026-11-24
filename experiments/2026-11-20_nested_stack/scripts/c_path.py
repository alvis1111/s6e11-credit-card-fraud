"""C-path sensitivity for the 200-member nested stack (2026-11-20).

Not a weight search for adoption: it establishes whether the 1.8e-4 gap at C=1e-3 is a
regularisation-strength artefact. Same folds, same matrix, members only.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]


def main() -> None:
    import fit_full
    import fit_two_level

    out = json.loads((EXP / "results" / "full_stack.json").read_text(encoding="utf-8"))
    names = out["member_names"]
    y = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "train.csv", usecols=["is_fraud"]).is_fraud.to_numpy()
    n = len(y)
    folds = np.empty(n, dtype=np.int8)
    for f, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(n), y)):
        folds[va] = f
    cols = []
    keep = set(names)
    for name, arr, fam in fit_two_level.iter_members():
        if name in keep:
            cols.append(fit_full.L(arr))
    X = np.column_stack(cols).astype(np.float32)
    assert X.shape == (n, len(names))
    prim = np.load(ROOT / "experiments" / "2026-11-19_amount_rarity" / "data" / "kernel_input" / "primary_oof.npy").astype(float)
    base = float(roc_auc_score(np.concatenate([y[folds == f] for f in range(5)]),
                               np.concatenate([(rankdata(prim[folds == f]) - 0.5) / (folds == f).sum() for f in range(5)])))
    rows = []
    for C in (3e-3, 1e-2, 3e-2):
        held, hy, per = [], [], []
        for f in range(5):
            tr, va = folds != f, folds == f
            clf = LogisticRegression(C=C, max_iter=2000).fit(X[tr], y[tr])
            p = clf.decision_function(X[va])
            held.append((rankdata(p) - 0.5) / len(p)); hy.append(y[va])
            per.append(float(roc_auc_score(y[va], p) - roc_auc_score(y[va], prim[va])))
        pooled = float(roc_auc_score(np.concatenate(hy), np.concatenate(held)))
        rows.append({"C": C, "pooled": pooled, "pooled_delta": pooled - base, "per_fold": per,
                     "folds_better": int(sum(d > 0 for d in per))})
        print(json.dumps(rows[-1]), flush=True)
    (EXP / "results" / "c_path.json").write_text(json.dumps({"base": base, "rows": rows}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
