"""3A-M2: shallow GBDT meta-layer on the family representatives (2026-11-20).

The plan's second meta-learner: max_depth=2, num_leaves=4, strong L2, 8 family columns only.
Same seed-42 nested split as the linear variant; gate +5e-5 and 4/5 vs the primary.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

import lightgbm as lgb

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
N = 699960


def main() -> None:
    import fit_two_level as f2

    meta = json.loads((EXP / "results" / "members.json").read_text(encoding="utf-8"))
    usable = {m["name"] for m in meta["members"] if m.get("usable") and "dup_of" not in m}
    y = pd.read_csv(ROOT / "data/playground-series-s6e11/train.csv", usecols=["is_fraud"]).is_fraud.to_numpy()
    folds = np.empty(N, dtype=np.int8)
    for f, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(N), y)):
        folds[va] = f

    sums, counts = {}, {}
    for name, arr, fam in f2.iter_members():
        if name not in usable:
            continue
        g = f2.group_of(name, fam)
        sums.setdefault(g, np.zeros(N)); sums[g] += f2.L(arr); counts[g] = counts.get(g, 0) + 1
    G = sorted(sums)
    X = np.column_stack([sums[g] / counts[g] for g in G]).astype(np.float32)
    print(json.dumps({g: counts[g] for g in G}), flush=True)

    prim = np.load(ROOT / "experiments/2026-11-19_amount_rarity/data/kernel_input/primary_oof.npy").astype(float)
    base = float(roc_auc_score(np.concatenate([y[folds == f] for f in range(5)]),
                               np.concatenate([(rankdata(prim[folds == f]) - 0.5) / (folds == f).sum() for f in range(5)])))
    params = dict(objective="binary", n_estimators=300, learning_rate=0.03, num_leaves=4, max_depth=2,
                  min_child_samples=500, subsample=0.8, subsample_freq=1, colsample_bytree=1.0,
                  reg_lambda=50.0, n_jobs=8, verbose=-1)
    held, hy, per = [], [], []
    for f in range(5):
        tr, va = folds != f, folds == f
        m = lgb.LGBMClassifier(**params).fit(X[tr], y[tr])
        p = m.predict_proba(X[va])[:, 1]
        held.append((rankdata(p) - 0.5) / len(p)); hy.append(y[va])
        per.append(float(roc_auc_score(y[va], p) - roc_auc_score(y[va], prim[va])))
    pooled = float(roc_auc_score(np.concatenate(hy), np.concatenate(held)))
    out = {"meta": "gbdt_depth2_leaves4_l2_50", "features": G, "pooled": pooled,
           "pooled_delta": pooled - base, "per_fold": per,
           "folds_better": int(sum(d > 0 for d in per))}
    out["passed"] = bool(out["pooled_delta"] >= 5e-5 and out["folds_better"] >= 4)
    (EXP / "results" / "meta_gbdt.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
