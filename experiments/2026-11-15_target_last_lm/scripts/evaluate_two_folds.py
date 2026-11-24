"""Two-fold gate for the target-last LM (pre-registered 2026-11-15).

For each completed fold: does adding the new member at the fixed 10% rank-logit weight
improve the Part 12 OOF on that fold, and does it also lift the pooled two-fold AUC?

  blend(fold) = expit(0.9 * L(part12 on the fold) + 0.1 * L(new on the fold))
  L(x)        = logit((rankdata(x) - 0.5) / n) inside the fold

Gate: both fold deltas > 0 and pooled delta >= +5e-5. Anything else stops the line; it
does not trigger a weight search.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

EXP = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[3]
P12 = ROOT / "experiments" / "2026-11-11_part12_wide_lm" / "data" / "wide_lm_stack_nested.npy"
WEIGHT = 0.10


def L(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).ravel()
    return logit(np.clip((rankdata(v) - 0.5) / len(v), 1e-7, 1 - 1e-7))


def main() -> None:
    y = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "train.csv",
                    usecols=["is_fraud"])["is_fraud"].to_numpy(np.int8)
    ntr = len(y)
    folds = [va for _, va in StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(ntr), y)]
    p12_all = np.load(P12)

    rows, base_aucs, blend_aucs = [], [], []
    pooled_y, pooled_base, pooled_blend = [], [], []
    for f in range(2):
        path = EXP / "results" / f"oof_fold{f}.npy"
        if not path.exists():
            print(f"fold {f}: missing {path.name}, stopping")
            return
        va = folds[f]
        new = np.load(path)
        assert len(new) == len(va), (len(new), len(va))
        base = p12_all[va]
        blend = expit((1 - WEIGHT) * L(base) + WEIGHT * L(new))
        a_base, a_blend = float(roc_auc_score(y[va], base)), float(roc_auc_score(y[va], blend))
        own = float(roc_auc_score(y[va], new))
        rows.append({"fold": f, "new_own_auc": own, "part12_auc": a_base,
                     "blend_auc": a_blend, "delta": a_blend - a_base})
        pools = [pooled_y, pooled_base, pooled_blend]
        for pool, arr in zip(pools, (y[va], L(base), L(blend))):
            pool.append(arr)
        print(f"fold {f}: new {own:.9f} | part12 {a_base:.9f} | 10% blend {a_blend:.9f} "
              f"| delta {a_blend - a_base:+.9f}", flush=True)

    yv = np.concatenate([np.asarray(a) for a in pooled_y])
    pb = np.concatenate([np.asarray(a) for a in pooled_base])
    pl = np.concatenate([np.asarray(a) for a in pooled_blend])
    pooled = {"part12_auc": float(roc_auc_score(yv, pb)), "blend_auc": float(roc_auc_score(yv, pl))}
    pooled["delta"] = pooled["blend_auc"] - pooled["part12_auc"]
    pooled["folds_better"] = int(sum(r["delta"] > 0 for r in rows))
    pooled["passed_gate"] = bool(all(r["delta"] > 0 for r in rows) and pooled["delta"] >= 5e-5)
    out = {"weight": WEIGHT, "per_fold": rows, "pooled": pooled,
           "limit": "two folds only; member and stack OOF reuse is meta-level, not nested"}
    (EXP / "results" / "two_fold_gate.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("POOLED " + json.dumps(pooled), flush=True)


if __name__ == "__main__":
    main()
