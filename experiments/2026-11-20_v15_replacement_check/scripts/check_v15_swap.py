"""Single-point check: RealMLP v15 in place of v5 in the primary recipe (2026-11-20).

Recipe fixed, coefficient fixed at 0.15 (no search):
    primary  = L(K1) + 0.15 * (L(v5)  - L(v28))
    v15 swap = L(K1) + 0.15 * (L(v15) - L(v28))
v15 is yekenot's PyTabKit OOF downloaded on 2026-11-19 (AUC 0.950314, SHA pinned in
experiments/2026-11-18_step_e_oof/data/inputs.json). Gate: +5e-5 pooled and >= 4/5 folds.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
OLD = ROOT / "experiments" / "2026-11-18_realmlp_v5_v28_transfer" / "data"
V15 = ROOT / "experiments" / "2026-11-18_step_e_oof" / "data" / "rmlp_pytabkit" / "oof_preds.csv"
K1 = ROOT / "experiments" / "2026-11-17_cv_replay_audit" / "results" / "K1_O.npy"


def L(v):
    v = np.asarray(v, np.float64).ravel()
    return logit(np.clip((rankdata(v) - 0.5) / len(v), 1e-7, 1 - 1e-7))


def main() -> None:
    y = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "train.csv", usecols=["id", "is_fraud"])
    ids, yv = y.id.to_numpy(), y.is_fraud.to_numpy()
    def rd(p): return pd.read_csv(p).set_index("id").loc[ids].iloc[:, -1].to_numpy(np.float64)
    k1 = np.load(K1).astype(np.float64)
    v5, v28, v15 = rd(OLD / "v5" / "oof_preds.csv"), rd(OLD / "v28" / "oof_preds.csv"), rd(V15)
    splits = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(yv)), yv))
    base = L(k1) + 0.15 * (L(v5) - L(v28))
    swap = L(k1) + 0.15 * (L(v15) - L(v28))
    assert abs(roc_auc_score(yv, base) - 0.9527175532) < 5e-10
    per = [float(roc_auc_score(yv[va], swap[va]) - roc_auc_score(yv[va], base[va])) for _, va in splits]
    out = {"models": {"v5": float(roc_auc_score(yv, v5)), "v15": float(roc_auc_score(yv, v15)),
                      "v28": float(roc_auc_score(yv, v28))},
           "primary_auc": float(roc_auc_score(yv, base)), "swap_auc": float(roc_auc_score(yv, swap)),
           "delta": float(roc_auc_score(yv, swap) - roc_auc_score(yv, base)),
           "per_fold": per, "folds_better": int(sum(d > 0 for d in per)),
           "gate": {"pooled_line": 5e-5, "folds_required": 4}}
    out["passed"] = bool(out["delta"] >= 5e-5 and out["folds_better"] >= 4)
    (EXP / "results").mkdir(exist_ok=True, parents=True)
    (EXP / "results" / "v15_swap.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
