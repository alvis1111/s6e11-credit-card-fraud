"""Fixed-weight check of the updated megayak target-first LM (2026-11-20).

L(primary) + 0.10*L(lm), L = global rank-logit, seed-42 folds; gate +5e-5 and 4/5.
Also reports the member's own OOF AUC and its Spearman with the primary.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
W = 0.10


def L(v):
    v = np.asarray(v, np.float64).ravel()
    return logit(np.clip((rankdata(v) - 0.5) / len(v), 1e-7, 1 - 1e-7))


def main() -> None:
    y = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "train.csv", usecols=["is_fraud"]).is_fraud.to_numpy()
    prim = np.load(ROOT / "experiments" / "2026-11-19_amount_rarity" / "data" / "kernel_input" / "primary_oof.npy").astype(float)
    lm = np.load(EXP / "data" / "lm_oof.npy").astype(float)
    assert len(lm) == len(prim) == len(y) == 699960 and np.isfinite(lm).all()
    splits = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))
    blend = L(prim) + W * L(lm)
    per = [float(roc_auc_score(y[va], blend[va]) - roc_auc_score(y[va], prim[va])) for _, va in splits]
    out = {"lm_auc": float(roc_auc_score(y, lm)), "primary_auc": float(roc_auc_score(y, prim)),
           "spearman": float(spearmanr(lm, prim).statistic), "weight": W,
           "pooled_delta": float(roc_auc_score(y, blend) - roc_auc_score(y, prim)),
           "per_fold": per, "folds_better": int(sum(d > 0 for d in per)),
           "gate": {"pooled_line": 5e-5, "folds_required": 4}}
    out["passed"] = bool(out["pooled_delta"] >= 5e-5 and out["folds_better"] >= 4)
    (EXP / "results").mkdir(exist_ok=True)
    (EXP / "results" / "lm_update.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
