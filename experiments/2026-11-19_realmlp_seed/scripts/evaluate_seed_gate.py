"""Evaluate the two-seed-group RealMLP correction (2026-11-19).

  D1 = 0.15 * (L(v5_s42)  - L(v28_s42))     existing correction (the current primary)
  D2 = 0.15 * (L(v5_s2027) - L(v28_s2027))  new seed group
  primary   = L(K1) + D1
  candidate = L(K1) + 0.5 * (D1 + D2)

Gate: pooled OOF >= primary + 5e-5 AND >= 4/5 folds better. Also reported: D2 alone, each new
model's OOF AUC, the correlation between D1 and D2, and per-fold numbers.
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
OLD = ROOT / "experiments" / "2026-11-18_realmlp_v5_v28_transfer" / "data"
K1 = ROOT / "experiments" / "2026-11-17_cv_replay_audit" / "results" / "K1_O.npy"
NEW = EXP / "data"


def L(v):
    v = np.asarray(v, dtype=np.float64).ravel()
    return logit(np.clip((rankdata(v) - 0.5) / len(v), 1e-7, 1 - 1e-7))


def rd(path: Path, ids: np.ndarray) -> np.ndarray:
    d = pd.read_csv(path).set_index("id").loc[ids]
    return d.iloc[:, -1].to_numpy(np.float64)


def main() -> None:
    y = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "train.csv", usecols=["id", "is_fraud"])
    ids, yv = y.id.to_numpy(), y.is_fraud.to_numpy()
    k1 = np.load(K1).astype(np.float64)
    v5o, v28o = rd(OLD / "v5" / "oof_preds.csv", ids), rd(OLD / "v28" / "oof_preds.csv", ids)
    v5n = rd(NEW / "oof_preds_pytabkit_seed2027.csv", ids)
    v28n = rd(NEW / "oof_preds_pytorch_seed2027.csv", ids)
    assert len(k1) == len(v5n) == len(v28n) == len(yv) == 699960

    splits = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(yv)), yv))
    d1 = 0.15 * (L(v5o) - L(v28o))
    d2 = 0.15 * (L(v5n) - L(v28n))
    primary = L(k1) + d1
    cand = L(k1) + 0.5 * (d1 + d2)
    assert abs(roc_auc_score(yv, primary) - 0.9527175532) < 5e-10

    def per_fold(s):
        return [float(roc_auc_score(yv[va], s[va]) - roc_auc_score(yv[va], primary[va])) for _, va in splits]

    out = {
        "new_models": {"v5_seed2027_auc": float(roc_auc_score(yv, v5n)),
                       "v28_seed2027_auc": float(roc_auc_score(yv, v28n)),
                       "v5_seed42_auc": float(roc_auc_score(yv, v5o)),
                       "v28_seed42_auc": float(roc_auc_score(yv, v28o))},
        "corrections": {"corr_d1_d2": float(spearmanr(d1, d2).statistic),
                        "d2_auc_alone": float(roc_auc_score(yv, d2))},
        "primary_auc": float(roc_auc_score(yv, primary)),
        "candidate_auc": float(roc_auc_score(yv, cand)),
        "delta": float(roc_auc_score(yv, cand) - roc_auc_score(yv, primary)),
        "per_fold": per_fold(cand),
        "folds_better": int(sum(d > 0 for d in per_fold(cand))),
    }
    out["passed"] = bool(out["delta"] >= 5e-5 and out["folds_better"] >= 4)
    (EXP / "results").mkdir(exist_ok=True)
    (EXP / "results" / "seed_gate.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
