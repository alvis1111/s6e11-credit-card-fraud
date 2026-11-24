"""Diagnostics for the seed study: new-seed correction alone, and averaging models before differencing."""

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
K1 = ROOT / "experiments" / "2026-11-17_cv_replay_audit" / "results" / "K1_O.npy"


def L(v):
    v = np.asarray(v, np.float64).ravel()
    return logit(np.clip((rankdata(v) - 0.5) / len(v), 1e-7, 1 - 1e-7))


def main() -> None:
    y = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "train.csv", usecols=["id", "is_fraud"])
    ids, yv = y.id.to_numpy(), y.is_fraud.to_numpy()
    def rd(p): return pd.read_csv(p).set_index("id").loc[ids].iloc[:, -1].to_numpy(np.float64)
    k1 = np.load(K1).astype(np.float64)
    v5o, v28o = rd(OLD / "v5" / "oof_preds.csv"), rd(OLD / "v28" / "oof_preds.csv")
    v5n, v28n = rd(EXP / "data" / "oof_preds_pytabkit_seed2027.csv"), rd(EXP / "data" / "oof_preds_pytorch_seed2027.csv")
    splits = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(yv)), yv))
    base = L(k1) + 0.15 * (L(v5o) - L(v28o))
    d1, d2 = 0.15 * (L(v5o) - L(v28o)), 0.15 * (L(v5n) - L(v28n))
    variants = {"new_seed_only": L(k1) + d2,
                "models_averaged": L(k1) + 0.15 * (0.5 * (L(v5o) + L(v5n)) - 0.5 * (L(v28o) + L(v28n)))}
    out = {"primary": float(roc_auc_score(yv, base))}
    for name, v in variants.items():
        per = [float(roc_auc_score(yv[va], v[va]) - roc_auc_score(yv[va], base[va])) for _, va in splits]
        out[name] = {"auc": float(roc_auc_score(yv, v)), "delta": float(roc_auc_score(yv, v) - out["primary"]),
                     "per_fold": per, "folds_better": int(sum(d > 0 for d in per))}
    out["per_fold_models"] = {
        "v5_seed2027": [float(roc_auc_score(yv[va], v5n[va])) for _, va in splits],
        "v28_seed2027": [float(roc_auc_score(yv[va], v28n[va])) for _, va in splits],
        "v5_seed42": [float(roc_auc_score(yv[va], v5o[va])) for _, va in splits],
        "v28_seed42": [float(roc_auc_score(yv[va], v28o[va])) for _, va in splits]}
    (EXP / "results" / "seed_diagnostics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
