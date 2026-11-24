"""Exploratory diagnostic (NOT adoption evidence): how the fold-0 blend delta moves with weight.

The pre-registered recipe is 0.9/0.1 and it is the one the gate reads. This sweep exists only to
say whether the failure is "wrong weight" or "wrong direction at every weight"; any positive value
here is selection on the screening fold and cannot license a candidate.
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

EXP = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[3]
SRC = Path(r"C:/Users/GEM07/Documents/Codex/2026-11-01/https-www-kaggle-com-competitions-playground/outputs/evidence_review_2026-11-18")


def L(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).ravel()
    return logit(np.clip((rankdata(v) - 0.5) / len(v), 1e-7, 1 - 1e-7))


def main() -> None:
    y = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "train.csv", usecols=["is_fraud"]).is_fraud.to_numpy()
    k1 = np.load(ROOT / "experiments" / "2026-11-17_cv_replay_audit" / "results" / "K1_O.npy")
    v5 = pd.read_csv(SRC / "v5" / "oof_preds.csv").is_fraud.to_numpy()
    v28 = pd.read_csv(SRC / "v28" / "oof_preds.csv").is_fraud.to_numpy()
    ref = L(k1) + 0.15 * (L(v5) - L(v28))
    _, va = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))[0]
    digit = np.load(EXP / "results" / "fold0_oof.npz")["val_logit"].astype(np.float64)
    assert len(digit) == len(va)
    yy = y[va]
    lr, ld = L(ref[va]), L(digit)
    base = roc_auc_score(yy, lr)
    rows = []
    for w in [0.0, 0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30, 0.50]:
        auc = float(roc_auc_score(yy, (1 - w) * lr + w * ld))
        rows.append({"w_digit": w, "auc": auc, "delta": auc - base})
    out = {"note": "exploratory; selection on the screening fold; not adoption evidence",
           "base_auc_fold0": float(base), "curve": rows,
           "best": max(rows, key=lambda r: r["delta"])}
    (EXP / "results" / "fold0_weight_diagnostic.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
