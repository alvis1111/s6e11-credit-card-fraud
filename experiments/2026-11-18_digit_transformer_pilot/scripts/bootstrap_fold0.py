"""Paired bootstrap of the fold-0 blend delta (exploratory interval, not a significance test).

Resamples fold-0 rows with replacement, recomputes AUC(reference) and AUC(0.9/0.1 blend) on the
same resample, and reports the 5-95% interval of the difference.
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
W = 0.10
N_BOOT = 1000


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
    yy = y[va]
    r, d = ref[va], digit
    blend = (1 - W) * L(r) + W * L(d)

    rng = np.random.default_rng(2026)
    n = len(yy)
    deltas = np.empty(N_BOOT)
    for b in range(N_BOOT):
        idx = rng.integers(0, n, n)
        yb = yy[idx]
        if yb.sum() < 10:
            deltas[b] = np.nan
            continue
        deltas[b] = roc_auc_score(yb, blend[idx]) - roc_auc_score(yb, r[idx])
    ok = deltas[~np.isnan(deltas)]
    out = {"w_digit": W, "n_boot": int(len(ok)), "observed_delta": float(roc_auc_score(yy, blend) - roc_auc_score(yy, r)),
           "mean": float(ok.mean()), "p05": float(np.quantile(ok, 0.05)), "p50": float(np.quantile(ok, 0.50)),
           "p95": float(np.quantile(ok, 0.95)), "share_positive": float((ok > 0).mean())}
    (EXP / "results" / "fold0_bootstrap.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
