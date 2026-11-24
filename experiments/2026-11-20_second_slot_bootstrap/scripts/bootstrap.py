"""Second-slot bootstrap: what does a private-set-sized evaluation say about the backup (2026-11-20)?

Kaggle counts the better of the two selected submissions, so the backup is insurance. For each
candidate we resample 240,000 OOF rows with replacement 400 times (the private set is ~240k rows),
and report:
    P(candidate > primary), mean gain of max(primary, candidate) over primary alone,
    mean and sd of the paired AUC difference.
Vectors: primary, K1, Part 12 (wide_lm_stack), step E. Only read-only analysis; no submission.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
N = 699960
B = 400
M = 240000


def main() -> None:
    y = pd.read_csv(ROOT / "data/playground-series-s6e11/train.csv", usecols=["is_fraud"]).is_fraud.to_numpy()
    paths = {
        "primary": ROOT / "experiments/2026-11-19_amount_rarity/data/kernel_input/primary_oof.npy",
        "k1": ROOT / "experiments/2026-11-17_cv_replay_audit/results/K1_O.npy",
        "part12": ROOT / "experiments/2026-11-11_part12_wide_lm/data/wide_lm_stack_nested.npy",
        "step_e": ROOT / "experiments/2026-11-18_step_e_oof/results/step_e_oof.npy",
    }
    v = {k: np.load(p).astype(np.float64).ravel() for k, p in paths.items()}
    for k, a in v.items():
        assert a.size == N and np.isfinite(a).all(), k
    prim = v["primary"]
    out = {"n": N, "bootstrap": B, "resample": M, "seed": 42,
           "candidates": {}, "primary_auc": float(roc_auc_score(y, prim))}
    for k, a in v.items():
        out["candidates"][k] = {"auc": float(roc_auc_score(y, a)),
                                "spearman_primary": float(spearmanr(a, prim).statistic)}

    rng = np.random.default_rng(42)
    idx = rng.integers(0, N, size=(B, M))
    t0 = time.time()
    base = np.array([roc_auc_score(y[i], prim[i]) for i in idx])
    out["primary_bootstrap_mean"] = float(base.mean()); out["primary_bootstrap_sd"] = float(base.std())
    for k in ("k1", "part12", "step_e"):
        a = v[k]
        aucs = np.array([roc_auc_score(y[i], a[i]) for i in idx])
        diff = aucs - base
        gain = np.maximum(aucs, base) - base
        out["candidates"][k].update({
            "p_beats_primary": float((diff > 0).mean()),
            "mean_diff": float(diff.mean()), "sd_diff": float(diff.std()),
            "mean_max_gain": float(gain.mean()),
            "p95_max_gain": float(np.quantile(gain, 0.95)),
        })
        print(k, json.dumps({kk: out["candidates"][k][kk] for kk in
                             ("p_beats_primary", "mean_diff", "sd_diff", "mean_max_gain")}), flush=True)
    out["seconds"] = round(time.time() - t0, 1)
    (EXP / "results").mkdir(exist_ok=True)
    (EXP / "results" / "bootstrap.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
