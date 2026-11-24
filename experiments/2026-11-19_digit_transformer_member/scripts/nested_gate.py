"""Nested gate for an independent digit-token Transformer member (2026-11-19).

Member: dariushafshar/s6e11-gpu-oof-members :: gx_digit_transformer (OOF 0.944185, seed-42 folds).
The original BhuvanNR arrays (oof_tflm_fable.npy / test_tflm_fable.npy) live in a private kernel
(403), so this is the executable stand-in and every number here is scoped to it.

Protocol (fixed before the run):
  * L(x) = global rank-logit.
  * for each held-out fold f: choose w from the fixed grid below by maximising AUC on the other
    four folds of L(primary) + w*L(digit); score fold f with that w.
  * gate: >= 4/5 folds better than the primary AND pooled (fold-rank then concatenate) >= +5e-5.
  * diagnostics: fixed w = 0.05 and 0.10, correlation, per-fold chosen w.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
GRID = [0.0, 0.0025, 0.005, 0.01, 0.02, 0.04, 0.08, 0.15]


def L(v):
    v = np.asarray(v, dtype=np.float64).ravel()
    return logit(np.clip((rankdata(v) - 0.5) / len(v), 1e-7, 1 - 1e-7))


def fr(v):  # fold-rank fraction
    return (rankdata(v) - 0.5) / len(v)


def main() -> None:
    y = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "train.csv", usecols=["is_fraud"]).is_fraud.to_numpy()
    primary = np.load(EXP.parent / "2026-11-19_amount_rarity" / "data" / "kernel_input" / "primary_oof.npy").astype(np.float64)
    folds = np.load(EXP.parent / "2026-11-19_amount_rarity" / "data" / "kernel_input" / "folds.npy").astype(int)
    digit = np.load(EXP / "data" / "oof_gx_digit_transformer.npy").astype(np.float64)
    assert len(digit) == len(y) == len(primary) == 699960
    assert np.isfinite(digit).all()

    man = pd.read_csv(EXP / "data" / "manifest.csv").set_index("member").loc["gx_digit_transformer"]
    per_fold_digit = [float(roc_auc_score(y[folds == f], digit[folds == f])) for f in range(5)]
    stated = [float(man[f"fold{f}_auc"]) for f in range(5)]
    assert np.allclose(per_fold_digit, stated, atol=1e-9), (per_fold_digit, stated)

    lp, ld = L(primary), L(digit)
    out = {"member": "dariushafshar gx_digit_transformer", "digit_auc": float(roc_auc_score(y, digit)),
           "primary_auc": float(roc_auc_score(y, primary)),
           "spearman_with_primary": float(spearmanr(primary, digit).statistic),
           "per_fold_digit_matches_manifest": True, "grid": GRID, "folds": []}

    held_primary_rank, held_blend_rank, held_y = [], [], []
    for f in range(5):
        tr, va = folds != f, folds == f
        best_w, best_auc = None, -1.0
        for w in GRID:
            a = roc_auc_score(y[tr], (lp + w * ld)[tr])
            if a > best_auc + 1e-12:
                best_w, best_auc = w, a
        auc_p = roc_auc_score(y[va], primary[va])
        auc_b = roc_auc_score(y[va], (lp + best_w * ld)[va])
        rec = {"fold": f, "w_chosen_on_other_folds": best_w, "auc_primary": float(auc_p),
               "auc_blend": float(auc_b), "delta": float(auc_b - auc_p),
               "fixed_w0.05": float(roc_auc_score(y[va], (lp + 0.05 * ld)[va]) - auc_p),
               "fixed_w0.10": float(roc_auc_score(y[va], (lp + 0.10 * ld)[va]) - auc_p)}
        print(json.dumps(rec), flush=True)
        out["folds"].append(rec)
        held_primary_rank.append(fr(primary[va])); held_blend_rank.append(fr((lp + best_w * ld)[va])); held_y.append(y[va])

    yv = np.concatenate(held_y)
    pooled_p = roc_auc_score(yv, np.concatenate(held_primary_rank))
    pooled_b = roc_auc_score(yv, np.concatenate(held_blend_rank))
    deltas = [r["delta"] for r in out["folds"]]
    out.update({"pooled_primary": float(pooled_p), "pooled_blend": float(pooled_b),
                "pooled_delta": float(pooled_b - pooled_p),
                "folds_better": int(sum(d > 0 for d in deltas)),
                "mean_fold_delta": float(np.mean(deltas)),
                "gate": {"folds_required": 4, "pooled_line": 5e-5}})
    out["passed"] = bool(out["folds_better"] >= 4 and out["pooled_delta"] >= 5e-5)
    (EXP / "results").mkdir(exist_ok=True)
    (EXP / "results" / "nested_gate.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("pooled_primary", "pooled_blend", "pooled_delta", "folds_better", "passed")}, indent=2))


if __name__ == "__main__":
    main()
