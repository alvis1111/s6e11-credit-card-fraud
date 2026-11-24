"""Two-fold gate for the TabR retrieval screen (2026-11-20).

Pre-registered before the Kaggle run finished:
  * per fold: AUC(on) > AUC(off) on the held-out rows;
  * per fold: AUC(primary + 0.10 * L(model_on)) > AUC(primary), L = rank-logit, weight fixed at 0.10;
  * both conditions must hold on both folds to extend to five folds.
Also reported: the same blend for the off variant, correlation with the primary, and all AUCs.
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
PRED = EXP / "data" / "kernel_out"
W = 0.10


def L(v):
    v = np.asarray(v, np.float64).ravel()
    return logit(np.clip((rankdata(v) - 0.5) / len(v), 1e-7, 1 - 1e-7))


def main() -> None:
    y = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "train.csv", usecols=["is_fraud"]).is_fraud.to_numpy()
    primary = np.load(ROOT / "experiments" / "2026-11-19_amount_rarity" / "data" / "kernel_input" / "primary_oof.npy").astype(np.float64)
    out = {"weight": W, "folds": {}}
    for f in (0, 1):
        on = np.load(PRED / f"pred_f{f}_on.npz")
        off = np.load(PRED / f"pred_f{f}_off.npz")
        va = on["val_idx"]
        assert np.array_equal(va, off["val_idx"])
        yv, pv = y[va], primary[va]
        a_on, a_off = float(roc_auc_score(yv, on["pred"])), float(roc_auc_score(yv, off["pred"]))
        lp = L(pv)
        b_on = L(pv) + W * L(on["pred"])
        b_off = L(pv) + W * L(off["pred"])
        rec = {"fold": f, "rows": int(len(va)),
               "auc_primary": float(roc_auc_score(yv, pv)), "auc_on": a_on, "auc_off": a_off,
               "on_minus_off": a_on - a_off,
               "blend_on": float(roc_auc_score(yv, b_on)), "blend_on_delta": float(roc_auc_score(yv, b_on) - roc_auc_score(yv, pv)),
               "blend_off_delta": float(roc_auc_score(yv, b_off) - roc_auc_score(yv, pv)),
               "spearman_primary_on": float(spearmanr(pv, on["pred"]).statistic)}
        rec["pass_on_beats_off"] = bool(rec["on_minus_off"] > 0)
        rec["pass_blend_up"] = bool(rec["blend_on_delta"] > 0)
        print(json.dumps(rec), flush=True)
        out["folds"][str(f)] = rec
    out["passed"] = bool(all(r["pass_on_beats_off"] and r["pass_blend_up"] for r in out["folds"].values()))
    (EXP / "results").mkdir(exist_ok=True)
    (EXP / "results" / "two_fold_gate.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({"passed": out["passed"]}, indent=2))


if __name__ == "__main__":
    main()
