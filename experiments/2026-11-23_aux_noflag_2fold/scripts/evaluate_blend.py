"""Evaluate the two arm outputs against the current main pick.

Primary blend (pre-registered): s = L(main) + 0.10 * (L(treatment) - L(control)), per fold.
Secondary: 0.9*L(main) + 0.1*L(treatment).  Reference: replace control by treatment.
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
MAIN_AUC = 0.9527723622444482


def percentile(x: np.ndarray) -> np.ndarray:
    return (rankdata(x) - 0.5) / len(x)


def L(x: np.ndarray) -> np.ndarray:
    return logit(np.clip(percentile(x), 1e-7, 1 - 1e-7))


def main_oof(df: pd.DataFrame, folds: np.ndarray) -> np.ndarray:
    ids = df["id"].to_numpy()
    exp = ROOT / "experiments"
    p = exp / "2026-11-18_realmlp_v5_v28_transfer/data"
    v5 = pd.read_csv(p / "v5/oof_preds.csv")
    v28 = pd.read_csv(p / "v28/oof_preds.csv")
    assert np.array_equal(v5.id.to_numpy(), ids) and np.array_equal(v28.id.to_numpy(), ids)
    k1 = np.load(exp / "2026-11-17_cv_replay_audit/results/K1_O.npy", allow_pickle=False)
    old = L(k1) + 0.15 * (L(v5.is_fraud.to_numpy()) - L(v28.is_fraud.to_numpy()))
    wall = pd.read_csv(exp / "2026-11-22_davut_wall_stack_blend/data/davut_wall/oof_wall_stack.csv",
                       usecols=["id", "fold", "stack_all"])
    assert np.array_equal(wall.id.to_numpy(), ids) and np.array_equal(wall.fold.to_numpy(), folds)
    return 0.65 * L(old) + 0.35 * L(wall.stack_all.to_numpy())


def main() -> None:
    df = pd.read_csv(ROOT / "data/playground-series-s6e11/train.csv")
    y = df["is_fraud"].to_numpy()
    ids = df["id"].to_numpy()
    folds = np.empty(len(y), dtype=int)
    for f, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(ids, y)):
        folds[va] = f

    main_score = main_oof(df, folds)
    auc_main = float(roc_auc_score(y, main_score))
    assert abs(auc_main - MAIN_AUC) < 1e-9, (auc_main, MAIN_AUC)
    print(f"main OOF reproduced: {auc_main:.10f}")

    out = {"main_oof_auc": auc_main, "folds": {}, "gate": {}}
    for f in (0, 1):
        va = np.where(folds == f)[0]
        yv = y[va]
        c = np.load(EXP / f"results/control_fold{f}.npz")
        t = np.load(EXP / f"results/treatment_fold{f}.npz")
        assert np.array_equal(c["val_idx"], va) and np.array_equal(t["val_idx"], va)
        lc, lt, lm = L(c["val_logit"]), L(t["val_logit"]), L(main_score[va])
        base = float(roc_auc_score(yv, lm))
        auc_c = float(roc_auc_score(yv, lc))
        auc_t = float(roc_auc_score(yv, lt))
        s_primary = lm + 0.10 * (lt - lc)
        s_secondary = 0.9 * lm + 0.1 * lt
        s_replace = lt
        d1 = float(roc_auc_score(yv, s_primary)) - base
        d2 = float(roc_auc_score(yv, s_secondary)) - base
        d3 = float(roc_auc_score(yv, s_replace)) - base
        out["folds"][f] = {
            "n_val": int(len(va)), "n_fraud": int(yv.sum()),
            "main_auc": base, "control_auc": auc_c, "treatment_auc": auc_t,
            "treat_minus_control": auc_t - auc_c,
            "primary_delta": d1, "secondary_delta": d2, "replace_delta": d3,
        }
        print(f"fold {f}: main {base:.9f} control {auc_c:.9f} treat {auc_t:.9f} "
              f"(t-c {auc_t - auc_c:+.2e})  primary {d1:+.3e}  secondary {d2:+.3e}  replace {d3:+.3e}")

    cond1 = all(out["folds"][f]["treat_minus_control"] > 0 for f in (0, 1))
    cond2 = all(out["folds"][f]["primary_delta"] >= 5e-5 for f in (0, 1))
    out["gate"] = {"both_folds_beat_control": cond1, "both_folds_primary_ge_5e-5": cond2,
                   "passed": cond1 and cond2}
    (EXP / "results/blend_eval.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("gate:", out["gate"])


if __name__ == "__main__":
    main()
