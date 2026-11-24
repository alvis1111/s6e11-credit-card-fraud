"""Subgroup diagnostics for the two arm outputs (positives split by the 8-flag mask)."""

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
FLAGS = ["cvv_retry_count", "prior_disputes", "is_new_merchant", "is_foreign_transaction",
         "used_vpn", "ip_country_mismatch", "billing_shipping_mismatch",
         "is_ai_generated_scam_attempt"]


def L(x):
    return logit(np.clip((rankdata(x) - 0.5) / len(x), 1e-7, 1 - 1e-7))


def main_oof(df, folds):
    ids = df["id"].to_numpy()
    exp = ROOT / "experiments"
    p = exp / "2026-11-18_realmlp_v5_v28_transfer/data"
    v5 = pd.read_csv(p / "v5/oof_preds.csv")
    v28 = pd.read_csv(p / "v28/oof_preds.csv")
    k1 = np.load(exp / "2026-11-17_cv_replay_audit/results/K1_O.npy", allow_pickle=False)
    old = L(k1) + 0.15 * (L(v5.is_fraud.to_numpy()) - L(v28.is_fraud.to_numpy()))
    wall = pd.read_csv(exp / "2026-11-22_davut_wall_stack_blend/data/davut_wall/oof_wall_stack.csv",
                       usecols=["id", "fold", "stack_all"])
    assert np.array_equal(wall.id.to_numpy(), ids) and np.array_equal(wall.fold.to_numpy(), folds)
    return 0.65 * L(old) + 0.35 * L(wall.stack_all.to_numpy())


def main():
    df = pd.read_csv(ROOT / "data/playground-series-s6e11/train.csv")
    y = df["is_fraud"].to_numpy()
    ids = df["id"].to_numpy()
    clean = df[FLAGS].eq(0).all(axis=1).to_numpy()
    folds = np.empty(len(y), dtype=int)
    for f, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(ids, y)):
        folds[va] = f
    main = main_oof(df, folds)

    out = {}
    for f in (0, 1):
        va = np.where(folds == f)[0]
        c = np.load(EXP / f"results/control_fold{f}.npz")
        t = np.load(EXP / f"results/treatment_fold{f}.npz")
        lm, lc, lt = L(main[va]), L(c["val_logit"]), L(t["val_logit"])
        s = lm + 0.10 * (lt - lc)
        yv, cv = y[va], clean[va]
        groups = {
            "all": np.ones(len(va), bool),
            "clean_fraud_vs_all_normal": (yv == 0) | ((yv == 1) & cv),
            "flagged_fraud_vs_all_normal": (yv == 0) | ((yv == 1) & ~cv),
        }
        out[f] = {}
        for g, m in groups.items():
            a = float(roc_auc_score(yv[m], lm[m]))
            b = float(roc_auc_score(yv[m], s[m]))
            out[f][g] = {"n_pos": int(yv[m].sum()), "n_neg": int((yv[m] == 0).sum()),
                         "main": a, "blend": b, "delta": b - a}
        print(f"fold {f}: " + "  ".join(
            f"{g} {out[f][g]['delta']:+.3e} (pos {out[f][g]['n_pos']})" for g in groups))
    (EXP / "results/subgroup_eval.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
