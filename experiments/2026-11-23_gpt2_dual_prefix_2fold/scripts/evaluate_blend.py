"""Evaluate the two LM arms against the main pick, per fold.

Reads results/{arm}_oof_{fold}.npy (K orders x 2 labels), applies the same bayes() as training,
then the pre-registered blend: s = L(main) + 0.10 * (L(treat) - L(control)).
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


def percentile(x):
    return (rankdata(x) - 0.5) / len(x)


def L(x):
    return logit(np.clip(percentile(x), 1e-7, 1 - 1e-7))


def bayes(ll, prior):
    t = np.logaddexp.reduce(ll[:, :, 1].astype(np.float64), axis=1)
    f = np.logaddexp.reduce(ll[:, :, 0].astype(np.float64), axis=1)
    return t - f + np.log(prior / (1 - prior))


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
    folds = np.empty(len(y), dtype=int)
    for f, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(ids, y)):
        folds[va] = f
    main_score = main_oof(df, folds)
    assert abs(roc_auc_score(y, main_score) - MAIN_AUC) < 1e-9
    out = {"main_oof_auc": float(roc_auc_score(y, main_score)), "folds": {}}
    have = [f for f in (0, 1)
            if (EXP / f"results/control_oof_{f}.npy").exists()
            and (EXP / f"results/treatment_oof_{f}.npy").exists()]
    if not have:
        raise SystemExit("no fold OOF arrays found")
    out["folds_evaluated"] = have
    for f in have:
        va = np.where(folds == f)[0]
        c = np.load(EXP / f"results/control_oof_{f}.npy")
        t = np.load(EXP / f"results/treatment_oof_{f}.npy")
        prior = float(y[folds != f].mean())
        sc, st = bayes(c, prior), bayes(t, prior)
        lc, lt, lm = L(sc), L(st), L(main_score[va])
        base = float(roc_auc_score(y[va], lm))
        s1 = lm + 0.10 * (lt - lc)
        s2 = 0.9 * lm + 0.1 * lt
        out["folds"][f] = {
            "main": base, "control": float(roc_auc_score(y[va], lc)),
            "treatment": float(roc_auc_score(y[va], lt)),
            "treat_minus_control": float(roc_auc_score(y[va], lt) - roc_auc_score(y[va], lc)),
            "primary_delta": float(roc_auc_score(y[va], s1)) - base,
            "secondary_delta": float(roc_auc_score(y[va], s2)) - base,
        }
        print(f"fold {f}: main {base:.9f} control {out['folds'][f]['control']:.9f} "
              f"treat {out['folds'][f]['treatment']:.9f} "
              f"(t-c {out['folds'][f]['treat_minus_control']:+.2e}) "
              f"primary {out['folds'][f]['primary_delta']:+.3e} "
              f"secondary {out['folds'][f]['secondary_delta']:+.3e}")
    out["gate"] = {
        "folds_evaluated": have,
        "all_evaluated_beat_control": all(out["folds"][f]["treat_minus_control"] > 0 for f in have),
        "all_evaluated_primary_ge_5e-5": all(out["folds"][f]["primary_delta"] >= 5e-5 for f in have),
    }
    out["gate"]["passed"] = (len(have) == 2 and out["gate"]["all_evaluated_beat_control"]
                             and out["gate"]["all_evaluated_primary_ge_5e-5"])
    (EXP / "results/blend_eval.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("gate:", out["gate"])


if __name__ == "__main__":
    main()
