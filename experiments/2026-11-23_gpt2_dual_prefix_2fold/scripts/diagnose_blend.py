"""Diagnostic only: how does the treat-control residual interact with the main pick on fold 0?"""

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


def L(x):
    return logit(np.clip((rankdata(x) - 0.5) / len(x), 1e-7, 1 - 1e-7))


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
    assert np.array_equal(wall.id.to_numpy(), ids)
    return 0.65 * L(old) + 0.35 * L(wall.stack_all.to_numpy())


def main():
    df = pd.read_csv(ROOT / "data/playground-series-s6e11/train.csv")
    y = df["is_fraud"].to_numpy()
    ids = df["id"].to_numpy()
    folds = np.empty(len(y), dtype=int)
    for f, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(ids, y)):
        folds[va] = f
    main_score = main_oof(df, folds)
    va = np.where(folds == 0)[0]
    prior = float(y[folds != 0].mean())
    c = np.load(EXP / "results/control_oof_0.npy")
    t = np.load(EXP / "results/treatment_oof_0.npy")
    lc, lt = L(bayes(c, prior)), L(bayes(t, prior))
    lm = L(main_score[va])
    base = float(roc_auc_score(y[va], lm))
    res = {"base": base, "alphas": {}, "aucs": {}}
    for a in (0.02, 0.05, 0.10, 0.20, 0.35):
        s = lm + a * (lt - lc)
        res["alphas"][a] = float(roc_auc_score(y[va], s)) - base
    res["aucs"] = {
        "treatment_alone": float(roc_auc_score(y[va], lt)),
        "control_alone": float(roc_auc_score(y[va], lc)),
        "residual_alone": float(roc_auc_score(y[va], lt - lc)),
    }
    res["spearman"] = {
        "treat_vs_main": float(spearmanr(lt, lm).statistic),
        "residual_vs_main": float(spearmanr(lt - lc, lm).statistic),
        "treat_vs_control": float(spearmanr(lt, lc).statistic),
    }
    res["residual"] = {"mean": float((lt - lc).mean()), "sd": float((lt - lc).std()),
                       "mean_pos": float((lt - lc)[y[va] == 1].mean()),
                       "mean_neg": float((lt - lc)[y[va] == 0].mean())}
    (EXP / "results/diagnostic.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
