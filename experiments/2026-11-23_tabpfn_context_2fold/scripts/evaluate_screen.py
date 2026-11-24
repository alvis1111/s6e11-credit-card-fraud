"""Evaluate the TabPFN reference-set arms against the main pick (CPU only).

Pre-registered gate: per fold, treatment beats control AND the fixed 10% blend of the
treatment beats the pick by >= +5e-5.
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


def L(x):
    return logit(np.clip((rankdata(x) - 0.5) / len(x), 1e-7, 1 - 1e-7))


def main_oof(df):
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


def cluster_ranks(score, labels):
    """Per-cluster rank-quantile, so separately fitted cluster models share one scale."""
    out = np.empty(len(score), np.float64)
    for k in np.unique(labels):
        m = labels == k
        out[m] = (rankdata(score[m]) - 0.5) / m.sum()
    return out


def main():
    df = pd.read_csv(ROOT / "data/playground-series-s6e11/train.csv")
    y = df["is_fraud"].to_numpy()
    ids = df["id"].to_numpy()
    folds = np.empty(len(y), dtype=int)
    for f, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(ids, y)):
        folds[va] = f
    main_score = main_oof(df)
    assert abs(roc_auc_score(y, main_score) - MAIN_AUC) < 1e-9

    out = {"main_oof_auc": float(roc_auc_score(y, main_score)), "folds": {}}
    for f in (0, 1):
        z = np.load(EXP / "results" / f"tabpfn_scores_f{f}.npz")
        va = np.where(folds == f)[0]
        yva = y[va]
        assert np.array_equal(z["y"], yva)
        ctrl, treat, cl = z["control"], z["treatment"], z["clusters"]
        base = float(roc_auc_score(yva, main_score[va]))
        lc, lt, lm = L(ctrl), L(treat), L(main_score[va])
        # treatment scores come from 16 separately fitted models: rank inside the cluster first
        tq = cluster_ranks(treat, cl)
        ltq = L(tq)
        rec = {
            "main": base,
            "control_auc": float(roc_auc_score(yva, ctrl)),
            "treatment_auc_raw": float(roc_auc_score(yva, treat)),
            "treatment_auc_cluster_rank": float(roc_auc_score(yva, tq)),
            "blend_control_delta": float(roc_auc_score(yva, lm + 0.10 * (lc - lm))) - base,
            "blend_treatment_raw_delta": float(roc_auc_score(yva, lm + 0.10 * (lt - lm))) - base,
            "blend_treatment_rank_delta": float(roc_auc_score(yva, lm + 0.10 * (ltq - lm))) - base,
            "per_cluster": [],
        }
        for k in np.unique(cl):
            m = cl == k
            if m.sum() < 50 or yva[m].sum() < 5:
                continue
            rec["per_cluster"].append({
                "cluster": int(k), "n": int(m.sum()), "pos": int(yva[m].sum()),
                "control_auc": float(roc_auc_score(yva[m], ctrl[m])),
                "treatment_auc": float(roc_auc_score(yva[m], treat[m])),
            })
        rec["clusters_treatment_better"] = int(sum(c["treatment_auc"] > c["control_auc"] for c in rec["per_cluster"]))
        rec["clusters_total"] = len(rec["per_cluster"])
        out["folds"][f] = rec
        print(f"fold {f}: main {base:.9f} ctrl {rec['control_auc']:.6f} "
              f"treat {rec['treatment_auc_raw']:.6f} (rank {rec['treatment_auc_cluster_rank']:.6f}) | "
              f"blend ctrl {rec['blend_control_delta']:+.3e} treat_raw {rec['blend_treatment_raw_delta']:+.3e} "
              f"treat_rank {rec['blend_treatment_rank_delta']:+.3e} | clusters better "
              f"{rec['clusters_treatment_better']}/{rec['clusters_total']}", flush=True)

    g = out["folds"]
    out["gate"] = {
        "both_folds_treatment_gt_control": all(g[f]["treatment_auc_cluster_rank"] > g[f]["control_auc"] for f in g),
        "both_folds_blend_ge_5e-5": all(g[f]["blend_treatment_rank_delta"] >= 5e-5 for f in g),
        "any_fold_blend_ge_5e-5": any(g[f]["blend_treatment_rank_delta"] >= 5e-5 for f in g),
    }
    out["gate"]["passed"] = out["gate"]["both_folds_treatment_gt_control"] and out["gate"]["both_folds_blend_ge_5e-5"]
    (EXP / "results" / "screen.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("gate:", out["gate"])


if __name__ == "__main__":
    main()
