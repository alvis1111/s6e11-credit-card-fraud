"""Two-fold screen: do 16 PCA components of the frozen replica LM's representation add
anything on top of the main pick and the existing LM likelihood ratio?

Pre-registered in ../README.md. Fit and PCA use training rows only; each fold is scored
on its own held-out rows. Nothing here generates a candidate.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
MAIN_AUC = 0.9527723622444482
MAIN_FOLD0 = 0.9518069202015349
HIDDEN = Path(os.environ.get("HIDDEN_PATH", EXP / "results" / "hidden" / "hidden_train.npy"))
LLR = ROOT / "experiments/2026-11-14_llr_feature/results/llr_feature.npz"
NCOMP = 16
CHUNK = 100_000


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


def fit(Xtr, ytr, Xva, C=1.0):
    lr = LogisticRegression(C=C, max_iter=1000, solver="lbfgs")
    lr.fit(Xtr, ytr)
    return lr.decision_function(Xva)


def pca_block(Htr, Hva, seed=42):
    """StandardScaler + PCA fitted on training rows only, applied in chunks."""
    sc = StandardScaler()
    for a in range(0, len(Htr), CHUNK):
        sc.partial_fit(Htr[a:a + CHUNK].astype(np.float32))
    Ztr = np.empty_like(Htr, dtype=np.float32)
    for a in range(0, len(Htr), CHUNK):
        Ztr[a:a + CHUNK] = sc.transform(Htr[a:a + CHUNK].astype(np.float32))
    p = PCA(n_components=NCOMP, svd_solver="randomized", random_state=seed).fit(Ztr)
    Ptr = p.transform(Ztr)
    del Ztr
    Pva = np.empty((len(Hva), NCOMP), np.float32)
    for a in range(0, len(Hva), CHUNK):
        Pva[a:a + CHUNK] = p.transform(sc.transform(Hva[a:a + CHUNK].astype(np.float32)))
    sc2 = StandardScaler().fit(Ptr)
    return sc2.transform(Ptr), sc2.transform(Pva), float(p.explained_variance_ratio_.sum())


def main():
    df = pd.read_csv(ROOT / "data/playground-series-s6e11/train.csv")
    y = df["is_fraud"].to_numpy()
    ids = df["id"].to_numpy()
    folds = np.empty(len(y), dtype=int)
    for f, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(ids, y)):
        folds[va] = f
    main_score = main_oof(df)
    assert abs(roc_auc_score(y, main_score) - MAIN_AUC) < 1e-9, roc_auc_score(y, main_score)

    H = np.load(HIDDEN, mmap_mode="r")
    assert H.shape == (len(y), 768), H.shape
    llr = np.load(LLR)["train"]
    f_main, f_llr = L(main_score), L(llr)

    out = {"main_oof_auc": float(roc_auc_score(y, main_score)),
           "hidden": {"path": str(HIDDEN), "rows": int(H.shape[0]), "dim": int(H.shape[1])},
           "ncomp": NCOMP, "folds": {}}
    for f in (0, 1):
        tr, va = folds != f, folds == f
        ytr, yva = y[tr], y[va]
        base = roc_auc_score(yva, f_main[va])
        # base-only: a single monotone feature must reproduce the pick's fold AUC
        p_base = fit(f_main[tr][:, None], ytr, f_main[va][:, None])
        auc_base = roc_auc_score(yva, p_base)
        X2tr = np.column_stack([f_main[tr], f_llr[tr]])
        X2va = np.column_stack([f_main[va], f_llr[va]])
        auc_ctrl = roc_auc_score(yva, fit(X2tr, ytr, X2va))
        Ptr, Pva, evr = pca_block(H[tr], H[va])
        Pf = np.zeros((len(y), NCOMP), np.float32)
        Pf[tr], Pf[va] = Ptr, Pva
        np.save(EXP / "results" / f"hidden_pca_f{f}.npy", Pf)
        comp_auc = [float(roc_auc_score(yva, Pva[:, j])) for j in range(NCOMP)]
        comp_rho = [float(np.corrcoef(Pva[:, j], f_main[va])[0, 1]) for j in range(NCOMP)]
        X3tr = np.column_stack([X2tr, Ptr])
        X3va = np.column_stack([X2va, Pva])
        auc_treat = roc_auc_score(yva, fit(X3tr, ytr, X3va))
        out["folds"][f] = {
            "n_train": int(tr.sum()), "n_val": int(va.sum()),
            "main": float(base), "base_only": float(auc_base),
            "control": float(auc_ctrl), "treatment": float(auc_treat),
            "base_only_minus_main": float(auc_base - base),
            "control_minus_main": float(auc_ctrl - base),
            "treatment_minus_main": float(auc_treat - base),
            "treatment_minus_control": float(auc_treat - auc_ctrl),
            "pca_explained_var": evr,
            "pca_component_auc_val": comp_auc,
            "pca_component_corr_with_main_val": comp_rho,
            "pca_component_auc_max": max(comp_auc),
            "pca_component_auc_min": min(comp_auc),
        }
        print(f"fold {f}: main {base:.9f} base {auc_base:.9f} ctrl {auc_ctrl:.9f} "
              f"treat {auc_treat:.9f} | t-m {auc_treat-base:+.3e} t-c {auc_treat-auc_ctrl:+.3e} "
              f"| evr {evr:.3f}", flush=True)

    g = {f: out["folds"][f] for f in out["folds"]}
    out["gate"] = {
        "both_treatment_beats_control": all(g[f]["treatment"] > g[f]["control"] for f in g),
        "both_treatment_minus_main_ge_5e-5": all(g[f]["treatment_minus_main"] >= 5e-5 for f in g),
        "base_only_ok": all(abs(g[f]["base_only_minus_main"]) < 1e-9 for f in g),
        "control_drift_ok": all(abs(g[f]["control_minus_main"]) < 1e-4 for f in g),
    }
    out["gate"]["passed"] = (out["gate"]["both_treatment_beats_control"]
                             and out["gate"]["both_treatment_minus_main_ge_5e-5"]
                             and out["gate"]["base_only_ok"])
    (EXP / "results" / "screen.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("gate:", out["gate"])


if __name__ == "__main__":
    main()
