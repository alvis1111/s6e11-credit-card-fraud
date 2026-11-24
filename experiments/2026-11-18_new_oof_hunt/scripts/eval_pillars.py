"""Do amanatar's OOF pillars add to K1? (2026-11-18, new prediction source)

amana tar published a 30-array vault with six "paradigm pillar" OOF vectors that are
consensus predictions of model families our own bank does not contain at full scale
(Tri-TabPFN, GP/DVAE, deep GAM/RealMLP, ...). This script asks whether they add anything
on top of K1, the current private-oriented pick.

Frozen design:
  base      K1_O rebuilt by replay_k1.py (AUC 0.9526642487)
  candidates P1..P6, v_c2_body_trim, v_newton94_orth, cv_fortress_0952563
  test A    fixed 10% rank-logit blend, reported for context
  test B    nested two-vector logistic: for each fold, fit LogisticRegression on the other
            four folds' rows using [L(K1), L(candidate)], predict the held-out fold
  test C    nested seven-vector logistic on [L(K1), L(P1..P6)]
  gate      pooled delta >= +5e-5 over K1 with >= 4/5 folds improved (test C only)

All arrays are float32/int8 from the vault; folds are checked against the seed-42 split
before use. AUCs are computed on raw values (monotone-invariant), blends on logits.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

EXP = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[3]
VAULT = EXP / "data" / "amanatar" / "s6e11_sovereign_095423_vault.npz"
K1 = ROOT / "experiments" / "2026-11-17_cv_replay_audit" / "results" / "K1_O.npy"
PILLARS = ["oof_P1_gpt2_5fold", "oof_P2_tri_tabpfn", "oof_P3_gpdvae_gen",
           "oof_P4_deep_neural_gam", "oof_P5_boosted_gbdt_v6", "oof_P6_shallow_tree_markov"]
EXTRA = ["oof_v_c2_body_trim", "oof_v_newton94_orth", "oof_cv_fortress_0952563"]
W_FIXED = 0.10


def L(v):
    v = np.asarray(v, dtype=np.float64).ravel()
    return logit(np.clip((rankdata(v) - 0.5) / len(v), 1e-7, 1 - 1e-7))


def main() -> None:
    t0 = time.time()
    d = np.load(VAULT)
    y = d["y_train"].astype(np.int8)
    folds_pub = d["folds_skf5_seed42"].astype(np.int8)
    k1 = np.load(K1)
    splits = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))
    for f, (_, va) in enumerate(splits):
        assert (folds_pub[va] == f).all(), f"vault fold vector disagrees at fold {f}"
        assert len(va) == 139992
    assert abs(roc_auc_score(y, k1) - 0.9526642487071364) < 1e-12

    out = {"source": "amanatar/s6e11-sovereign-095423-simplex-and-oof-vault",
           "vault_sha256": hashlib.sha256(VAULT.read_bytes()).hexdigest(),
           "base": "K1_O 0.9526642487", "fixed_weight": W_FIXED, "fold_check": "vault folds == seed-42 SKF5",
           "candidates": {}, "joint": {}}
    LK = L(k1)
    per_fold_base = [roc_auc_score(y[va], LK[va]) for _, va in splits]

    all_logits = {"K1": LK}
    for name in PILLARS + EXTRA:
        v = d[name].astype(np.float64)
        lv = L(v)
        all_logits[name] = lv
        rec = {"own_auc": float(roc_auc_score(y, v)),
               "spearman_with_k1": float(spearmanr(v, k1).statistic)}
        # test A: fixed 10%
        fa = []
        for _, va in splits:
            fa.append(float(roc_auc_score(y[va], (1 - W_FIXED) * LK[va] + W_FIXED * lv[va]) - per_fold_base[len(fa)]))
        rec["fixed10_per_fold"] = fa
        rec["fixed10_pooled"] = float(
            roc_auc_score(np.concatenate([y[va] for _, va in splits]),
                          np.concatenate([(1 - W_FIXED) * LK[va] + W_FIXED * lv[va] for _, va in splits])) -
            roc_auc_score(np.concatenate([y[va] for _, va in splits]),
                          np.concatenate([LK[va] for _, va in splits])))
        # test B: nested two-vector logistic
        fb = []
        for f, (_, va) in enumerate(splits):
            fit = np.setdiff1d(np.arange(len(y)), va)
            Xf = np.column_stack([LK[fit], lv[fit]])
            clf = LogisticRegression(C=1.0, solver="liblinear", dual=False, tol=1e-6, max_iter=200)
            clf.fit(Xf, y[fit])
            p = clf.decision_function(np.column_stack([LK[va], lv[va]]))
            fb.append(float(roc_auc_score(y[va], p) - per_fold_base[f]))
        rec["nested2_per_fold"] = fb
        rec["nested2_pooled"] = float(np.mean(fb))
        rec["coef"] = None
        out["candidates"][name] = rec
        print(f"{name:28s} own {rec['own_auc']:.6f} rho {rec['spearman_with_k1']:+.4f} "
              f"fixed10 {rec['fixed10_pooled']:+.9f} nested2 {rec['nested2_pooled']:+.9f} "
              f"folds {sum(x > 0 for x in fb)}/5", flush=True)

    # test C: nested logistic on K1 + six pillars
    cols = ["K1"] + PILLARS
    yv = np.concatenate([y[va] for _, va in splits])
    pool, per = [], []
    base_pool = np.concatenate([LK[va] for _, va in splits])
    for f, (_, va) in enumerate(splits):
        fit = np.setdiff1d(np.arange(len(y)), va)
        Xf = np.column_stack([all_logits[c][fit] for c in cols])
        clf = LogisticRegression(C=1.0, solver="liblinear", dual=False, tol=1e-6, max_iter=500)
        clf.fit(Xf, y[fit])
        p = clf.decision_function(np.column_stack([all_logits[c][va] for c in cols]))
        pool.append(p)
        per.append(float(roc_auc_score(y[va], p) - per_fold_base[f]))
        print(f"joint fold {f}: delta {per[-1]:+.9f} coef {np.round(clf.coef_.ravel(), 4).tolist()}", flush=True)
    pooled_p = np.concatenate(pool)
    out["joint"] = {"per_fold_delta": per,
                    "pooled_delta": float(roc_auc_score(yv, pooled_p) - roc_auc_score(yv, base_pool)),
                    "folds_better": int(sum(x > 0 for x in per))}
    out["joint"]["passed"] = bool(out["joint"]["folds_better"] >= 4 and out["joint"]["pooled_delta"] >= 5e-5)
    out["seconds"] = round(time.time() - t0, 1)
    (EXP / "results").mkdir(parents=True, exist_ok=True)
    (EXP / "results" / "pillars_vs_k1.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("JOINT " + json.dumps(out["joint"]), flush=True)


if __name__ == "__main__":
    main()
