"""TabM as a single add-on to K1: both metrics, saved per-row scores (2026-11-18)

Fixes a metric error in eval_busyaprime.py: that script stored the MEAN of the five per-fold
AUC deltas under the name "pooled", and never computed the concatenated number. The two
answer different questions and can even disagree in sign, so both are reported here with
distinct names, and the held-out scores are saved so any of it can be recomputed.

  fold_mean_delta   mean over folds of (AUC_fold(blend) - AUC_fold(K1))
  pooled_delta      one AUC over all 699,960 concatenated out-of-fold blends minus one AUC
                    over all K1 rows; computed after ranking each fold's blend inside its own
                    fold, because five separately fitted logistics do not share a scale

Candidates: TabM alone, TabM + rmlp_dl_g2 (the two members with |rho| < 0.95), all 52.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

EXP = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[3]
DATA = EXP / "data" / "busyaprime"
K1 = ROOT / "experiments" / "2026-11-17_cv_replay_audit" / "results" / "K1_O.npy"


def L(v):
    v = np.asarray(v, dtype=np.float64).ravel()
    return logit(np.clip((rankdata(v) - 0.5) / len(v), 1e-7, 1 - 1e-7))


def run(cols, y, splits, base_fold_auc, LK_pool, base_pool, tag, save=False):
    per, raw, norm = [], np.empty(len(y)), np.empty(len(y))
    for f, (_, va) in enumerate(splits):
        fit = np.setdiff1d(np.arange(len(y)), va)
        clf = LogisticRegression(C=1.0, solver="liblinear", dual=False, tol=1e-4, max_iter=300)
        clf.fit(np.column_stack([c[fit] for c in cols]), y[fit])
        p = clf.decision_function(np.column_stack([c[va] for c in cols]))
        raw[va] = p
        norm[va] = L(p)
        per.append(float(roc_auc_score(y[va], p) - base_fold_auc[f]))
    yv = np.concatenate([y[va] for _, va in splits])
    norm_cat = np.concatenate([norm[va] for _, va in splits])
    raw_cat = np.concatenate([raw[va] for _, va in splits])
    pooled = float(roc_auc_score(yv, norm_cat) - roc_auc_score(yv, LK_pool))
    pooled_raw = float(roc_auc_score(yv, raw_cat) - roc_auc_score(yv, base_pool))
    if save:
        np.save(EXP / "results" / f"oof_blend_{tag}.npy", norm)
        np.save(EXP / "results" / f"oof_blend_{tag}_raw.npy", raw)
    return {"fold_mean_delta": float(np.mean(per)), "per_fold_delta": per,
            "pooled_delta": pooled, "pooled_delta_unranked": pooled_raw,
            "folds_better": int(sum(x > 0 for x in per))}


def main() -> None:
    t0 = time.time()
    y = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "train.csv", usecols=["is_fraud"])["is_fraud"].to_numpy(np.int8)
    man = pd.read_csv(DATA / "manifest.csv")
    oof = np.load(DATA / "oof.npy")
    tabm = np.load(DATA / "tabm_oof.npy")
    k1 = np.load(K1)
    splits = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))
    LK = L(k1)
    base_fold_auc = [roc_auc_score(y[va], LK[va]) for _, va in splits]
    LK_pool = np.concatenate([LK[va] for _, va in splits])
    base_pool = LK_pool  # same transform, so the ranked comparison is like for like

    cols_tabm = [LK, L(tabm)]
    idx_rmlp = int(np.where(man["name"] == "rmlp_dl_g2")[0][0])
    cols_pair = [LK, L(tabm), L(oof[:, idx_rmlp])]
    cols_52 = [LK] + [L(oof[:, i]) for i in range(oof.shape[1])]
    cols_all = [LK, L(tabm)] + [L(oof[:, i]) for i in range(oof.shape[1])]

    out = {"base": "K1_O", "note": "fold_mean_delta is the mean of per-fold AUC deltas; pooled_delta is one "
           "AUC over concatenated out-of-fold scores after ranking each fold inside itself",
           "tabm": run(cols_tabm, y, splits, base_fold_auc, LK_pool, base_pool, "tabm", save=True),
           "tabm_plus_rmlp": run(cols_pair, y, splits, base_fold_auc, LK_pool, base_pool, "tabm_rmlp", save=True),
           "members52_only": run(cols_52, y, splits, base_fold_auc, LK_pool, base_pool, "m52"),
           "all52_plus_tabm": run(cols_all, y, splits, base_fold_auc, LK_pool, base_pool, "all53")}
    for k, v in out.items():
        if isinstance(v, dict):
            print(f"{k:16s} fold_mean {v['fold_mean_delta']:+.9f}  pooled {v['pooled_delta']:+.9f}  "
                  f"pooled_unranked {v['pooled_delta_unranked']:+.9f}  folds {v['folds_better']}/5", flush=True)
    out["seconds"] = round(time.time() - t0, 1)
    (EXP / "results" / "tabm_detail.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
