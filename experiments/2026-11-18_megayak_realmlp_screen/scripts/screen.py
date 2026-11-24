"""Screen megayak's RealMLP member against the current primary K1 (2026-11-18).

Two views, both pre-registered here before running:
  1. fixed 10% rank-logit: 0.9*L(K1) + 0.1*L(member), L = global rank-logit
  2. nested two-vector: per fold, LogisticRegression on the other four folds' rows
     (features L(K1), L(member), intercept kept), score the held-out fold
Gate: pooled AUC gain >= +5e-5 AND >= 4/5 folds better, in the view that decides (both reported).
"""

from __future__ import annotations

import json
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
DATA = EXP / "data"


def L(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).ravel()
    return logit(np.clip((rankdata(v) - 0.5) / len(v), 1e-7, 1 - 1e-7))


def main() -> None:
    y = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "train.csv", usecols=["id", "is_fraud"])
    yv = y.is_fraud.to_numpy()
    k1 = np.load(ROOT / "experiments" / "2026-11-17_cv_replay_audit" / "results" / "K1_O.npy").astype(np.float64)
    member = np.load(DATA / "mlp_oof.npy").astype(np.float64)
    test = np.load(DATA / "mlp_test.npy")
    assert len(k1) == len(member) == len(yv) == 699960, (len(k1), len(member), len(yv))
    assert len(test) == 299984 and np.isfinite(member).all() and np.isfinite(test).all()
    assert abs(roc_auc_score(yv, k1) - 0.9526642487) < 5e-10

    lk, lm = L(k1), L(member)
    splits = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(yv)), yv))
    base = float(roc_auc_score(yv, k1))

    # 1. fixed 10%
    blend = 0.9 * lk + 0.1 * lm
    pooled = float(roc_auc_score(yv, blend))
    per_fold = [float(roc_auc_score(yv[va], blend[va]) - roc_auc_score(yv[va], k1[va])) for _, va in splits]

    # 2. nested two-vector, fitted per fold on the other four folds
    nested = np.empty(len(yv))
    nested_fold = []
    for f, (tr, va) in enumerate(splits):
        clf = LogisticRegression(C=1.0, max_iter=2000)
        clf.fit(np.column_stack([lk[tr], lm[tr]]), yv[tr])
        nested[va] = clf.decision_function(np.column_stack([lk[va], lm[va]]))
        nested_fold.append({"fold": f, "coef": [float(c) for c in clf.coef_[0]],
                            "intercept": float(clf.intercept_[0]),
                            "delta_fold": float(roc_auc_score(yv[va], nested[va]) - roc_auc_score(yv[va], k1[va]))})
    nested_pooled = float(roc_auc_score(yv, nested))

    out = {
        "member": "megayak/s6e11-realmlp-member", "member_auc": float(roc_auc_score(yv, member)),
        "k1_auc": base, "spearman_with_k1": float(spearmanr(k1, member).statistic),
        "fixed_10pct": {"pooled": pooled, "delta": pooled - base, "per_fold": per_fold,
                        "folds_better": int(sum(d > 0 for d in per_fold))},
        "nested_two_vector": {"pooled_raw": nested_pooled, "delta_raw": nested_pooled - base,
                              "per_fold": nested_fold,
                              "folds_better": int(sum(d["delta_fold"] > 0 for d in nested_fold)),
                              "mean_fold_delta": float(np.mean([d["delta_fold"] for d in nested_fold]))},
        "gate": {"line": 5e-5, "folds_required": 4},
    }
    out["passed_fixed"] = bool(out["fixed_10pct"]["delta"] >= 5e-5 and out["fixed_10pct"]["folds_better"] >= 4)
    out["passed_nested"] = bool(out["nested_two_vector"]["delta_raw"] >= 5e-5 and out["nested_two_vector"]["folds_better"] >= 4)
    (EXP / "results" / "screen.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
