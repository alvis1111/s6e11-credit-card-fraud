"""Build the 71-member stack (70-member public bank + megayak LM) end to end.

Outputs an honest outer five-fold OOF, two test-side variants (fold-model average vs
single full-data refit), and OOF blend diagnostics against Part 12. Nothing here is
submitted: the point is to have an OOF-backed object whose behaviour on the scored
rows can be checked, which the 0.95347 ladder does not offer.

Test-side generation is deliberately done twice: the review's D.4 point is that fold
averaging and full-data refits produce different test rankings, so both are saved and
their agreement is reported rather than silently choosing one.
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

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
DATA = EXP / "data"
C = 1e-2


def L(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).ravel()
    return logit((rankdata(v) - 0.5) / len(v))


def main() -> None:
    (EXP / "results").mkdir(exist_ok=True)
    man = pd.read_csv(DATA / "manifest.csv")
    names = man["name"].tolist()
    y = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "train.csv", usecols=["is_fraud"])["is_fraud"].to_numpy(np.int8)
    split = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))

    Xo = np.empty((len(y), len(names)), dtype=np.float32)
    Xt = np.empty((299984, len(names)), dtype=np.float32)
    for j, n in enumerate(names):
        Xo[:, j] = L(np.load(DATA / f"oof_{n}.npy").ravel())
        Xt[:, j] = L(np.load(DATA / f"test_{n}.npy").ravel())
    lm_oof = L(np.load(ROOT / "experiments" / "2026-11-11_lm_ladder_095346" / "data" / "mega" / "lm_oof.npy").ravel())
    lm_test = L(np.load(ROOT / "experiments" / "2026-11-11_lm_ladder_095346" / "data" / "mega" / "lm_test.npy").ravel())
    Xo = np.column_stack([Xo, lm_oof]).astype(np.float32)
    Xt = np.column_stack([Xt, lm_test]).astype(np.float32)

    oof = np.zeros(len(y))
    test_foldmean = np.zeros(len(Xt))
    per_fold = []
    for tr, va in split:
        clf = LogisticRegression(C=C, max_iter=2000, solver="lbfgs")
        clf.fit(Xo[tr], y[tr])
        oof[va] = clf.decision_function(Xo[va])
        test_foldmean += clf.decision_function(Xt) / len(split)
        per_fold.append(float(roc_auc_score(y[va], oof[va])))

    full = LogisticRegression(C=C, max_iter=2000, solver="lbfgs")
    full.fit(Xo, y)
    test_full = full.decision_function(Xt)

    base_auc = float(roc_auc_score(y, oof))

    p12 = np.load(ROOT / "experiments" / "2026-11-11_part12_wide_lm" / "data" / "wide_lm_stack_nested.npy")
    a, b = L(p12), L(oof)
    blends = {}
    for w in (0.0, 0.1, 0.2, 0.3, 0.5):
        z = (1 - w) * a + w * b
        per = [float(roc_auc_score(y[va], z[va])) for _, va in split]
        blends[f"{w:.1f}"] = {
            "pooled": float(roc_auc_score(y, z)),
            "per_fold": per,
            "delta_vs_part12": float(roc_auc_score(y, z) - roc_auc_score(y, p12)),
        }

    out = {
        "coefficient": C,
        "members": int(Xo.shape[1]),
        "stack_oof_auc": base_auc,
        "stack_per_fold": per_fold,
        "part12_oof_auc": float(roc_auc_score(y, p12)),
        "spearman_stack_vs_part12": float(spearmanr(b, a)[0]),
        "test_variants": {
            "spearman_foldmean_vs_fullrefit": float(spearmanr(test_foldmean, test_full)[0]),
            "mean_abs_rank_diff": float(np.abs(rankdata(test_foldmean) - rankdata(test_full)).mean()),
        },
        "oof_blends_with_part12": blends,
        "limits": [
            "member OOFs come from the public bank, whose models were trained on the same folds; this is a stacked-OOF estimate, not a fully nested one",
            "the bank has no language model, so this object is a weaker base than Part 12 (0.951865 vs 0.952565)",
            "no submission is produced here",
        ],
    }
    np.save(EXP / "results" / "stack71_oof.npy", oof)
    np.save(EXP / "results" / "stack71_test_foldmean.npy", test_foldmean)
    np.save(EXP / "results" / "stack71_test_fullrefit.npy", test_full)
    (EXP / "results" / "stack71.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
