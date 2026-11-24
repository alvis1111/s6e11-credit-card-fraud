"""Two-direction gate for our LM on top of Part 12, without its 201 members.

Pre-registered before running:
  baseline = Part 12 + public GPT-2 seed 2026 + public compact LM7
  variant  = baseline + our natural-text target-first LM
  C=0.01, no scaling, no weight/C search, folds 0<->1 only.
Continue to three more training folds only if both honest deltas are >= 5e-5.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit, logsumexp
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "experiments" / "2026-11-15_own_lm_meta_gate"
PUBLIC = ROOT / "experiments" / "2026-11-14_public_lm_recheck"
OURS = ROOT / "experiments" / "2026-11-12_lm_member_v1" / "results" / "nat1"
C = 1e-2
THRESHOLD = 5e-5


def L(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).ravel()
    return logit((rankdata(v) - 0.5) / len(v))


def main() -> None:
    y = pd.read_csv(ROOT / "data" / "train.csv", usecols=["is_fraud"])["is_fraud"].to_numpy(np.int8)
    fold_vec = np.zeros(len(y), dtype=np.int8)
    folds = []
    for k, (_, v) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y)):
        fold_vec[v] = k
        folds.append(v)
    z = np.load(PUBLIC / "data" / "bundle" / "rank1_q17_streams.npz", allow_pickle=False)
    assert np.array_equal(y, z["y_train"].astype(np.int8))
    assert np.array_equal(fold_vec, z["folds"].astype(np.int8))

    p12 = np.load(ROOT / "experiments" / "2026-11-11_part12_wide_lm" / "data" / "wide_lm_stack_nested.npy").ravel()
    gpt2 = np.load(PUBLIC / "data" / "gpt2s2026" / "gpt2_s2026_oof_5fold.npy").ravel()
    lm7 = np.load(PUBLIC / "data" / "lm7" / "lm7_oof_5fold.npy").ravel()
    for name, a in (("part12", p12), ("gpt2", gpt2), ("lm7", lm7)):
        assert a.shape == (len(y),) and np.isfinite(a).all(), name

    ours = {}
    for k in (0, 1):
        ll = np.load(OURS / f"oof_{k}.npy")
        assert ll.shape == (len(folds[k]), 10, 2) and np.isfinite(ll).all()
        ours[k] = logsumexp(ll[:, :, 1], axis=1) - logsumexp(ll[:, :, 0], axis=1)

    common = [L(p12), L(gpt2), L(lm7)]
    results = {}
    for tr, te in ((0, 1), (1, 0)):
        i_tr, i_te = folds[tr], folds[te]
        base_tr = np.column_stack([c[i_tr] for c in common]).astype(np.float32)
        base_te = np.column_stack([c[i_te] for c in common]).astype(np.float32)
        our_tr = L(ours[tr]).astype(np.float32)
        our_te = L(ours[te]).astype(np.float32)
        variants = {
            "part12_only": (base_tr[:, :1], base_te[:, :1]),
            "base3": (base_tr, base_te),
            "base3_plus_ours": (np.column_stack([base_tr, our_tr]), np.column_stack([base_te, our_te])),
        }
        for name, (x_tr, x_te) in variants.items():
            clf = LogisticRegression(C=C, max_iter=4000, solver="lbfgs")
            clf.fit(x_tr, y[i_tr])
            pred = clf.decision_function(x_te)
            results.setdefault(name, {})[f"fit{tr}_score{te}"] = {
                "auc": float(roc_auc_score(y[i_te], pred)),
                "coefficients": clf.coef_.ravel().astype(float).tolist(),
                "intercept": float(clf.intercept_[0]),
                "n_iterations": int(clf.n_iter_[0]),
            }

    directions = ("fit0_score1", "fit1_score0")
    deltas = {d: results["base3_plus_ours"][d]["auc"] - results["base3"][d]["auc"] for d in directions}
    passed = all(v >= THRESHOLD for v in deltas.values())
    out = {
        "design": "Part 12 + GPT-2 seed 2026 + LM7, with/without our natural-text LM; fit one fold, score the other",
        "pre_registered": True,
        "C": C,
        "threshold_each_direction": THRESHOLD,
        "feature_transform": "rank-logit; public columns globally, our LM within its own held-out fold",
        "results": results,
        "ours_auc_by_fold": {str(k): float(roc_auc_score(y[folds[k]], ours[k])) for k in (0, 1)},
        "delta_vs_base3": deltas,
        "mean_delta": float(np.mean(list(deltas.values()))),
        "passed": passed,
        "decision": "train folds 2-4" if passed else "stop; do not train folds 2-4",
        "limitations": [
            "Only folds 0 and 1 have our LM OOF; this is a two-direction screening gate, not five-fold confirmation.",
            "Part 12 and public predictions are precomputed stacked OOF, so this is not a fully nested rebuild of every upstream member.",
            "A positive gate would authorize further training, not guarantee public or private leaderboard improvement.",
        ],
    }
    (EXP / "results").mkdir(parents=True, exist_ok=True)
    (EXP / "results" / "gate.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
