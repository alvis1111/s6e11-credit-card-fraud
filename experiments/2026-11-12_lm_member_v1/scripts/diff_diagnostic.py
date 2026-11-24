"""Post-hoc "difference direction" diagnostic suggested by the 2026-11-13 review.

Not part of the pre-registered gate. It asks a different question than the gate did:
instead of adding the new LM to Part 12, add the *difference* between the new LM and
the incumbent megayak LM. A positive result there would only mean the two LMs disagree
in an informative direction, not that the new LM carries new information — so the
review's control (remove the old LM, then add the new one back) is computed too.

Everything is fixed at coefficient 0.10, ranks are taken inside the fold (and globally
for the pooled number). Reproduces:
  gate          0.9*L(part12) + 0.1*L(new)          -> 0.951715095 (-5.8508e-5)
  diff           L(part12) + 0.1*(L(new) - L(old))  -> 0.951843899 (+7.0295e-5)
  minus-old      L(part12) - 0.1*L(old)             -> 0.951891682 (+1.1808e-4)
  control        minus-old + 0.1*L(new)             == diff, i.e. new LM hurts the control
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit, logsumexp
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
W = 0.10


def L(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).ravel()
    return logit((rankdata(v) - 0.5) / len(v))


def main() -> None:
    y = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "train.csv", usecols=["is_fraud"])["is_fraud"].to_numpy(np.int8)
    folds = [v for _, v in StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y)]

    p12 = np.load(ROOT / "experiments" / "2026-11-11_part12_wide_lm" / "data" / "wide_lm_stack_nested.npy")
    old = np.load(ROOT / "experiments" / "2026-11-11_lm_ladder_095346" / "data" / "mega" / "lm_oof.npy").ravel()
    ll = np.load(EXP / "results" / "nat1" / "oof_0.npy")
    new0 = logsumexp(ll[:, :, 1], axis=1) - logsumexp(ll[:, :, 0], axis=1)

    i0 = folds[0]
    y0 = y[i0]
    a, b = L(p12[i0]), L(new0)
    zm = L(old[i0])
    base = float(roc_auc_score(y0, p12[i0]))

    out: dict = {"coefficient": W, "fold0_rows": int(len(i0)), "fold0_positives": int(y0.sum()), "part12_fold0_auc": base}

    gate = float(roc_auc_score(y0, (1 - W) * a + W * b))
    diff = float(roc_auc_score(y0, a + W * (b - zm)))
    minus = float(roc_auc_score(y0, a - W * zm))
    control = float(roc_auc_score(y0, (a - W * zm) + W * b))
    out["fold0"] = {
        "gate_0.9p12_0.1new": gate,
        "gate_delta": gate - base,
        "diff_p12_0.1_new_minus_old": diff,
        "diff_delta": diff - base,
        "minus_old": minus,
        "minus_old_delta": minus - base,
        "control_minus_old_plus_new": control,
        "new_lm_on_control_delta": control - minus,
    }

    # per-fold behaviour of the minus-old direction, as the review reports it
    per_fold = {}
    for k, idx in enumerate(folds):
        yk = y[idx]
        ak, zk = L(p12[idx]), L(old[idx])
        per_fold[k] = {
            "part12": float(roc_auc_score(yk, p12[idx])),
            "minus_old": float(roc_auc_score(yk, ak - W * zk)),
            "delta": float(roc_auc_score(yk, ak - W * zk) - roc_auc_score(yk, p12[idx])),
        }
    deltas = [v["delta"] for v in per_fold.values()]
    out["minus_old_per_fold"] = per_fold
    out["minus_old_summary"] = {
        "folds_improved": int(sum(d > 0 for d in deltas)),
        "mean_fold_delta": float(np.mean(deltas)),
    }

    # pooled view: one global ranking over all 700k rows
    pooled_base = float(roc_auc_score(y, p12))
    pooled_minus = float(roc_auc_score(y, L(p12) - W * L(old)))
    out["pooled"] = {
        "part12_auc": pooled_base,
        "minus_old_auc": pooled_minus,
        "delta": pooled_minus - pooled_base,
    }

    out["limits"] = [
        "fold 0 is the fold that motivated the direction, so it cannot be reused as a held-out check",
        "removing a member from a fitted stack post hoc is a proxy, not a refit of the stacker",
        "no conclusion here transfers to the 0.95347 submission, which is a test-only ladder",
    ]
    (EXP / "results" / "nat1" / "diff_diagnostic.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
