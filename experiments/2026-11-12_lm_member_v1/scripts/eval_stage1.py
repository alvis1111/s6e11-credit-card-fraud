"""Stage-1 gate for a fold-0 language-model member.

Reads results/<TAG>/oof_0.npy (shape [n_fold, K, 2]: log-likelihood of each held-out
fold-0 row under label False / True for K column orders), turns it into Bayes log-odds,
and measures the fixed 10% rank-logit blend on top of Part 12's fold-0 OOF.

Gate, fixed before the run: the fold-0 OOF gain must be >= +0.00005 to justify
training the remaining folds. Everything is measured on fold-0 rows only, which is
exactly the rows the fold-0 model never saw.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit, logsumexp
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
WEIGHT = 0.10
GATE = 5e-5


def L(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).ravel()
    return logit((rankdata(v) - 0.5) / len(v))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="lm")
    ap.add_argument("--fold", type=int, default=0)
    args = ap.parse_args()

    out = EXP / "results" / args.tag
    ll = np.load(out / f"oof_{args.fold}.npy")
    y = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "train.csv", usecols=["is_fraud"])["is_fraud"].to_numpy(np.int8)

    folds = [v for _, v in StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y)]
    idx = folds[args.fold]
    assert ll.shape[0] == len(idx), (ll.shape, len(idx))

    y0 = y[idx]
    prior = float(y[np.setdiff1d(np.arange(len(y)), idx)].mean())
    z = logsumexp(ll[:, :, 1], axis=1) - logsumexp(ll[:, :, 0], axis=1) + logit(prior)
    z1 = ll[:, 0, 1] - ll[:, 0, 0]

    lm_auc = float(roc_auc_score(y0, z))
    lm_auc_1order = float(roc_auc_score(y0, z1))

    p12 = np.load(ROOT / "experiments" / "2026-11-11_part12_wide_lm" / "data" / "wide_lm_stack_nested.npy")
    base_auc = float(roc_auc_score(y0, p12[idx]))

    # fixed 10% blend, ranks taken inside the fold-0 subset on both sides
    a, b = L(p12[idx]), L(z)
    fused = (1 - WEIGHT) * a + WEIGHT * b
    fused_auc = float(roc_auc_score(y0, fused))

    # the same blend against the model's own single-order score, as a robustness number
    fused1 = (1 - WEIGHT) * a + WEIGHT * L(z1)
    fused1_auc = float(roc_auc_score(y0, fused1))

    # how the blend behaves if the LM is weighted more (diagnostic only, not a search)
    curve = {f"{w:.2f}": float(roc_auc_score(y0, (1 - w) * a + w * b)) for w in (0.0, 0.05, 0.10, 0.20, 0.35)}

    res = {
        "tag": args.tag,
        "fold": args.fold,
        "rows": int(len(idx)),
        "orders_scored": int(ll.shape[1]),
        "lm_fold_auc_bayes": lm_auc,
        "lm_fold_auc_single_order": lm_auc_1order,
        "part12_fold_auc": base_auc,
        "spearman_lm_vs_part12": float(spearmanr(b, a)[0]),
        "blend_weight": WEIGHT,
        "blend_fold_auc": fused_auc,
        "blend_delta": fused_auc - base_auc,
        "blend_delta_single_order_lm": fused1_auc - base_auc,
        "weight_curve_diagnostic": curve,
        "gate_threshold": GATE,
        "gate_passed": bool(fused_auc - base_auc >= GATE),
    }
    (out / "stage1_gate.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    print(json.dumps(res, indent=2))
    verdict = "PASS -> train the remaining folds" if res["gate_passed"] else "FAIL -> stop, do not train more folds"
    print("\nGATE:", verdict)


if __name__ == "__main__":
    main()
