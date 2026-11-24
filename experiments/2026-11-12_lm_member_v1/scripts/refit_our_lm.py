"""One-fold honest refit test of OUR natural-text LM as a 72nd member.

The fold-0 gate added the LM to Part 12's finished ranking at a fixed 10%; the
fusion-layer study then showed such a proxy agrees with a real refit only ~24% of the
time, and that an LM member is worth about +4e-4 when the stack has none. This test
does the honest version on the only rows where it is possible:

  fit the stacker on fold-0 rows (71 public members + our LM), score fold-1 rows;
  compare against the same stacker fitted on fold-0 *without* our LM.

Both stackers see exactly the same training rows and the same scored rows, so the
difference is attributable to the added member. Limitations are structural: one fold,
a 140k-row fitting set, and the public members' OOF come from models trained on the
same folds rather than fully nested.

Refuses to run until results/nat1/oof_1.npy exists (fold 1 trained).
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
EXP = Path(__file__).resolve().parents[1]
BANK = ROOT / "experiments" / "2026-11-13_fusion_layer_ablation" / "data"
C = 1e-2


def L(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).ravel()
    return logit((rankdata(v) - 0.5) / len(v))


def main() -> None:
    f1 = EXP / "results" / "nat1" / "oof_1.npy"
    if not f1.exists():
        raise SystemExit(f"missing {f1}: train fold 1 first")

    man = pd.read_csv(BANK / "manifest.csv")
    names = man["name"].tolist()
    y = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "train.csv", usecols=["is_fraud"])["is_fraud"].to_numpy(np.int8)
    folds = [v for _, v in StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y)]
    i0, i1 = folds[0], folds[1]

    cols = []
    for n in names:
        cols.append(L(np.load(BANK / f"oof_{n}.npy").ravel()))
    cols.append(L(np.load(ROOT / "experiments" / "2026-11-11_lm_ladder_095346" / "data" / "mega" / "lm_oof.npy").ravel()))
    X = np.column_stack(cols).astype(np.float32)          # 71 public members

    ll0 = np.load(EXP / "results" / "nat1" / "oof_0.npy")
    ll1 = np.load(f1)
    ours0 = logsumexp(ll0[:, :, 1], axis=1) - logsumexp(ll0[:, :, 0], axis=1)
    ours1 = logsumexp(ll1[:, :, 1], axis=1) - logsumexp(ll1[:, :, 0], axis=1)
    # rank over the union of both folds so the column is on one scale for fit and score
    ours_z = L(np.concatenate([ours0, ours1]))

    def fit_score(Xtr, ytr, Xte):
        clf = LogisticRegression(C=C, max_iter=4000, solver="lbfgs")
        clf.fit(Xtr, ytr)
        return clf.decision_function(Xte), clf.coef_.ravel()

    # both directions: fold 0 trains / fold 1 scores, and the reverse
    directions = {}
    for tr_f, te_f in ((0, 1), (1, 0)):
        i_tr, i_te = folds[tr_f], folds[te_f]
        s71, _ = fit_score(X[i_tr], y[i_tr], X[i_te])
        auc71 = float(roc_auc_score(y[i_te], s71))
        z_tr = L(ours0) if tr_f == 0 else L(ours1)
        z_te = L(ours1) if tr_f == 0 else L(ours0)
        Ztr = np.column_stack([X[i_tr], z_tr]).astype(np.float32)
        Zte = np.column_stack([X[i_te], z_te]).astype(np.float32)
        s72, coef = fit_score(Ztr, y[i_tr], Zte)
        auc72 = float(roc_auc_score(y[i_te], s72))
        directions[f"fit{tr_f}_score{te_f}"] = {
            "auc_71": auc71,
            "auc_72": auc72,
            "delta": auc72 - auc71,
            "our_lm_coefficient": float(coef[-1]),
            "own_lm_auc_scored_fold": float(roc_auc_score(y[i_te], z_te)),
        }
        print(f"fit {tr_f} -> score {te_f}: {auc71:.9f} -> {auc72:.9f}  delta {auc72 - auc71:+.7f}")

    deltas = [d["delta"] for d in directions.values()]
    out = {
        "design": "stacker fitted on one fold, scored on the other, both directions",
        "coefficient": C,
        "public_members": len(names) + 1,
        "gate_threshold": 5e-5,
        "directions": directions,
        "mean_delta": float(np.mean(deltas)),
        "directions_passing_gate": int(sum(d >= 5e-5 for d in deltas)),
        "lm_own_auc": {
            "fold0_bayes": float(roc_auc_score(y[i0], ours0)),
            "fold1_bayes": float(roc_auc_score(y[i1], ours1)),
        },
        "limits": [
            "two usable folds; each fitting set is 139,992 rows",
            "public member OOFs are stacked-OOF, not fully nested",
            "a positive delta here does not transfer to the 0.95347 ladder, which is a test-only file",
        ],
    }
    (EXP / "results" / "nat1" / "refit_our_lm.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
