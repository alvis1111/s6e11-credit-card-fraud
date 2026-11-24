"""Single-fold gate for the Digit Transformer pilot (fold 0 of the seed-42 split).

Reference = the current private-leaderboard primary, L(K1) + 0.15*(L(v5) - L(v28)), rebuilt from
the archived OOF vectors with hashes/ids asserted. Fusion is the single pre-registered recipe
0.9*L(reference) + 0.1*L(digit), L = within-fold rank-logit.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

EXP = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[3]
SRC = Path(r"C:/Users/GEM07/Documents/Codex/2026-11-01/https-www-kaggle-com-competitions-playground/outputs/evidence_review_2026-11-18")
W_REF = 0.15
W_DIGIT = 0.10
GATE_AUC = 0.9450
GATE_CORR = 0.995
GATE_DELTA = 1.0e-4


def L(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).ravel()
    return logit(np.clip((rankdata(v) - 0.5) / len(v), 1e-7, 1 - 1e-7))


def main() -> None:
    y = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "train.csv", usecols=["id", "is_fraud"])
    yv = y.is_fraud.to_numpy()
    k1 = np.load(ROOT / "experiments" / "2026-11-17_cv_replay_audit" / "results" / "K1_O.npy")
    v5 = pd.read_csv(SRC / "v5" / "oof_preds.csv")
    v28 = pd.read_csv(SRC / "v28" / "oof_preds.csv")
    assert len(k1) == len(v5) == len(v28) == len(yv)
    assert (v5.id.to_numpy() == np.arange(len(v5))).all() and (v28.id.to_numpy() == np.arange(len(v28))).all()
    base_auc = float(roc_auc_score(yv, k1))
    assert abs(base_auc - 0.9526642487) < 5e-10, base_auc
    ref = L(k1) + W_REF * (L(v5.is_fraud.to_numpy()) - L(v28.is_fraud.to_numpy()))
    ref_auc = float(roc_auc_score(yv, ref))
    assert abs(ref_auc - 0.9527175532) < 5e-10, ref_auc

    splits = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(yv)), yv))
    _, va = splits[0]
    pack = np.load(EXP / "results" / "fold0_oof.npz")
    assert np.array_equal(pack["val_idx"], va), "digit predictions are not on fold 0 of the seed-42 split"
    digit = pack["val_logit"].astype(np.float64)
    yy = yv[va]

    ref_fold = ref[va]
    auc_ref = float(roc_auc_score(yy, ref_fold))
    auc_dig = float(roc_auc_score(yy, digit))
    both = np.column_stack([ref_fold, digit])
    order = np.argsort(both[:, 0])
    rho = float(spearmanr(ref_fold, digit).statistic)

    blend = 0.9 * L(ref_fold) + 0.1 * L(digit)
    auc_blend = float(roc_auc_score(yy, blend))
    delta = auc_blend - auc_ref

    gates = {"own_auc_ge_0.9450": auc_dig >= GATE_AUC,
             "spearman_lt_0.995": rho < GATE_CORR,
             "blend_delta_ge_1e-4": delta >= GATE_DELTA}
    out = {"fold": 0, "rows": int(len(va)), "pos_rate": float(yy.mean()),
           "reference": {"auc_fold0": auc_ref, "recipe": "L(K1)+0.15*(L(v5)-L(v28))",
                         "full_oof_auc": ref_auc, "k1_full_oof_auc": base_auc},
           "digit_transformer": {"auc_fold0": auc_dig, "best_inner_auc": json.loads((EXP / "results" / "fold0_summary.json").read_text(encoding="utf-8"))["best_inner_auc"]},
           "complementarity": {"spearman": rho, "pearson": float(np.corrcoef(ref_fold, digit)[0, 1])},
           "fusion": {"weights": {"reference": 0.9, "digit": 0.1}, "auc_fold0": auc_blend,
                      "delta_vs_reference": delta},
           "gates": gates, "passed": bool(all(gates.values()))}
    (EXP / "results" / "fold0_eval.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    _ = order


if __name__ == "__main__":
    main()
