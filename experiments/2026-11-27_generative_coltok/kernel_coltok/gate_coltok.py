"""Fold-0 gate for the corrected column-token member, computed locally.

Gate frozen in the experiment README before the run:
  1. single AUC >= 0.9500 on fold 0
  2. 0.9*L(main) + 0.1*L(member) must beat the pick's own fold-0 AUC 0.9518069202015349
Both required; then folds 1-4 under the usual +5e-5 / >=4/5 rule.

Scoring convention copied from the Qwen gate so numbers are comparable:
L(x) = logit of rank-normalised x; the pick is rebuilt exactly as in
`2026-11-23_qwen_digit_target_first/evaluate_gate.py`.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(r"C:\Users\GEM07\OneDrive\Desktop\s6e11-credit-card-fraud")
EXP = ROOT / "experiments"
OUT = EXP / "2026-11-27_generative_coltok" / "kernel_coltok" / "out"
PICK_POOLED = 0.9527723622444482
PICK_FOLD0 = 0.9518069202015349
W_MAIN, W_ALT = 0.10, 0.05


def logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def L(x):
    return logit((rankdata(x) - 0.5) / len(x))


def main_oof(train, folds):
    ids = train["id"].to_numpy()
    p = EXP / "2026-11-18_realmlp_v5_v28_transfer/data"
    v5 = pd.read_csv(p / "v5/oof_preds.csv")
    v28 = pd.read_csv(p / "v28/oof_preds.csv")
    k1 = np.load(EXP / "2026-11-17_cv_replay_audit/results/K1_O.npy", allow_pickle=False)
    old = L(k1) + 0.15 * (L(v5.is_fraud.to_numpy()) - L(v28.is_fraud.to_numpy()))
    wall = pd.read_csv(EXP / "2026-11-22_davut_wall_stack_blend/data/davut_wall/oof_wall_stack.csv",
                       usecols=["id", "fold", "stack_all"])
    assert np.array_equal(wall.id.to_numpy(), ids) and np.array_equal(wall.fold.to_numpy(), folds)
    return 0.65 * L(old) + 0.35 * L(wall.stack_all.to_numpy())


def main():
    train = pd.read_csv(ROOT / "data/playground-series-s6e11/train.csv", usecols=["id", "is_fraud"])
    y_all = train.is_fraud.to_numpy()
    folds = np.empty(len(train), dtype=int)
    for f, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42)
                                .split(train[["id"]], y_all)):
        folds[va] = f

    m_all = main_oof(train, folds)
    pooled = roc_auc_score(y_all, m_all)
    print(f"pick pooled {pooled:.16f} (expect {PICK_POOLED:.16f})")
    assert abs(pooled - PICK_POOLED) < 1e-9

    z = np.load(OUT / "fold0_scores.npz", allow_pickle=True)
    sid = z["id"].astype(np.int64)
    pos = pd.Series(np.arange(len(train)), index=train.id.to_numpy()).loc[sid].to_numpy()
    y, m, d = y_all[pos], m_all[pos], z["score"]
    assert np.array_equal(folds[pos], np.zeros(len(pos), dtype=int)), "scores are not fold 0"
    assert np.array_equal(z["y"], y)

    standalone = float(roc_auc_score(y, d))
    base_auc = float(roc_auc_score(y, m))
    rho = float(spearmanr(m, d).statistic)
    print(f"rows {len(y)} fraud {int(y.sum())}  single {standalone:.9f}  base {base_auc:.16f}  rho {rho:.4f}")
    assert abs(base_auc - PICK_FOLD0) < 1e-9

    out = {"val_rows": int(len(y)), "fraud": int(y.sum()), "auc_member": standalone,
           "auc_main_fold0": base_auc, "spearman": rho, "w": {}, "subfolds": {}}
    for w in (W_MAIN, W_ALT):
        blend = (1 - w) * m + w * L(d)
        a = float(roc_auc_score(y, blend))
        out["w"][str(w)] = {"auc": a, "delta": a - base_auc}
        print(f"  w={w:.2f}  {a:.9f}  delta {a - base_auc:+.3e}")

    deltas = []
    for _, sv in StratifiedKFold(5, shuffle=True, random_state=777).split(m.reshape(-1, 1), y):
        mb, db, yb = m[sv], d[sv], y[sv]
        b0 = roc_auc_score(yb, mb)
        b1 = roc_auc_score(yb, (1 - W_MAIN) * mb + W_MAIN * L(db))
        deltas.append(b1 - b0)
    out["subfolds"] = {"deltas": [float(x) for x in deltas],
                       "positive": int(sum(x > 0 for x in deltas))}
    print(f"  subfolds positive {out['subfolds']['positive']}/5  "
          f"{['%+.1e' % x for x in deltas]}")

    out["gate"] = {
        "single_ge_0.9500": bool(standalone >= 0.9500),
        "blend_w0.10_positive": bool(out["w"][str(W_MAIN)]["delta"] > 0),
    }
    out["passed"] = all(out["gate"].values())
    out["decision"] = "advance to folds 1-4" if out["passed"] else "close route"
    (OUT / "gate.json").write_text(pd.Series(out).to_json(indent=2), encoding="utf-8")
    print(pd.Series(out).to_json(indent=2))


if __name__ == "__main__":
    main()
