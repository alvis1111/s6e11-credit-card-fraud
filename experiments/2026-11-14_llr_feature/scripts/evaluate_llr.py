"""Evaluate the original-data LM likelihood ratio as a tree feature and as a Part 12 member.

Two pre-registered comparisons, same seed-42 folds as every other experiment here:

  1. tree     LightGBM with the project's baseline feature set and parameters
              base        : 24 raw columns + the 9 engineered ratios from baseline_lgbm.py
              base + llr  : the same plus the one likelihood-ratio column
     question: does the column add anything a tree can use?
  2. member   fixed 10% rank-logit blend into Part 12
              L(p12) + 0.10*(L(x) - L(p12)) for x = llr alone and x = tree+llr OOF
     question: does the column add to the strongest OOF object we have?

Gate (unchanged): pooled AUC gain >= +5e-5 and at least 4/5 folds better.
The tree is also checked for the LLR's own AUC on the full training split.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

import lightgbm as lgb

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
FEAT = EXP / "results" / "llr_feature.npz"
P12 = ROOT / "experiments" / "2026-11-11_part12_wide_lm" / "data" / "wide_lm_stack_nested.npy"
CAT_COLS = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
PARAMS = dict(objective="binary", metric="auc", boosting="gbdt",
              learning_rate=0.06, num_leaves=127, min_child_samples=60,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
              reg_alpha=0.1, reg_lambda=1.0, n_jobs=-1, seed=42, verbosity=-1)


def L(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).ravel()
    return logit((rankdata(v) - 0.5) / len(v))


def feature_frame(tr: pd.DataFrame, te: pd.DataFrame) -> pd.DataFrame:
    tr = tr.copy()
    tr["log_amount"] = np.log1p(tr["amount_usd"])
    tr["log_balance"] = np.log1p(tr["account_balance_usd"])
    tr["amount_balance_ratio"] = tr["amount_usd"] / (tr["account_balance_usd"] + 1.0)
    tr["amount_x_velocity"] = tr["amount_usd"] * tr["velocity_score"]
    tr["amount_x_txn24h"] = tr["amount_usd"] * tr["txn_count_last_24h"]
    tr["risk_x_velocity"] = tr["merchant_risk_score"] * tr["velocity_score"]
    tr["risk_x_amount"] = tr["merchant_risk_score"] * tr["amount_usd"]
    tr["dist_x_velocity"] = tr["distance_from_home_km"] * tr["velocity_score"]
    for c in CAT_COLS:
        codes, _ = pd.factorize(pd.concat([tr[c], te[c]], axis=0))
        tr[c] = codes[:len(tr)]
    return tr


def run_tree(X: pd.DataFrame, y: np.ndarray, folds) -> tuple[np.ndarray, list[float]]:
    oof = np.zeros(len(y))
    per = []
    for tr_idx, va_idx in folds:
        dtr = lgb.Dataset(X.iloc[tr_idx], y[tr_idx], categorical_feature=CAT_COLS)
        dva = lgb.Dataset(X.iloc[va_idx], y[va_idx], categorical_feature=CAT_COLS)
        model = lgb.train(PARAMS, dtr, num_boost_round=3000, valid_sets=[dva],
                          callbacks=[lgb.early_stopping(200, verbose=False)])
        oof[va_idx] = model.predict(X.iloc[va_idx], num_iteration=model.best_iteration)
        per.append(float(roc_auc_score(y[va_idx], oof[va_idx])))
    return oof, per


def main() -> None:
    tr = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "train.csv")
    te = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "test.csv", usecols=["id"] + CAT_COLS + [
        "amount_usd", "account_balance_usd", "velocity_score", "txn_count_last_24h",
        "merchant_risk_score", "distance_from_home_km"])
    y = tr["is_fraud"].to_numpy(np.int8)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))
    vas = [va for _, va in folds]

    z = np.load(FEAT)
    llr_tr = z["train"].astype(np.float64)
    assert len(llr_tr) == len(y)
    base = feature_frame(tr, te)
    drop = ["id", "is_fraud"]
    F0 = [c for c in base.columns if c not in drop]
    Xb = base[F0]
    Xl = Xb.copy()
    Xl["llr"] = llr_tr

    out = {"llr": {"auc_full_train": float(roc_auc_score(y, llr_tr)),
                   "checkpoint_sha256": str(z["checkpoint_sha256"]), "k_orders": int(z["k"]),
                   "prior": float(z["prior"])}}
    print(f"LLR alone AUC on all 699,960 train rows: {out['llr']['auc_full_train']:.6f}")

    oof_b, per_b = run_tree(Xb, y, folds)
    auc_b = float(roc_auc_score(y, oof_b))
    print(f"tree base        {auc_b:.9f}  folds " + " ".join(f"{v:.6f}" for v in per_b))

    oof_l, per_l = run_tree(Xl, y, folds)
    auc_l = float(roc_auc_score(y, oof_l))
    print(f"tree base+llr    {auc_l:.9f}  folds " + " ".join(f"{v:.6f}" for v in per_l))

    out["tree"] = {"base_auc": auc_b, "plus_llr_auc": auc_l, "delta": auc_l - auc_b,
                   "base_per_fold": per_b, "plus_llr_per_fold": per_l,
                   "folds_better": int(sum(a > b for a, b in zip(per_l, per_b))),
                   "llr_importance_rank": None}

    p12 = np.load(P12)
    base12 = float(roc_auc_score(y, p12))
    base12_folds = [float(roc_auc_score(y[v], p12[v])) for v in vas]
    out["part12"] = base12

    blends = {}
    for name, member in (("llr", llr_tr), ("tree_plus_llr", oof_l)):
        bl = 0.9 * L(p12) + 0.1 * L(member)
        auc = float(roc_auc_score(y, bl))
        per = [float(roc_auc_score(y[v], bl[v])) for v in vas]
        better = int(sum(a > b for a, b in zip(per, base12_folds)))
        blends[name] = {"auc": auc, "delta_vs_part12": auc - base12, "folds_better": better,
                        "passed_gate": bool(auc - base12 >= 5e-5 and better >= 4)}
        print(f"10% {name:14s} {auc:.9f}  delta {auc - base12:+.9f}  folds {better}/5")
    out["blend_10pct"] = blends

    np.save(EXP / "results" / "tree_oof.npy", np.column_stack([oof_b, oof_l]))
    (EXP / "results" / "evaluate_llr.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
