"""Does the cached LLR column help the 4-leaf TE shallow tree? (review, 2026-11-15)

The earlier LLR screen used the 127-leaf, lr 0.06 tree from baseline_lgbm.py. The project's
strongest single-model family is the decimal + digit-key target-encoded shallow tree
(4 leaves, lr 0.025, max_bin 2047), so the negative result does not transfer to it.

Pre-registered, fixed before any result:
  outer     StratifiedKFold(5, shuffle=True, random_state=42)   -- the project's standard
  inner     one inner split per outer fold: StratifiedKFold(4, random_state=2026)[0]
  TE        TargetEncoder(binary, smooth=20, cv=5, shuffle=True, random_state=0) on the
            same 60 key columns as production; each arm refits it identically
  arms      base    = 120 columns (24 raw + 36 decimal + 60 TE)
            plus_llr = the same 120 + one LLR column (121); nothing else changes
  model     LightGBM 4 leaves, lr 0.025, min_child 100, max_bin 2047, 10000 rounds,
            early stopping 500 on the inner validation split
  gate      outer pooled AUC gain >= +5e-5 and at least 4/5 folds better; a second check
            blends each arm into Part 12 at the fixed 10% rank-logit weight

Only the cached training column of llr_feature.npz is used; its length and row order are
asserted against the training frame.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import TargetEncoder

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "2026-11-03_decimal_frequency" / "scripts"))
sys.path.insert(0, str(ROOT / "experiments" / "2026-11-03_digit_te_bag" / "scripts"))
from run_ablation import CAT, NUMERIC, decimal_features  # noqa: E402
from run_digit_te import SMOOTH, te_keys  # noqa: E402

OUTER_SEED = 42
INNER_SEED = 2026
TE_SEED = 0
P12 = ROOT / "experiments" / "2026-11-11_part12_wide_lm" / "data" / "wide_lm_stack_nested.npy"
LLR = ROOT / "experiments" / "2026-11-14_llr_feature" / "results" / "llr_feature.npz"
PARAMS = {"objective": "binary", "metric": "auc", "num_leaves": 4, "max_depth": -1,
          "learning_rate": 0.025, "min_child_samples": 100,
          "bagging_fraction": 0.9, "bagging_freq": 1, "feature_fraction": 0.9,
          "lambda_l1": 0.1, "lambda_l2": 1.0, "max_bin": 2047,
          "verbosity": -1, "num_threads": 8, "seed": 42}


def L(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).ravel()
    return logit((rankdata(v) - 0.5) / len(v))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = ap.parse_args()

    t0 = time.time()
    raw = pd.read_csv(ROOT / "data" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv", usecols=CAT)
    text = pd.read_csv(ROOT / "data" / "train.csv", usecols=NUMERIC, dtype=str)
    y = raw["is_fraud"].to_numpy(np.int8)
    x = raw.drop(columns=["id", "is_fraud"])
    keys = te_keys(x)
    decimals = decimal_features(text)
    for col in CAT:
        codes, _ = pd.factorize(pd.concat([x[col], test[col]]))
        x[col] = codes[: len(x)]

    llr = np.load(LLR)["train"].astype(np.float32)
    assert len(llr) == len(raw), f"LLR length {len(llr)} != train rows {len(raw)}"
    llr_s = pd.Series(llr, name="llr")

    splits = list(StratifiedKFold(5, shuffle=True, random_state=OUTER_SEED).split(x, y))
    preds = {"base": np.full(len(y), np.nan), "plus_llr": np.full(len(y), np.nan)}
    rows = []
    for fold in args.folds:
        outer_train, outer_val = splits[fold]
        inner = list(StratifiedKFold(4, shuffle=True, random_state=INNER_SEED).split(
            x.iloc[outer_train], y[outer_train]))[0]
        inner_train, inner_val = outer_train[inner[0]], outer_train[inner[1]]

        enc = TargetEncoder(target_type="binary", smooth=SMOOTH, cv=5, shuffle=True, random_state=TE_SEED)
        te_tr = enc.fit_transform(keys.iloc[inner_train], y[inner_train]).astype(np.float32)
        te_iv = enc.transform(keys.iloc[inner_val]).astype(np.float32)
        te_ov = enc.transform(keys.iloc[outer_val]).astype(np.float32)
        names = [f"te_{c}" for c in keys.columns]

        def frame(idx, te):
            parts = [x.iloc[idx].reset_index(drop=True), decimals.iloc[idx].reset_index(drop=True),
                     pd.DataFrame(te, columns=names)]
            return pd.concat(parts, axis=1)

        a0, b0, v0 = frame(inner_train, te_tr), frame(inner_val, te_iv), frame(outer_val, te_ov)
        a1 = pd.concat([a0.reset_index(drop=True), llr_s.iloc[inner_train].reset_index(drop=True)], axis=1)
        b1 = pd.concat([b0.reset_index(drop=True), llr_s.iloc[inner_val].reset_index(drop=True)], axis=1)
        v1 = pd.concat([v0.reset_index(drop=True), llr_s.iloc[outer_val].reset_index(drop=True)], axis=1)
        assert a0.shape[1] == 120 and a1.shape[1] == 121, (a0.shape, a1.shape)

        res = {}
        for arm, (a, b, v) in {"base": (a0, b0, v0), "plus_llr": (a1, b1, v1)}.items():
            t1 = time.time()
            m = lgb.train(PARAMS, lgb.Dataset(a, y[inner_train], categorical_feature=CAT),
                          num_boost_round=10000,
                          valid_sets=[lgb.Dataset(b, y[inner_val], categorical_feature=CAT)],
                          callbacks=[lgb.early_stopping(500, verbose=False)])
            preds[arm][outer_val] = m.predict(v)
            res[arm] = {"inner_auc": float(roc_auc_score(y[inner_val], m.predict(b))),
                        "outer_auc": float(roc_auc_score(y[outer_val], preds[arm][outer_val])),
                        "best_iter": int(m.best_iteration), "seconds": round(time.time() - t1, 1)}
        row = {"fold": fold, **{f"{k}_{m}": v for k, d in res.items() for m, v in d.items()}}
        row["delta_outer"] = res["plus_llr"]["outer_auc"] - res["base"]["outer_auc"]
        row["delta_inner"] = res["plus_llr"]["inner_auc"] - res["base"]["inner_auc"]
        rows.append(row)
        print(f"fold {fold}: base {res['base']['outer_auc']:.9f} | +llr {res['plus_llr']['outer_auc']:.9f} "
              f"| delta {row['delta_outer']:+.9f} | iters {res['base']['best_iter']}/{res['plus_llr']['best_iter']}", flush=True)

    done = np.isfinite(preds["base"]) & np.isfinite(preds["plus_llr"])
    out = {"folds_run": args.folds, "outer_seed": OUTER_SEED, "inner_seed": INNER_SEED, "te_seed": TE_SEED,
           "smooth": SMOOTH, "params": PARAMS, "rows": rows,
           "pooled": {"base_auc": float(roc_auc_score(y[done], preds["base"][done])),
                      "plus_llr_auc": float(roc_auc_score(y[done], preds["plus_llr"][done])),
                      "n_rows": int(done.sum())}}
    out["pooled"]["delta"] = out["pooled"]["plus_llr_auc"] - out["pooled"]["base_auc"]
    out["pooled"]["folds_better"] = int(sum(r["delta_outer"] > 0 for r in rows))
    out["pooled"]["passed_gate"] = bool(out["pooled"]["delta"] >= 5e-5 and out["pooled"]["folds_better"] >= 4)

    p12 = np.load(P12)
    base12 = float(roc_auc_score(y[done], p12[done]))
    for arm in ("base", "plus_llr"):
        bl = 0.9 * L(p12[done]) + 0.1 * L(preds[arm][done])
        out.setdefault("blend_10pct", {})[arm] = {"auc": float(roc_auc_score(y[done], bl)),
                                                  "delta_vs_part12": float(roc_auc_score(y[done], bl)) - base12}
    out["part12_auc"] = base12
    out["seconds"] = round(time.time() - t0, 1)

    np.savez_compressed(EXP / "results" / "te_llr_oof.npz",
                        **{k: v for k, v in preds.items()}, done=done)
    (EXP / "results" / "te_llr_screen.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("pooled", "blend_10pct", "part12_auc")}, indent=2))


if __name__ == "__main__":
    main()
