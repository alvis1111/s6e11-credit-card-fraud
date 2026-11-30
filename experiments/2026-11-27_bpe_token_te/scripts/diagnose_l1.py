"""Corrected L1-only BPE test: TE fitted on INNER TRAIN only (no leakage)."""
import numpy as np, pandas as pd, lightgbm as lgb, sys
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from transformers import AutoTokenizer

ROOT = Path(r"C:\Users\GEM07\OneDrive\Desktop\s6e11-credit-card-fraud")
sys.path.insert(0, str(ROOT / "experiments" / "2026-11-03_decimal_frequency" / "scripts"))
sys.path.insert(0, str(ROOT / "experiments" / "2026-11-27_bpe_token_te" / "scripts"))
from run_ablation import CAT, NUMERIC, decimal_features
import run_screen as rs
from run_screen import build_bpe

y = pd.read_csv(ROOT / "data" / "train.csv", usecols=["is_fraud"]).is_fraud.to_numpy(np.int8)
text_tr = pd.read_csv(ROOT / "data" / "train.csv", usecols=NUMERIC, dtype=str)
text_te = pd.read_csv(ROOT / "data" / "test.csv", usecols=NUMERIC, dtype=str)
base = pd.read_csv(ROOT / "data" / "train.csv")
test = pd.read_csv(ROOT / "data" / "test.csv")
tok = AutoTokenizer.from_pretrained("gpt2")
bpe = build_bpe(text_tr, text_te, tok)

x = base.drop(columns=["id", "is_fraud"]).copy()
for col in CAT:
    codes, _ = pd.factorize(pd.concat([x[col], test[col]]))
    x[col] = codes[: len(x)]

splits = list(StratifiedKFold(5, shuffle=True, random_state=314159).split(np.zeros(len(y)), y))
params = {"objective": "binary", "metric": "auc", "num_leaves": 3, "max_depth": 2, "learning_rate": 0.015,
          "min_child_samples": 20, "bagging_fraction": 0.9, "bagging_freq": 1, "feature_fraction": 0.9,
          "lambda_l1": 0.1, "lambda_l2": 1.0, "max_bin": 2047, "verbosity": -1, "num_threads": 8, "seed": 42}

def fit(X, tr, va, outer_val):
    m = lgb.train(params, lgb.Dataset(X.iloc[tr], y[tr], categorical_feature=CAT), num_boost_round=4000,
                  valid_sets=[lgb.Dataset(X.iloc[va], y[va], categorical_feature=CAT)],
                  callbacks=[lgb.early_stopping(150, verbose=False)])
    return (roc_auc_score(y[va], m.predict(X.iloc[va])),
            roc_auc_score(y[outer_val], m.predict(X.iloc[outer_val])), m.best_iteration)

for smooth in (20.0, 100.0):
    rs.SMOOTH = smooth
    for outer in (0, 1):
        outer_train, outer_val = splits[outer]
        inner = list(StratifiedKFold(4, shuffle=True, random_state=42).split(
            np.zeros(len(outer_train)), y[outer_train]))
        it, iv = inner[0]
        tr, va = outer_train[it], outer_train[iv]
        feat = {}
        for col, d in bpe.items():
            feat[f"{col}__L1te"] = rs.te_feature(d["k1"], y, tr)   # mask = inner train only
            feat[f"{col}__cnt"] = d["cnt"]
        X = pd.concat([x, pd.DataFrame(feat)], axis=1)
        i_auc, o_auc, bi = fit(X, tr, va, outer_val)
        print(f"smooth={smooth:5.0f} outer={outer} L1-only: inner={i_auc:.6f} outer={o_auc:.6f} iter={bi}",
              flush=True)
