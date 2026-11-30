"""Fair head-to-head at a larger boosting budget: base vs base+L1-BPE-TE (same folds)."""
import numpy as np, pandas as pd, lightgbm as lgb, sys, json, time
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from transformers import AutoTokenizer

ROOT = Path(r"C:\Users\GEM07\OneDrive\Desktop\s6e11-credit-card-fraud")
EXP = ROOT / "experiments" / "2026-11-27_bpe_token_te"
sys.path.insert(0, str(ROOT / "experiments" / "2026-11-03_decimal_frequency" / "scripts"))
sys.path.insert(0, str(EXP / "scripts"))
from run_ablation import CAT, NUMERIC
import run_screen as rs
from run_screen import build_bpe

ROUNDS, EARLY, SMOOTH = 10000, 200, 20.0
rs.SMOOTH = SMOOTH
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

params = {"objective": "binary", "metric": "auc", "num_leaves": 3, "max_depth": 2, "learning_rate": 0.015,
          "min_child_samples": 20, "bagging_fraction": 0.9, "bagging_freq": 1, "feature_fraction": 0.9,
          "lambda_l1": 0.1, "lambda_l2": 1.0, "max_bin": 2047, "verbosity": -1, "num_threads": 8, "seed": 42}

splits = list(StratifiedKFold(5, shuffle=True, random_state=314159).split(np.zeros(len(y)), y))
rows = []
for outer in (0, 1):
    outer_train, outer_val = splits[outer]
    inner = list(StratifiedKFold(4, shuffle=True, random_state=42).split(
        np.zeros(len(outer_train)), y[outer_train]))
    it, iv = inner[0]
    tr, va = outer_train[it], outer_train[iv]
    feat = {}
    for col, d in bpe.items():
        feat[f"{col}__L1te"] = rs.te_feature(d["k1"], y, tr)
        feat[f"{col}__cnt"] = d["cnt"]
    for cfg, X in (("A", x), ("L1", pd.concat([x, pd.DataFrame(feat)], axis=1))):
        t0 = time.time()
        m = lgb.train(params, lgb.Dataset(X.iloc[tr], y[tr], categorical_feature=CAT), num_boost_round=ROUNDS,
                      valid_sets=[lgb.Dataset(X.iloc[va], y[va], categorical_feature=CAT)],
                      callbacks=[lgb.early_stopping(EARLY, verbose=False)])
        po = m.predict(X.iloc[outer_val])
        r = dict(fold=outer, cfg=cfg, nfeat=int(X.shape[1]), best_iter=int(m.best_iteration),
                 inner=float(roc_auc_score(y[va], m.predict(X.iloc[va]))),
                 outer_auc=float(roc_auc_score(y[outer_val], po)), sec=round(time.time() - t0))
        rows.append(r)
        print("RES " + json.dumps(r), flush=True)
        np.savez_compressed(EXP / "results" / f"cap10k_outer{outer}_{cfg}.npz",
                            outer_index=outer_val, outer_pred=po)
pd.DataFrame(rows).to_csv(EXP / "results" / "cap10k_summary.csv", index=False)
print(pd.DataFrame(rows).to_string(index=False))
