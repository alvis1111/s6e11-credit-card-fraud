"""Why did BPE hurt? Single-feature AUCs + a low-cardinality-only retrain."""
import numpy as np, pandas as pd, lightgbm as lgb, sys, time
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from transformers import AutoTokenizer

ROOT = Path(r"C:\Users\GEM07\OneDrive\Desktop\s6e11-credit-card-fraud")
sys.path.insert(0, str(ROOT / "experiments" / "2026-11-03_decimal_frequency" / "scripts"))
sys.path.insert(0, str(ROOT / "experiments" / "2026-11-27_bpe_token_te" / "scripts"))
from run_ablation import CAT, NUMERIC, decimal_features
from run_screen import build_bpe, te_feature

y = pd.read_csv(ROOT / "data" / "train.csv", usecols=["is_fraud"]).is_fraud.to_numpy(np.int8)
text_tr = pd.read_csv(ROOT / "data" / "train.csv", usecols=NUMERIC, dtype=str)
text_te = pd.read_csv(ROOT / "data" / "test.csv", usecols=NUMERIC, dtype=str)
dec = decimal_features(text_tr)
tok = AutoTokenizer.from_pretrained("gpt2")
bpe = build_bpe(text_tr, text_te, tok)

splits = list(StratifiedKFold(5, shuffle=True, random_state=314159).split(np.zeros(len(y)), y))
outer_train, outer_val = splits[0]

print("== single-feature AUC on outer_train (18 BPE TE vs decimal)")
rows = []
for col, d in bpe.items():
    for key in ("k1", "k2", "k3"):
        v = te_feature(d[key], y, outer_train)[outer_train]
        rows.append(dict(feature=f"{col}__{key}", kind="bpe",
                         auc=roc_auc_score(y[outer_train], v), nuniq=int(len(np.unique(d[key][outer_train])))))
for c in dec.columns[:12]:
    vv = dec[c].to_numpy()[outer_train]
    rows.append(dict(feature=c, kind="decimal", auc=roc_auc_score(y[outer_train], vv),
                     nuniq=int(len(np.unique(vv)))))
df = pd.DataFrame(rows).sort_values("auc", ascending=False)
print(df.to_string(index=False, float_format=lambda v: f"{v:.5f}"))
df.to_csv(ROOT / "experiments" / "2026-11-27_bpe_token_te" / "results" / "single_feature_auc.csv", index=False)

# low-cardinality only: L1 keys + counts, smoothing 100
print("\n== retrain with L1-only keys (6 TE + 6 count), smoothing 100")
import run_screen as rs
rs.SMOOTH = 100.0
base = pd.read_csv(ROOT / "data" / "train.csv")
test = pd.read_csv(ROOT / "data" / "test.csv")
x = base.drop(columns=["id", "is_fraud"]).copy()
for col in CAT:
    codes, _ = pd.factorize(pd.concat([x[col], test[col]]))
    x[col] = codes[: len(x)]
feat = {}
for col, d in bpe.items():
    feat[f"{col}__L1te"] = rs.te_feature(d["k1"], y, outer_train)
    feat[f"{col}__cnt"] = d["cnt"]
X = pd.concat([x, pd.DataFrame(feat)], axis=1)
inner = list(StratifiedKFold(4, shuffle=True, random_state=42).split(np.zeros(len(outer_train)), y[outer_train]))
it, iv = inner[0]
tr, va = outer_train[it], outer_train[iv]
params = {"objective": "binary", "metric": "auc", "num_leaves": 3, "max_depth": 2, "learning_rate": 0.015,
          "min_child_samples": 20, "bagging_fraction": 0.9, "bagging_freq": 1, "feature_fraction": 0.9,
          "lambda_l1": 0.1, "lambda_l2": 1.0, "max_bin": 2047, "verbosity": -1, "num_threads": 8, "seed": 42}
m = lgb.train(params, lgb.Dataset(X.iloc[tr], y[tr], categorical_feature=CAT), num_boost_round=4000,
              valid_sets=[lgb.Dataset(X.iloc[va], y[va], categorical_feature=CAT)],
              callbacks=[lgb.early_stopping(150, verbose=False)])
po = m.predict(X.iloc[outer_val])
print(f"L1-only: best_iter={m.best_iteration} inner={roc_auc_score(y[va], m.predict(X.iloc[va])):.6f} "
      f"outer={roc_auc_score(y[outer_val], po):.6f}  ({X.shape[1]} features)")
