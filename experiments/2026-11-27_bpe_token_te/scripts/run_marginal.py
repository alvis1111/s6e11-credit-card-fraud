"""Marginal test: does BPE-k1 TE add anything ON TOP of our production digit-TE family?

M  = base + decimal + TargetEncoder(te_keys)     [production digit-TE design, 120 features]
M+ = M + BPE k1 TE (6) + label-free counts (6)   [132 features]
Same folds / inner split / LGBM params; 10k round budget with early stopping.
Gate: paired delta >= +5e-5 on folds 0 and 1, same sign.
"""
import numpy as np, pandas as pd, lightgbm as lgb, sys, json, time
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import TargetEncoder
from transformers import AutoTokenizer

ROOT = Path(r"C:\Users\GEM07\OneDrive\Desktop\s6e11-credit-card-fraud")
EXP = ROOT / "experiments" / "2026-11-27_bpe_token_te"
sys.path.insert(0, str(ROOT / "experiments" / "2026-11-03_decimal_frequency" / "scripts"))
sys.path.insert(0, str(ROOT / "experiments" / "2026-11-03_digit_te_bag" / "scripts"))
sys.path.insert(0, str(EXP / "scripts"))
from run_ablation import CAT, NUMERIC, decimal_features
from run_digit_te import te_keys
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
dec = decimal_features(text_tr)

x = base.drop(columns=["id", "is_fraud"]).copy()
for col in CAT:
    codes, _ = pd.factorize(pd.concat([x[col], test[col]]))
    x[col] = codes[: len(x)]
keys = te_keys(x)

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
    enc = TargetEncoder(target_type="binary", smooth=SMOOTH, cv=5, shuffle=True, random_state=2026)
    a_te = enc.fit_transform(keys.iloc[tr], y[tr]).astype(np.float32)
    b_te = enc.transform(keys.iloc[va]).astype(np.float32)
    v_te = enc.transform(keys.iloc[outer_val]).astype(np.float32)
    names = [f"te_{c}" for c in keys.columns]
    bfeat = {}
    for col, d in bpe.items():
        bfeat[f"{col}__L1te"] = rs.te_feature(d["k1"], y, tr)
        bfeat[f"{col}__cnt"] = d["cnt"]
    def frame(idx, te):
        return pd.concat([x.iloc[idx].reset_index(drop=True),
                          dec.iloc[idx].reset_index(drop=True),
                          pd.DataFrame(te, columns=names)], axis=1)
    A_tr, A_va, A_ov = frame(tr, a_te), frame(va, b_te), frame(outer_val, v_te)
    B_tr = pd.concat([A_tr, pd.DataFrame(bfeat).iloc[tr].reset_index(drop=True)], axis=1)
    B_va = pd.concat([A_va, pd.DataFrame(bfeat).iloc[va].reset_index(drop=True)], axis=1)
    B_ov = pd.concat([A_ov, pd.DataFrame(bfeat).iloc[outer_val].reset_index(drop=True)], axis=1)
    for cfg, (Xtr, Xva, Xov) in (("M", (A_tr, A_va, A_ov)), ("M+", (B_tr, B_va, B_ov))):
        t0 = time.time()
        m = lgb.train(params, lgb.Dataset(Xtr, y[tr], categorical_feature=CAT), num_boost_round=ROUNDS,
                      valid_sets=[lgb.Dataset(Xva, y[va], categorical_feature=CAT)],
                      callbacks=[lgb.early_stopping(EARLY, verbose=False)])
        po = m.predict(Xov)
        r = dict(fold=outer, cfg=cfg, nfeat=int(Xtr.shape[1]), best_iter=int(m.best_iteration),
                 inner=float(roc_auc_score(y[va], m.predict(Xva))),
                 outer_auc=float(roc_auc_score(y[outer_val], po)), sec=round(time.time() - t0))
        rows.append(r); print("RES " + json.dumps(r), flush=True)
        np.savez_compressed(EXP / "results" / f"marginal_outer{outer}_{cfg.replace('+','plus')}.npz",
                            outer_index=outer_val, outer_pred=po)
    del a_te, b_te, v_te
pd.DataFrame(rows).to_csv(EXP / "results" / "marginal_summary.csv", index=False)
df = pd.DataFrame(rows)
for f in (0, 1):
    s = df[df.fold == f].set_index("cfg").outer_auc
    if set(s.index) >= {"M", "M+"}:
        print(f"fold{f} M+ - M = {s['M+'] - s['M']:+.6e}")
