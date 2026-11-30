"""S6E11 screen: GPT-2 BPE token-group TE features (s6e9 20th/3rd recipe) vs decimal control.

Configs, same fold/inner split and same LGBM params as the project's decimal screens:
  A base             raw numeric + factorized categoricals
  B base+decimal     + decimal digit features (the previously proven family)
  C base+bpe         + BPE token keys (L1 / L2 / LAST x length) TE + label-free counts
  D base+decimal+bpe (does BPE add on top of decimal?)

Gate (pre-registered): on outer folds 0 and 1, paired delta of C - A (and D - B)
>= +5e-5 pooled and same sign on both folds before extending to 5 folds.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from transformers import AutoTokenizer

ROOT = Path(r"C:\Users\GEM07\OneDrive\Desktop\s6e11-credit-card-fraud")
EXP = ROOT / "experiments" / "2026-11-27_bpe_token_te"
(EXP / "results").mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "experiments" / "2026-11-03_decimal_frequency" / "scripts"))
from run_ablation import CAT, NUMERIC, decimal_features  # noqa: E402

SMOOTH = 20.0


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def build_bpe(text_tr: pd.DataFrame, text_te: pd.DataFrame, tok):
    """Return dict col -> dict of per-train-row key arrays + label-free counts + ntokens."""
    out = {}
    for col in NUMERIC:
        t0 = time.time()
        s_tr = text_tr[col].astype(str).to_numpy()
        s_te = text_te[col].astype(str).to_numpy()
        uni, inv = np.unique(np.concatenate([s_tr, s_te]), return_inverse=True)
        n_tr = len(s_tr)
        inv_tr = inv[:n_tr]
        cnt_all = np.bincount(inv, minlength=len(uni)).astype(np.float32)
        ids = tok([" " + s for s in uni.tolist()], add_special_tokens=False)["input_ids"]
        L = len(uni)
        k1 = np.zeros(L, np.int64); k2 = np.zeros(L, np.int64); k3 = np.zeros(L, np.int64)
        nt = np.zeros(L, np.float32)
        for i, seq in enumerate(ids):
            seq = seq[:8]
            m = len(seq); nt[i] = m
            k1[i] = seq[0]
            k2[i] = seq[0] * 50257 + (seq[1] if m > 1 else 0)
            k3[i] = seq[-1] * 16 + min(m, 15)
        out[col] = dict(k1=k1[inv_tr], k2=k2[inv_tr], k3=k3[inv_tr],
                        cnt=cnt_all[inv_tr], nt=nt[inv_tr])
        del ids, uni, inv
        log(f"  bpe {col}: uniq={L} {time.time()-t0:.1f}s")
    return out


def te_feature(keys: np.ndarray, y: np.ndarray, mask: np.ndarray):
    """Smoothed target mean fitted on mask rows only. Keys are dense-coded first
    (L2 keys are int64 combinations that can exceed 2e9)."""
    k = keys[mask]
    yy = y[mask]
    uniq, inv = np.unique(k, return_inverse=True)
    n = len(uniq)
    s = np.bincount(inv, weights=yy, minlength=n)
    c = np.bincount(inv, minlength=n)
    prior = yy.mean()
    enc = ((s + prior * SMOOTH) / (c + SMOOTH)).astype(np.float32)
    # map every row through the same dense coding, unseen keys fall to prior
    _, inv_all = np.unique(keys, return_inverse=True)  # not aligned with uniq above
    lut = np.full(len(np.unique(keys)), prior, np.float32)
    pos = np.searchsorted(np.unique(keys), uniq)
    lut[pos] = enc
    return lut[inv_all]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outer-folds", type=int, nargs="+", default=[0])
    ap.add_argument("--num-leaves", type=int, default=3)
    ap.add_argument("--lr", type=float, default=0.015)
    ap.add_argument("--rounds", type=int, default=4000)
    ap.add_argument("--early", type=int, default=150)
    ap.add_argument("--configs", nargs="+", default=["A", "B", "C", "D"])
    a = ap.parse_args()

    raw = pd.read_csv(ROOT / "data" / "train.csv")
    y = raw["is_fraud"].to_numpy(np.int8)
    x = raw.drop(columns=["id", "is_fraud"])
    text_tr = pd.read_csv(ROOT / "data" / "train.csv", usecols=NUMERIC, dtype=str)
    text_te = pd.read_csv(ROOT / "data" / "test.csv", usecols=NUMERIC, dtype=str)

    for col in CAT:
        codes, _ = pd.factorize(pd.concat([x[col], pd.read_csv(
            ROOT / "data" / "test.csv", usecols=[col])[col]]))
        x[col] = codes[: len(x)]

    dec = decimal_features(text_tr)
    tok = AutoTokenizer.from_pretrained("gpt2")
    log(f"base cols={x.shape[1]} decimal={dec.shape[1]} tok={len(tok)}")
    bpe = build_bpe(text_tr, text_te, tok)

    X = {}
    X["A"] = x.copy()
    X["B"] = pd.concat([x, dec], axis=1)
    bcols = {}
    for col, d in bpe.items():
        bcols[f"{col}__cnt"] = d["cnt"]; bcols[f"{col}__nt"] = d["nt"]
    X["C"] = pd.concat([x, pd.DataFrame(bcols)], axis=1)   # TE cols added per fold
    X["D"] = pd.concat([x, dec, pd.DataFrame(bcols)], axis=1)

    params = {
        "objective": "binary", "metric": "auc", "num_leaves": a.num_leaves, "max_depth": 2 if a.num_leaves <= 7 else -1,
        "learning_rate": a.lr, "min_child_samples": 20, "bagging_fraction": 0.9, "bagging_freq": 1,
        "feature_fraction": 0.9, "lambda_l1": 0.1, "lambda_l2": 1.0, "max_bin": 2047,
        "verbosity": -1, "num_threads": 8, "seed": 42,
    }

    results = []
    splits = list(StratifiedKFold(5, shuffle=True, random_state=314159).split(np.zeros(len(y)), y))
    for outer in a.outer_folds:
        outer_train, outer_val = splits[outer]
        inner = list(StratifiedKFold(4, shuffle=True, random_state=42).split(
            np.zeros(len(outer_train)), y[outer_train]))
        it, iv = inner[0]
        tr_idx = outer_train[it]; va_idx = outer_train[iv]
        masks = (tr_idx, va_idx, outer_val)
        te = {}
        for col, d in bpe.items():
            for key in ("k1", "k2", "k3"):
                te[f"{col}__{key}"] = te_feature(d[key], y, tr_idx)
        te_df = pd.DataFrame(te)
        for cfg in a.configs:
            if cfg in ("C", "D"):
                Xc = pd.concat([X[cfg], te_df], axis=1)
            else:
                Xc = X[cfg]
            cols = list(Xc.columns)
            t0 = time.time()
            ds = lgb.Dataset(Xc.iloc[tr_idx], y[tr_idx], categorical_feature=[c for c in CAT if c in cols])
            dv = lgb.Dataset(Xc.iloc[va_idx], y[va_idx], categorical_feature=[c for c in CAT if c in cols])
            m = lgb.train(params, ds, num_boost_round=a.rounds, valid_sets=[dv],
                          callbacks=[lgb.early_stopping(a.early, verbose=False)])
            pv = m.predict(Xc.iloc[va_idx]); po = m.predict(Xc.iloc[outer_val])
            r = dict(outer_fold=outer, config=cfg, n_features=len(cols), best_iter=int(m.best_iteration),
                     inner_auc=float(roc_auc_score(y[va_idx], pv)),
                     outer_auc=float(roc_auc_score(y[outer_val], po)),
                     seconds=round(time.time() - t0, 1))
            results.append(r)
            np.savez_compressed(EXP / "results" / f"outer{outer}_{cfg}.npz",
                                outer_index=outer_val, outer_pred=po, inner_index=va_idx, inner_pred=pv)
            log("RESULT " + json.dumps(r))
    (EXP / "results" / f"screen_folds{''.join(map(str,a.outer_folds))}.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8")

    # paired deltas on outer rows
    df = pd.DataFrame(results)
    log("\n=== paired deltas")
    for outer in a.outer_folds:
        s = df[df.outer_fold == outer].set_index("config").outer_auc
        line = {"outer": outer}
        for cand, ctrl in (("C", "A"), ("D", "B")):
            if cand in s and ctrl in s:
                line[f"{cand}-{ctrl}"] = round(float(s[cand] - s[ctrl]), 9)
        log(json.dumps(line))


if __name__ == "__main__":
    main()
