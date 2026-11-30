"""Screen #3: per-variable adversarial AUC -> drop the most divergent column(s) and retrain.

Step 1  per-column adversarial AUC: original 20k (label 1) vs competition train (label 0), 5-fold LGBM.
Step 2  member comparison on folds 0/1: full feature set vs full-minus-top1 vs full-minus-top2.
Gate (pre-registered): a dropped-column member is a candidate only if
    |AUC delta vs full| <= 5e-4  AND  residual Spearman with full <= 0.985
otherwise the route is rejected (a weaker, highly correlated member cannot add to a saturated pool).
"""
import numpy as np, pandas as pd, lightgbm as lgb, sys, json, time
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import TargetEncoder
from scipy.stats import spearmanr

ROOT = Path(r"C:\Users\GEM07\OneDrive\Desktop\s6e11-credit-card-fraud")
EXP = ROOT / "experiments" / "2026-11-27_adversarial_dropcol"
(EXP / "results").mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "experiments" / "2026-11-03_decimal_frequency" / "scripts"))
sys.path.insert(0, str(ROOT / "experiments" / "2026-11-03_digit_te_bag" / "scripts"))
from run_ablation import CAT, NUMERIC, decimal_features
from run_digit_te import te_keys


def log(m): print(f"{time.strftime('%H:%M:%S')} {m}", flush=True)


def per_column_adversarial(tr, org):
    cols = [c for c in tr.columns if c not in ("id", "is_fraud")]
    X = pd.concat([org[cols], tr[cols]], ignore_index=True)
    yadv = np.r_[np.ones(len(org), np.int8), np.zeros(len(tr), np.int8)]
    for c in CAT:
        codes, _ = pd.factorize(X[c]); X[c] = codes
    out = {}
    skf = StratifiedKFold(5, shuffle=True, random_state=42)
    p = {"objective": "binary", "metric": "auc", "num_leaves": 31, "learning_rate": 0.1,
         "min_child_samples": 50, "feature_fraction": 1.0, "verbosity": -1, "num_threads": 8, "seed": 42}
    for c in cols:
        d = X[[c]]
        aucs = []
        for tri, vai in skf.split(d, yadv):
            m = lgb.train(p, lgb.Dataset(d.iloc[tri], yadv[tri]), num_boost_round=200)
            aucs.append(roc_auc_score(yadv[vai], m.predict(d.iloc[vai])))
        out[c] = float(np.mean(aucs))
        log(f"  adv {c}: {out[c]:.4f}")
    return out


def main():
    tr = pd.read_csv(ROOT / "data" / "train.csv")
    te = pd.read_csv(ROOT / "data" / "test.csv")
    org = pd.read_csv(ROOT / "data" / "original" / "credit_card_fraud_2026.csv")
    y = tr.is_fraud.to_numpy(np.int8)

    adv = per_column_adversarial(tr, org)
    adv_sorted = dict(sorted(adv.items(), key=lambda kv: -kv[1]))
    log("top divergent: " + ", ".join(f"{k}={v:.3f}" for k, v in list(adv_sorted.items())[:5]))
    (EXP / "results" / "per_column_adversarial.json").write_text(json.dumps(adv_sorted, indent=2), encoding="utf-8")
    drops = [list(adv_sorted)[0], list(adv_sorted)[1]]

    x = tr.drop(columns=["id", "is_fraud"]).copy()
    for col in CAT:
        codes, _ = pd.factorize(pd.concat([x[col], te[col]]))
        x[col] = codes[: len(x)]
    keys = te_keys(x)
    dec = decimal_features(pd.read_csv(ROOT / "data" / "train.csv", usecols=NUMERIC, dtype=str))

    params = {"objective": "binary", "metric": "auc", "num_leaves": 3, "max_depth": 2, "learning_rate": 0.015,
              "min_child_samples": 20, "bagging_fraction": 0.9, "bagging_freq": 1, "feature_fraction": 0.9,
              "lambda_l1": 0.1, "lambda_l2": 1.0, "max_bin": 2047, "verbosity": -1, "num_threads": 8, "seed": 42}
    splits = list(StratifiedKFold(5, shuffle=True, random_state=314159).split(np.zeros(len(y)), y))
    rows = []
    for outer in (0, 1):
        otr, ova = splits[outer]
        inner = list(StratifiedKFold(4, shuffle=True, random_state=42).split(np.zeros(len(otr)), y[otr]))
        it, iv = inner[0]
        tr_i, va_i = otr[it], otr[iv]
        enc = TargetEncoder(target_type="binary", smooth=20.0, cv=5, shuffle=True, random_state=2026)
        a_te = enc.fit_transform(keys.iloc[tr_i], y[tr_i]).astype(np.float32)
        b_te = enc.transform(keys.iloc[va_i]).astype(np.float32)
        v_te = enc.transform(keys.iloc[ova]).astype(np.float32)
        names = [f"te_{c}" for c in keys.columns]

        def frame(idx, t):
            return pd.concat([x.iloc[idx].reset_index(drop=True),
                              dec.iloc[idx].reset_index(drop=True),
                              pd.DataFrame(t, columns=names)], axis=1)
        F_tr, F_va, F_ov = frame(tr_i, a_te), frame(va_i, b_te), frame(ova, v_te)
        configs = {"full": ([], F_tr, F_va, F_ov),
                   f"drop_{drops[0]}": ([drops[0]], F_tr, F_va, F_ov),
                   f"drop2_{drops[0]}_{drops[1]}": (drops, F_tr, F_va, F_ov)}
        for cfg, (drop, A, B, V) in configs.items():
            # remove the raw column AND every derived feature that mentions it
            drop_cols = list(drop) + [c for c in A.columns if c not in drop and any(d in c for d in drop)]
            A, B, V = A.drop(columns=drop_cols, errors="ignore"), B.drop(columns=drop_cols, errors="ignore"), V.drop(columns=drop_cols, errors="ignore")
            t0 = time.time()
            mdl = lgb.train(params, lgb.Dataset(A, y[tr_i], categorical_feature=[c for c in CAT if c in A.columns]),
                            num_boost_round=10000,
                            valid_sets=[lgb.Dataset(B, y[va_i], categorical_feature=[c for c in CAT if c in B.columns])],
                            callbacks=[lgb.early_stopping(200, verbose=False)])
            po = mdl.predict(V)
            r = dict(fold=outer, cfg=cfg, nfeat=int(A.shape[1]), best_iter=int(mdl.best_iteration),
                     outer_auc=float(roc_auc_score(y[ova], po)), sec=round(time.time() - t0))
            rows.append(r); log("RES " + json.dumps(r))
            np.savez_compressed(EXP / "results" / f"outer{outer}_{cfg}.npz", outer_index=ova, outer_pred=po)
    df = pd.DataFrame(rows); df.to_csv(EXP / "results" / "summary.csv", index=False)
    # residual correlation vs full
    for outer in (0, 1):
        z = {c: np.load(EXP / "results" / f"outer{outer}_{c}.npz") for c in
             [r for r in df[df.fold == outer].cfg]}
        base = z["full"]["outer_pred"]; idx = z["full"]["outer_index"]
        yy = y[idx]
        for c in z:
            if c == "full":
                continue
            rho = spearmanr(yy - base, yy - z[c]["outer_pred"]).correlation
            log(f"fold{outer} {c}: dAUC={roc_auc_score(yy, z[c]['outer_pred'])-roc_auc_score(yy, base):+.2e} resid_spearman={rho:.4f}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
