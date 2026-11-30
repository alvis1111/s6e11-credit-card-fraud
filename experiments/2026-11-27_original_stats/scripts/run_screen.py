"""Screen #1 (2026-11-27): original-20k statistics as features, on top of our digit-TE family.

Pre-registered: M+ - M (paired, same folds/inner split/params, 10k round budget with early stopping)
must be >= +5e-5 and same sign on folds 0 and 1; otherwise stop.

Original data = data/original/credit_card_fraud_2026.csv (20,000 real rows, 339 positives).
Its labels are external data (never part of the competition train labels), so per-value rates are not leakage.
"""
import numpy as np, pandas as pd, lightgbm as lgb, sys, json, time
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import TargetEncoder

ROOT = Path(r"C:\Users\GEM07\OneDrive\Desktop\s6e11-credit-card-fraud")
EXP = ROOT / "experiments" / "2026-11-27_original_stats"
(EXP / "results").mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "experiments" / "2026-11-03_decimal_frequency" / "scripts"))
sys.path.insert(0, str(ROOT / "experiments" / "2026-11-03_digit_te_bag" / "scripts"))
from run_ablation import CAT, NUMERIC, decimal_features
from run_digit_te import te_keys

ROUNDS, EARLY, SMOOTH, M_SMOOTH = 10000, 200, 20.0, 20.0

def log(m): print(f"{time.strftime('%H:%M:%S')} {m}", flush=True)

def lead_keys(vals):
    arr = np.asarray(vals, dtype=np.float64)
    v = np.floor(arr).astype(np.int64)
    l1 = np.zeros(len(v), np.int64); l2 = np.zeros(len(v), np.int64)
    for i in np.flatnonzero(v > 0):
        s = str(v[i]); l1[i] = int(s[0]); l2[i] = int(s[:2])
    return l1, l2

def rate_table(key, y, prior, m=M_SMOOTH):
    df = pd.DataFrame({"k": key, "y": y})
    g = df.groupby("k").y.agg(["sum", "count"])
    g["rate"] = (g["sum"] + prior * m) / (g["count"] + m)
    return g

def main():
    tr = pd.read_csv(ROOT / "data" / "train.csv")
    te = pd.read_csv(ROOT / "data" / "test.csv")
    org = pd.read_csv(ROOT / "data" / "original" / "credit_card_fraud_2026.csv")
    y = tr.is_fraud.to_numpy(np.int8)
    yo = org.is_fraud.to_numpy(np.int8)
    prior = float(yo.mean())
    log(f"orig rows={len(org)} pos={yo.sum()} prior={prior:.5f}")

    x = tr.drop(columns=["id", "is_fraud"]).copy()
    for col in CAT:
        codes, _ = pd.factorize(pd.concat([x[col], te[col]]))
        x[col] = codes[: len(x)]
    keys = te_keys(x)
    dec = decimal_features(pd.read_csv(ROOT / "data" / "train.csv", usecols=NUMERIC, dtype=str))

    # ---- original-data statistics features ----
    feats, cover = {}, {}
    for col in NUMERIC:
        t = rate_table(org[col].to_numpy(np.float64), yo, prior)
        feats[f"o_exact_{col}"] = x[col].map(t["rate"]).fillna(prior).to_numpy(np.float32)
        feats[f"o_cnt_{col}"] = np.log1p(x[col].map(t["count"]).fillna(0).to_numpy(np.float32))
        cover[col] = float(x[col].isin(t.index).mean())
        o_s = org[col].to_numpy(np.float64)
        o1, o2 = lead_keys(o_s); t1, t2 = lead_keys(x[col])
        for nm, ko, kt in (("l1", o1, t1), ("l2", o2, t2)):
            g = rate_table(ko, yo, prior)
            feats[f"o_{nm}_{col}"] = pd.Series(kt).map(g["rate"]).fillna(prior).to_numpy(np.float32)
    for col in CAT:
        cats = pd.Index(pd.concat([tr[col], te[col]]).unique())
        g = rate_table(org[col].to_numpy(), yo, prior)
        m = pd.Series(g["rate"].reindex(cats).fillna(prior).to_numpy())
        feats[f"o_cat_{col}"] = m.to_numpy(np.float32)[x[col].to_numpy()]
    of = pd.DataFrame(feats)
    log(f"orig-stats features={of.shape[1]}  exact-value coverage: " +
        ", ".join(f"{k}={v:.2%}" for k, v in list(cover.items())[:3]))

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
        enc = TargetEncoder(target_type="binary", smooth=SMOOTH, cv=5, shuffle=True, random_state=2026)
        a_te = enc.fit_transform(keys.iloc[tr_i], y[tr_i]).astype(np.float32)
        b_te = enc.transform(keys.iloc[va_i]).astype(np.float32)
        v_te = enc.transform(keys.iloc[ova]).astype(np.float32)
        names = [f"te_{c}" for c in keys.columns]
        def frame(idx, t):
            return pd.concat([x.iloc[idx].reset_index(drop=True),
                              dec.iloc[idx].reset_index(drop=True),
                              pd.DataFrame(t, columns=names),
                              of.iloc[idx].reset_index(drop=True)], axis=1)
        N_tr = pd.concat([x.iloc[tr_i].reset_index(drop=True), dec.iloc[tr_i].reset_index(drop=True),
                          pd.DataFrame(a_te, columns=names)], axis=1)
        N_va = pd.concat([x.iloc[va_i].reset_index(drop=True), dec.iloc[va_i].reset_index(drop=True),
                          pd.DataFrame(b_te, columns=names)], axis=1)
        N_ov = pd.concat([x.iloc[ova].reset_index(drop=True), dec.iloc[ova].reset_index(drop=True),
                          pd.DataFrame(v_te, columns=names)], axis=1)
        P_tr, P_va, P_ov = frame(tr_i, a_te), frame(va_i, b_te), frame(ova, v_te)
        for cfg, (Xtr, Xva, Xov) in (("M", (N_tr, N_va, N_ov)), ("M+", (P_tr, P_va, P_ov))):
            t0 = time.time()
            mdl = lgb.train(params, lgb.Dataset(Xtr, y[tr_i], categorical_feature=CAT), num_boost_round=ROUNDS,
                            valid_sets=[lgb.Dataset(Xva, y[va_i], categorical_feature=CAT)],
                            callbacks=[lgb.early_stopping(EARLY, verbose=False)])
            po = mdl.predict(Xov)
            r = dict(fold=outer, cfg=cfg, nfeat=int(Xtr.shape[1]), best_iter=int(mdl.best_iteration),
                     inner=float(roc_auc_score(y[va_i], mdl.predict(Xva))),
                     outer_auc=float(roc_auc_score(y[ova], po)), sec=round(time.time() - t0))
            rows.append(r); log("RES " + json.dumps(r))
            np.savez_compressed(EXP / "results" / f"outer{outer}_{cfg.replace('+','plus')}.npz",
                                outer_index=ova, outer_pred=po)
        del a_te, b_te, v_te
    df = pd.DataFrame(rows); df.to_csv(EXP / "results" / "summary.csv", index=False)
    print(df.to_string(index=False))
    for f in (0, 1):
        s = df[df.fold == f].set_index("cfg").outer_auc
        if {"M", "M+"} <= set(s.index):
            log(f"fold{f} M+ - M = {s['M+'] - s['M']:+.6e}")

if __name__ == "__main__":
    main()
