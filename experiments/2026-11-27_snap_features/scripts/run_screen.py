"""Screen #2 (2026-11-27): snap features (nearest original value + difference).

For each of the 6 float columns: snap = nearest value among the 20k original rows (cKDTree-equivalent via
sorted searchsorted), diff = x - snap, rel = diff / (|snap| + eps), hit = (diff == 0).

Pre-registered: M_snap - M >= +5e-5 with the SAME SIGN on folds 0 and 1; else stop.
Control M = base + decimal + TargetEncoder(te_keys) (120 features), early stopping must fire (not hit the cap).
"""
import numpy as np, pandas as pd, lightgbm as lgb, sys, json, time
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import TargetEncoder

ROOT = Path(r"C:\Users\GEM07\OneDrive\Desktop\s6e11-credit-card-fraud")
EXP = ROOT / "experiments" / "2026-11-27_snap_features"
(EXP / "results").mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "experiments" / "2026-11-03_decimal_frequency" / "scripts"))
sys.path.insert(0, str(ROOT / "experiments" / "2026-11-03_digit_te_bag" / "scripts"))
from run_ablation import CAT, NUMERIC, decimal_features
from run_digit_te import te_keys

ROUNDS, EARLY, SMOOTH = 10000, 200, 20.0


def log(m):
    print(f"{time.strftime('%H:%M:%S')} {m}", flush=True)


def snap_features(vals: np.ndarray, ref: np.ndarray, eps=1e-6):
    ref = np.unique(np.sort(ref))
    pos = np.searchsorted(ref, vals)
    left = ref[np.clip(pos - 1, 0, len(ref) - 1)]
    right = ref[np.clip(pos, 0, len(ref) - 1)]
    snap = np.where(np.abs(vals - left) <= np.abs(right - vals), left, right)
    diff = vals - snap
    rel = diff / (np.abs(snap) + eps)
    hit = (np.abs(diff) < 1e-12).astype(np.float32)
    return snap.astype(np.float32), diff.astype(np.float32), rel.astype(np.float32), hit


def main():
    tr = pd.read_csv(ROOT / "data" / "train.csv")
    te = pd.read_csv(ROOT / "data" / "test.csv")
    org = pd.read_csv(ROOT / "data" / "original" / "credit_card_fraud_2026.csv")
    y = tr.is_fraud.to_numpy(np.int8)
    x = tr.drop(columns=["id", "is_fraud"]).copy()
    for col in CAT:
        codes, _ = pd.factorize(pd.concat([x[col], te[col]]))
        x[col] = codes[: len(x)]
    keys = te_keys(x)
    dec = decimal_features(pd.read_csv(ROOT / "data" / "train.csv", usecols=NUMERIC, dtype=str))

    feats, hits = {}, {}
    for col in NUMERIC:
        snap, diff, rel, hit = snap_features(x[col].to_numpy(np.float64), org[col].to_numpy(np.float64))
        feats[f"snap_{col}"] = snap
        feats[f"snapdiff_{col}"] = diff
        feats[f"snaprel_{col}"] = rel
        feats[f"snaphit_{col}"] = hit
        hits[col] = float(hit.mean())
    sf = pd.DataFrame(feats)
    log(f"snap features={sf.shape[1]}  exact-hit rates: " + ", ".join(f"{k}={v:.2%}" for k, v in list(hits.items())[:3]))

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

        def base_frame(idx, t):
            return pd.concat([x.iloc[idx].reset_index(drop=True),
                              dec.iloc[idx].reset_index(drop=True),
                              pd.DataFrame(t, columns=names)], axis=1)

        M_tr, M_va, M_ov = base_frame(tr_i, a_te), base_frame(va_i, b_te), base_frame(ova, v_te)
        S_tr = pd.concat([M_tr, sf.iloc[tr_i].reset_index(drop=True)], axis=1)
        S_va = pd.concat([M_va, sf.iloc[va_i].reset_index(drop=True)], axis=1)
        S_ov = pd.concat([M_ov, sf.iloc[ova].reset_index(drop=True)], axis=1)
        for cfg, (Xtr, Xva, Xov) in (("M", (M_tr, M_va, M_ov)), ("M_snap", (S_tr, S_va, S_ov))):
            t0 = time.time()
            mdl = lgb.train(params, lgb.Dataset(Xtr, y[tr_i], categorical_feature=CAT), num_boost_round=ROUNDS,
                            valid_sets=[lgb.Dataset(Xva, y[va_i], categorical_feature=CAT)],
                            callbacks=[lgb.early_stopping(EARLY, verbose=False)])
            po = mdl.predict(Xov)
            r = dict(fold=outer, cfg=cfg, nfeat=int(Xtr.shape[1]), best_iter=int(mdl.best_iteration),
                     inner=float(roc_auc_score(y[va_i], mdl.predict(Xva))),
                     outer_auc=float(roc_auc_score(y[ova], po)), sec=round(time.time() - t0))
            rows.append(r); log("RES " + json.dumps(r))
            np.savez_compressed(EXP / "results" / f"outer{outer}_{cfg}.npz", outer_index=ova, outer_pred=po)
        del a_te, b_te, v_te
    df = pd.DataFrame(rows); df.to_csv(EXP / "results" / "summary.csv", index=False)
    print(df.to_string(index=False))
    for f in (0, 1):
        s = df[df.fold == f].set_index("cfg").outer_auc
        if {"M", "M_snap"} <= set(s.index):
            log(f"fold{f} M_snap - M = {s['M_snap'] - s['M']:+.6e}")


if __name__ == "__main__":
    main()
