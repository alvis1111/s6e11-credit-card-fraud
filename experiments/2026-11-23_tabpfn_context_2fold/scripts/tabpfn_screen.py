"""TabPFN reference-set comparison: similarity-picked context vs uniformly random context.

Pre-registered in ../README.md. Contexts come from the training folds only; the held-out
rows are never in a reference set. All GPU work runs under a 72% VRAM cap (see README §5).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

torch.cuda.set_per_process_memory_fraction(0.72, 0)

from sklearn.cluster import KMeans  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from tabpfn import TabPFNClassifier  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
CAT = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
NCTX, NPOS = 2048, 64
NLOC_POS, NLOC_NEG = 48, 1488
NGLOB_POS, NGLOB_NEG = 16, 496
NCLUST, BATCH = 16, 1024


def features(df: pd.DataFrame) -> pd.DataFrame:
    X = df.copy()
    X["log_amount"] = np.log1p(X["amount_usd"])
    X["log_balance"] = np.log1p(X["account_balance_usd"])
    X["amount_balance_ratio"] = X["amount_usd"] / (X["account_balance_usd"] + 1.0)
    X["amount_x_velocity"] = X["amount_usd"] * X["velocity_score"]
    X["amount_x_txn24h"] = X["amount_usd"] * X["txn_count_last_24h"]
    X["risk_x_velocity"] = X["merchant_risk_score"] * X["velocity_score"]
    X["risk_x_amount"] = X["merchant_risk_score"] * X["amount_usd"]
    X["dist_x_velocity"] = X["distance_from_home_km"] * X["velocity_score"]
    for c in CAT:
        X[c] = pd.factorize(X[c])[0]
    return X.drop(columns=["id", "is_fraud"]).astype(np.float32)


def new_clf() -> TabPFNClassifier:
    return TabPFNClassifier(device="cuda", n_estimators=1, inference_precision="autocast",
                            kv_cache_precision="int8", fit_mode="low_memory",
                            memory_saving_mode=True, ignore_pretraining_limits=True,
                            random_state=42, show_progress_bar=False)


def main() -> None:
    folds_arg = sys.argv[1] if len(sys.argv) > 1 else "0,1"
    want = [int(f) for f in folds_arg.split(",")]
    df = pd.read_csv(ROOT / "data/playground-series-s6e11/train.csv")
    y = df["is_fraud"].to_numpy(np.int8)
    ids = df["id"].to_numpy()
    X = features(df).to_numpy(np.float32)
    folds = np.empty(len(y), dtype=int)
    for f, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(ids, y)):
        folds[va] = f

    for f in want:
        t0 = time.time()
        tr, va = folds != f, folds == f
        Xtr, Xva, ytr, yva = X[tr], X[va], y[tr], y[va]
        sc = StandardScaler().fit(Xtr)
        Ztr, Zva = sc.transform(Xtr), sc.transform(Xva)
        km = KMeans(NCLUST, n_init=10, random_state=42).fit(Zva)
        cl_va, cl_tr = km.labels_, km.predict(Ztr)
        pos, neg = np.where(ytr == 1)[0], np.where(ytr == 0)[0]
        rng = np.random.default_rng(1000 + f)
        print(f"[fold {f}] train {tr.sum()} val {va.sum()} pos {len(pos)} clusters {NCLUST}", flush=True)

        # control: one uniformly random context for every held-out row
        cpos = rng.choice(pos, NPOS, replace=False)
        cneg = rng.choice(neg, NCTX - NPOS, replace=False)
        ctx_c = np.concatenate([cpos, cneg])
        clf = new_clf()
        clf.fit(Xtr[ctx_c], ytr[ctx_c])
        p_ctrl = np.empty(len(yva), np.float32)
        t1 = time.time()
        for s in range(0, len(yva), BATCH):
            p_ctrl[s:s + BATCH] = clf.predict_proba(Xva[s:s + BATCH])[:, 1]
        print(f"[fold {f}] control done {time.time()-t1:.0f}s auc {roc_auc_score(yva, p_ctrl):.6f}", flush=True)
        del clf
        torch.cuda.empty_cache()

        # treatment: per-cluster local context + a shared global block
        gpos = rng.choice(pos, NGLOB_POS, replace=False)
        gneg = rng.choice(neg, NGLOB_NEG, replace=False)
        p_treat = np.empty(len(yva), np.float32)
        t1 = time.time()
        sizes = []
        for c in range(NCLUST):
            idx = np.where(cl_va == c)[0]
            if len(idx) == 0:
                continue
            cen = km.cluster_centers_[c]
            lp = pos[np.argsort(np.linalg.norm(Ztr[pos] - cen, axis=1))[:NLOC_POS]]
            ln = neg[np.argsort(np.linalg.norm(Ztr[neg] - cen, axis=1))[:NLOC_NEG]]
            ctx = np.concatenate([lp, ln, gpos, gneg])
            clf = new_clf()
            clf.fit(Xtr[ctx], ytr[ctx])
            for s in range(0, len(idx), BATCH):
                p_treat[idx[s:s + BATCH]] = clf.predict_proba(Xva[idx[s:s + BATCH]])[:, 1]
            del clf
            torch.cuda.empty_cache()
            sizes.append(len(idx))
            print(f"[fold {f}] cluster {c:2d} rows {len(idx):5d} ctx {len(ctx)} "
                  f"pos {int(ytr[ctx].sum())} elapsed {time.time()-t1:.0f}s", flush=True)
        print(f"[fold {f}] treatment done auc {roc_auc_score(yva, p_treat):.6f}", flush=True)

        np.savez_compressed(EXP / "results" / f"tabpfn_scores_f{f}.npz",
                            control=p_ctrl, treatment=p_treat, clusters=cl_va.astype(np.int8),
                            y=yva, n_val=int(va.sum()), n_clusters=NCLUST,
                            cluster_sizes=np.array(sizes, np.int32),
                            ctx_control=np.array([len(ctx_c), int(ytr[ctx_c].sum())]),
                            ctx_treatment=np.array([NCTX, NPOS]))
        rec = {"fold": f, "n_train": int(tr.sum()), "n_val": int(va.sum()),
               "auc_control": float(roc_auc_score(yva, p_ctrl)),
               "auc_treatment": float(roc_auc_score(yva, p_treat)),
               "seconds": round(time.time() - t0, 1)}
        (EXP / "results" / f"run_f{f}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
        print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
