"""TabR-style retrieval screen v2 (2026-11-20).

Difference from v1: the kNN graph is computed once per fold on the preprocessed features and then
fixed, which is the TabR design (neighbours are chosen in input space; the encoder learns to use
them). v1 recomputed neighbours from the learned embedding every step, which cost a top-k over
560k keys per batch and was far too slow.

Variants share the encoder architecture and budget:
  on  : head sees the query embedding plus softmax-weighted neighbour embeddings and labels;
  off : same encoder, head sees zeros instead of the retrieval context.

Folds: seed-42 five-fold; only requested folds run. Keys are the training rows of that fold only;
a query's own row is excluded from its neighbour list (train graph), which is asserted in the logs.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import QuantileTransformer

NUM = ["amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km",
       "card_age_months", "customer_age", "account_balance_usd", "cvv_retry_count",
       "velocity_score", "time_of_day_hour", "day_of_week", "merchant_risk_score", "prior_disputes"]
CAT = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
BOOL = ["is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch",
        "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]

DATA = os.environ.get("TABR_DATA", "")
if not DATA:
    for cand in ("/kaggle/input/playground-series-s6e11", "/kaggle/input/competitions/playground-series-s6e11"):
        if os.path.exists(os.path.join(cand, "train.csv")):
            DATA = cand
            break
    else:
        raise SystemExit("competition data not found; /kaggle/input=" + str(os.listdir("/kaggle/input")))


class TabR(nn.Module):
    def __init__(self, cat_sizes, d=128, retrieval=True):
        super().__init__()
        self.retrieval = retrieval
        emb_dims = [min(16, (s + 1) // 2) for s in cat_sizes]
        self.embs = nn.ModuleList([nn.Embedding(s, e) for s, e in zip(cat_sizes, emb_dims)])
        in_dim = len(NUM) + sum(emb_dims) + len(BOOL)
        self.enc = nn.Sequential(nn.Linear(in_dim, 256), nn.ReLU(), nn.Linear(256, d))
        self.head = nn.Sequential(nn.Linear(2 * d + 2, 256), nn.ReLU(), nn.Linear(256, 1))
        self.log_temp = nn.Parameter(torch.tensor(0.0))

    def embed(self, num, cat, boo):
        parts = [num] + [emb(cat[:, j]) for j, emb in enumerate(self.embs)] + [boo]
        return F.normalize(self.enc(torch.cat(parts, 1)), dim=1)

    def forward(self, num, cat, boo, nbr=None):
        q = self.embed(num, cat, boo)
        if not self.retrieval or nbr is None:
            ctx = torch.zeros_like(q)
            ymean = torch.full((q.shape[0], 1), 0.5, device=q.device)
            smean = torch.zeros((q.shape[0], 1), device=q.device)
        else:
            n_num, n_cat, n_boo, n_y = nbr
            b, k = n_y.shape
            ne = self.embed(n_num.reshape(b * k, -1), n_cat.reshape(b * k, -1), n_boo.reshape(b * k, -1)).reshape(b, k, -1)
            sim = (q[:, None, :] * ne).sum(-1)
            w = torch.softmax(sim / torch.exp(self.log_temp), dim=1)
            ctx = (ne * w[:, :, None]).sum(1)
            ymean = (w * n_y).sum(1, keepdim=True)
            smean = sim[:, :1]
        return self.head(torch.cat([q, ctx, ymean, smean], 1)).squeeze(-1)


def knn(Q, K, k, exclude_self=False, qb=4096, kb=20000):
    out = np.empty((len(Q), k), dtype=np.int32)
    for i0 in range(0, len(Q), qb):
        q = Q[i0:i0 + qb]
        bv = torch.full((len(q), k), -1e9, device=q.device)
        bi = torch.zeros((len(q), k), dtype=torch.long, device=q.device)
        for j0 in range(0, len(K), kb):
            s = q @ K[j0:j0 + kb].T
            if exclude_self:
                rows = torch.arange(len(q), device=q.device)
                local = (i0 + rows) - j0
                hit = (local >= 0) & (local < s.shape[1])
                s[rows[hit], local[hit]] = -1e9
            v, idx = s.topk(k, dim=1)
            idx = idx + j0
            cv = torch.cat([bv, v], 1); ci = torch.cat([bi, idx], 1)
            order = cv.argsort(1, descending=True)[:, :k]
            bv, bi = cv.gather(1, order), ci.gather(1, order)
        out[i0:i0 + qb] = bi.cpu().numpy()
    return out


def preprocess(num_tr, num_va, cat_tr, cat_va, boo_tr, boo_va, cat_sizes):
    qt = QuantileTransformer(n_quantiles=min(1000, len(num_tr)), output_distribution="normal", random_state=0)
    ntr = qt.fit_transform(num_tr).astype(np.float32)
    nva = qt.transform(num_va).astype(np.float32)
    ctr = np.concatenate([np.eye(s, dtype=np.float32)[cat_tr[:, j]] for j, s in enumerate(cat_sizes)], 1)
    cva = np.concatenate([np.eye(s, dtype=np.float32)[cat_va[:, j]] for j, s in enumerate(cat_sizes)], 1)
    return ntr, nva, ctr, cva


def run(folds, variants, epochs, lr, batch, k, seed, out_dir, limit):
    torch.manual_seed(seed); np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device, "data", DATA, flush=True)
    train = pd.read_csv(f"{DATA}/train.csv")
    if limit:
        train = train.iloc[:limit].reset_index(drop=True)
    y = train["is_fraud"].to_numpy(np.float32)
    num = train[NUM].to_numpy(np.float64)
    cat = np.stack([pd.Categorical(train[c]).codes.astype(np.int64) for c in CAT], 1)
    boo = train[BOOL].astype(np.float32).to_numpy()
    cat_sizes = [int(cat[:, j].max()) + 1 for j in range(cat.shape[1])]
    n = len(y)
    splits = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(n), y))
    out = {"device": str(device), "n": n, "params": {"epochs": epochs, "lr": lr, "batch": batch, "k": k,
                                                     "seed": seed, "retrieval": "input-space kNN graph, fixed per fold"},
           "runs": []}
    for f in folds:
        tr, va = splits[f]
        ntr, nva, ctr, cva = preprocess(num[tr], num[va], cat[tr], cat[va], boo[tr], boo[va], cat_sizes)
        Ftr = torch.from_numpy(np.concatenate([ntr, ctr, boo[tr]], 1)).to(device)
        Fva = torch.from_numpy(np.concatenate([nva, cva, boo[va]], 1)).to(device)
        Ftr = F.normalize(Ftr, dim=1); Fva = F.normalize(Fva, dim=1)
        t0 = time.time()
        nb_tr = knn(Ftr, Ftr, k, exclude_self=True)
        nb_va = knn(Fva, Ftr, k, exclude_self=False)
        self_hits = int((nb_tr == np.arange(len(tr))[:, None]).any(1).sum())
        print(json.dumps({"fold": f, "graph_seconds": round(time.time() - t0, 1),
                          "train_rows": len(tr), "val_rows": len(va), "self_hits": self_hits}), flush=True)
        assert self_hits == 0, "self-exclusion failed"
        nb_tr_t = torch.from_numpy(nb_tr).to(device); nb_va_t = torch.from_numpy(nb_va).to(device)

        Xn = torch.from_numpy(ntr).to(device); Xc = torch.from_numpy(cat[tr]).to(device); Xb = torch.from_numpy(boo[tr]).to(device)
        Qn = torch.from_numpy(nva).to(device); Qc = torch.from_numpy(cat[va]).to(device); Qb = torch.from_numpy(boo[va]).to(device)
        Y = torch.from_numpy(y[tr]).to(device)

        def nbr(num_t, cat_t, boo_t, idx):
            return (num_t[idx], cat_t[idx], boo_t[idx], Y[idx])

        for variant in variants:
            t1 = time.time()
            model = TabR(cat_sizes, retrieval=(variant == "on")).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
            steps = (len(tr) + batch - 1) // batch
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps)
            lossf = nn.BCEWithLogitsLoss()
            rng = np.random.default_rng(seed + f)
            for ep in range(epochs):
                model.train(); tot = 0.0; nb = 0
                order = rng.permutation(len(tr))
                for st in range(0, len(order), batch):
                    b = torch.from_numpy(order[st:st + batch]).to(device)
                    nbrs = nbr(Xn, Xc, Xb, nb_tr_t[b]) if variant == "on" else None
                    logit = model(Xn[b], Xc[b], Xb[b], nbr=nbrs)
                    loss = lossf(logit, Y[b])
                    opt.zero_grad(set_to_none=True); loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    opt.step(); sched.step(); tot += loss.item(); nb += 1
                print(json.dumps({"fold": f, "variant": variant, "epoch": ep, "loss": tot / nb,
                                  "elapsed": round(time.time() - t1, 1)}), flush=True)
            model.eval()
            with torch.no_grad():
                preds = np.concatenate([
                    model(Qn[i:i + 8192], Qc[i:i + 8192], Qb[i:i + 8192],
                          nbr=nbr(Xn, Xc, Xb, nb_va_t[i:i + 8192]) if variant == "on" else None
                          ).float().cpu().numpy() for i in range(0, len(va), 8192)])
            auc = float(roc_auc_score(y[va], preds))
            rec = {"fold": f, "variant": variant, "auc": auc, "rows": int(len(va)), "seconds": round(time.time() - t1, 1)}
            print(json.dumps(rec), flush=True)
            out["runs"].append(rec)
            np.savez_compressed(out_dir / f"pred_f{f}_{variant}.npz", val_idx=va, pred=preds.astype(np.float32))
    (out_dir / "results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0,1"); ap.add_argument("--variants", default="on,off")
    ap.add_argument("--epochs", type=int, default=6); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=1024); ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--seed", type=int, default=2026); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    d = Path(a.out); d.mkdir(parents=True, exist_ok=True)
    run([int(x) for x in a.folds.split(",")], a.variants.split(","), a.epochs, a.lr, a.batch, a.k, a.seed, d, a.limit)


if __name__ == "__main__":
    main()
