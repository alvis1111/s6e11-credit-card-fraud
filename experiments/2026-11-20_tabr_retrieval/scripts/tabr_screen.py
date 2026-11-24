"""TabR-style retrieval screen (2026-11-20).

Two variants share the same encoder architecture and training budget:
  on  : predict from the query embedding plus a softmax-weighted context of the k retrieved
        training rows (their embeddings and labels);
  off : the same encoder, head fed zeros instead of the retrieval context.

Protocol:
  * folds = StratifiedKFold(5, shuffle=True, random_state=42); only the requested folds run.
  * keys are the training rows of that fold only; the held-out fold is never retrieved from.
  * during training the query's own row is masked out of the retrieval scores (self-exclusion).
    --no-self-exclude exists only for the leak check.
  * key embeddings are refreshed once per epoch from the current encoder (documented approximation).

Output: one npz per (fold, variant) with the held-out predictions, plus results.json.
"""

from __future__ import annotations

import argparse
import json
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
import os
DATA = os.environ.get("TABR_DATA", "")
if not DATA:
    for cand in ("/kaggle/input/playground-series-s6e11", "/kaggle/input/competitions/playground-series-s6e11"):
        if os.path.exists(os.path.join(cand, "train.csv")):
            DATA = cand
            break
    else:
        raise SystemExit("competition data not found; /kaggle/input=" + str(os.listdir("/kaggle/input")))
print("DATA =", DATA, flush=True)


class TabR(nn.Module):
    def __init__(self, cat_sizes: list[int], d: int = 128, retrieval: bool = True) -> None:
        super().__init__()
        self.retrieval = retrieval
        emb_dims = [min(16, (s + 1) // 2) for s in cat_sizes]
        self.embs = nn.ModuleList([nn.Embedding(s, e) for s, e in zip(cat_sizes, emb_dims)])
        in_dim = len(NUM) + sum(emb_dims) + len(BOOL)
        self.enc = nn.Sequential(nn.Linear(in_dim, 256), nn.ReLU(), nn.Linear(256, d))
        self.head = nn.Sequential(nn.Linear(2 * d + 2, 256), nn.ReLU(), nn.Linear(256, 1))
        self.log_temp = nn.Parameter(torch.tensor(0.0))

    def embed(self, num, cat, boo) -> torch.Tensor:
        parts = [num]
        for j, emb in enumerate(self.embs):
            parts.append(emb(cat[:, j]))
        parts.append(boo)
        return F.normalize(self.enc(torch.cat(parts, dim=1)), dim=1)

    def forward(self, num, cat, boo, keys=None, k=32, self_idx=None):
        q = self.embed(num, cat, boo)
        if not self.retrieval or keys is None:
            ctx = torch.zeros_like(q)
            ymean = torch.full((q.shape[0], 1), 0.5, device=q.device)
            smean = torch.zeros((q.shape[0], 1), device=q.device)
        else:
            k_emb, k_y = keys
            sim, idx = chunked_topk(q, k_emb, k, self_idx)
            w = torch.softmax(sim / torch.exp(self.log_temp), dim=1)
            ctx = (k_emb[idx] * w[:, :, None]).sum(1)
            ymean = (k_y[idx] * w).sum(1, keepdim=True)
            smean = sim[:, :1]
        return self.head(torch.cat([q, ctx, ymean, smean], dim=1)).squeeze(-1)


def chunked_topk(q, k_emb, k, self_idx=None, chunk=50000):
    b, n = q.shape[0], k_emb.shape[0]
    kk = min(k, n - 1 if self_idx is not None else n)
    best_v = torch.full((b, kk), -1e9, device=q.device)
    best_i = torch.zeros((b, kk), dtype=torch.long, device=q.device)
    for start in range(0, n, chunk):
        s = q @ k_emb[start:start + chunk].T
        if self_idx is not None:
            rows = torch.arange(b, device=q.device)
            local = self_idx - start
            hit = (local >= 0) & (local < s.shape[1])
            s[rows[hit], local[hit]] = -1e9
        v, i = s.topk(kk, dim=1)
        i = i + start
        cat_v = torch.cat([best_v, v], dim=1)
        cat_i = torch.cat([best_i, i], dim=1)
        order = cat_v.argsort(dim=1, descending=True)[:, :kk]
        best_v = cat_v.gather(1, order)
        best_i = cat_i.gather(1, order)
    return best_v, best_i


def load_data(limit: int = 0):
    train = pd.read_csv(f"{DATA}/train.csv")
    if limit:
        train = train.iloc[:limit].reset_index(drop=True)
    y = train["is_fraud"].to_numpy(np.float32)
    num = train[NUM].to_numpy(np.float64)
    cat_cols = [pd.Categorical(train[c]).codes.astype(np.int64) for c in CAT]
    cat = np.stack(cat_cols, axis=1)
    boo = train[BOOL].astype(np.float32).to_numpy()
    return train, y, num, cat, boo


def run(folds, variants, epochs, lr, batch, k, seed, self_exclude, out_dir, limit, quick):
    torch.manual_seed(seed); np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train, y, num, cat, boo = load_data(limit)
    n = len(y)
    cat_sizes = [int(cat[:, j].max()) + 1 for j in range(cat.shape[1])]
    splits = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(n), y))
    out = {"device": str(device), "n": n, "params": {"epochs": epochs, "lr": lr, "batch": batch, "k": k,
                                                     "seed": seed, "self_exclude": self_exclude}, "runs": []}
    for f in folds:
        tr, va = splits[f]
        qt = QuantileTransformer(n_quantiles=min(1000, len(tr)), output_distribution="normal", random_state=0)
        num_tr, num_va = qt.fit_transform(num[tr]).astype(np.float32), qt.transform(num[va]).astype(np.float32)
        for variant in variants:
            t0 = time.time()
            model = TabR(cat_sizes, retrieval=(variant == "on")).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
            steps_per_epoch = (len(tr) + batch - 1) // batch
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps_per_epoch)
            lossf = nn.BCEWithLogitsLoss()
            Xn = torch.from_numpy(num_tr).to(device); Xc = torch.from_numpy(cat[tr]).to(device)
            Xb = torch.from_numpy(boo[tr]).to(device); Y = torch.from_numpy(y[tr]).to(device)
            rng = np.random.default_rng(seed + f)
            for ep in range(epochs):
                model.train()
                if variant == "on":
                    with torch.no_grad():
                        model.eval()
                        k_emb = model.embed(Xn, Xc, Xb)
                        model.train()
                    keys = (k_emb, Y)
                else:
                    keys = None
                order = rng.permutation(len(tr))
                tot = 0.0; nb = 0
                for start in range(0, len(order), batch):
                    b = order[start:start + batch]
                    bt = torch.from_numpy(b).to(device)
                    logits = model(Xn[bt], Xc[bt], Xb[bt], keys=keys, k=k,
                                   self_idx=bt if (variant == "on" and self_exclude) else None)
                    loss = lossf(logits, Y[bt])
                    opt.zero_grad(set_to_none=True); loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    opt.step(); sched.step(); tot += loss.item(); nb += 1
                print(json.dumps({"fold": f, "variant": variant, "epoch": ep, "loss": tot / nb,
                                  "seconds": round(time.time() - t0, 1)}), flush=True)
                if quick and ep >= 0:
                    break
            model.eval()
            if variant == "on":
                with torch.no_grad():
                    keys = (model.embed(Xn, Xc, Xb), Y)
            with torch.no_grad():
                Qn = torch.from_numpy(num_va).to(device); Qc = torch.from_numpy(cat[va]).to(device)
                Qb = torch.from_numpy(boo[va]).to(device)
                preds = np.concatenate([
                    model(Qn[i:i + 8192], Qc[i:i + 8192], Qb[i:i + 8192], keys=keys, k=k).float().cpu().numpy()
                    for i in range(0, len(va), 8192)])
            auc = float(roc_auc_score(y[va], preds))
            rec = {"fold": f, "variant": variant, "auc": auc, "rows": int(len(va)),
                   "seconds": round(time.time() - t0, 1)}
            print(json.dumps(rec), flush=True)
            out["runs"].append(rec)
            np.savez_compressed(out_dir / f"pred_f{f}_{variant}.npz", val_idx=va, pred=preds.astype(np.float32))
    (out_dir / "results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0,1")
    ap.add_argument("--variants", default="on,off")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-self-exclude", action="store_true")
    ap.add_argument("--out", default=".")
    args = ap.parse_args()
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    run([int(x) for x in args.folds.split(",")], args.variants.split(","), args.epochs, args.lr,
        args.batch, args.k, args.seed, not args.no_self_exclude, out_dir, args.limit, args.quick)


if __name__ == "__main__":
    main()
