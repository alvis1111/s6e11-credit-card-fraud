"""Column-token generative member, S6E11 fold-0 pilot (Kaggle script kernel).

Rebuilds the per-column vocabularies inside the kernel (the cached codes.npz cannot be
uploaded), then pretrains label-free, finetunes fold 0 with the project's seed-42 split,
scores with 8 fixed orders, and writes the score vector for the local gate.

Gate is applied locally: single AUC >= 0.950 and 0.9*L(main)+0.1*L(model) beats
the fold-0 pick (0.9518069202015349).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.nn import functional as F

SMOKE = os.environ.get("SMOKE") == "1"
ROOT = Path(os.environ.get("DATA_ROOT", "/kaggle/input/playground-series-s6e11"))
if not (ROOT / "train.csv").exists():
    for _alt in ("/kaggle/input/competitions/playground-series-s6e11",
                 "/kaggle/input/playground-series-s6e11/playground-series-s6e11"):
        if (Path(_alt) / "train.csv").exists():
            ROOT = Path(_alt)
            break
OUT = Path(os.environ.get("OUT_DIR", "/kaggle/working"))
OUT.mkdir(parents=True, exist_ok=True)
VOCAB_CAP = 16384
FOLD = 0
PRETRAIN_EPOCHS = 1 if SMOKE else 6
FINETUNE_EPOCHS = 1 if SMOKE else 24
ORDERS = 8
BS = 8 if SMOKE else 512
WIDTH, LAYERS, HEADS = (16, 1, 2) if SMOKE else (256, 6, 8)
T0 = time.time()
LOG = open(OUT / "train_log.txt", "w", encoding="utf-8")


def log(msg):
    line = f"[{time.time() - T0:7.1f}s] {msg}"
    print(line, flush=True)
    LOG.write(line + "\n")
    LOG.flush()


class ColumnModel(nn.Module):
    def __init__(self, sizes, width, layers, heads):
        super().__init__()
        self.columns = nn.ModuleList([nn.Embedding(int(s), width) for s in sizes])
        for e in self.columns:
            nn.init.normal_(e.weight, std=0.02)
        self.prefix = nn.Embedding(3, width)
        self.position = nn.Embedding(len(sizes), width)
        layer = nn.TransformerEncoderLayer(width, heads, 4 * width, dropout=0,
                                           batch_first=True, norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.register_buffer("mask", torch.ones(len(sizes), len(sizes), dtype=torch.bool).triu(1))

    def forward(self, x, labels, order):
        previous = [self.columns[c](x[:, c]) for c in order[:-1]]
        tokens = torch.stack([self.prefix(labels), *previous], dim=1)
        return self.encoder(tokens + self.position.weight, mask=self.mask)

    def nll(self, x, labels, order):
        hidden = self(x, labels, order)
        losses = []
        for j, c in enumerate(order):
            logits = F.linear(hidden[:, j], self.columns[c].weight)
            losses.append(F.cross_entropy(logits.float(), x[:, c], reduction="none"))
        return torch.stack(losses, dim=1).sum(dim=1)


def build_codes(dfs, cols):
    codes, sizes = {}, []
    for c in cols:
        vals = pd.concat([d[c] for d in dfs]).astype(str)
        keep = list(vals.value_counts().index[:VOCAB_CAP])
        vmap = {v: i + 2 for i, v in enumerate(keep)}
        codes[c] = [d[c].astype(str).map(vmap).fillna(1).to_numpy(np.int32) for d in dfs]
        sizes.append(len(keep) + 2)
    return codes, np.array(sizes, np.int64)


def train_stage(model, x, labels, epochs, rate, batch_size, rng, device):
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=rate)
    for ep in range(epochs):
        idx = rng.permutation(len(x))
        tot, nb = 0.0, 0
        for s in range(0, len(x), batch_size):
            b = idx[s:s + batch_size]
            xb = torch.as_tensor(x[b], dtype=torch.long, device=device)
            yb = (torch.full_like(xb[:, 0], 2) if labels is None
                  else torch.as_tensor(labels[b], dtype=torch.long, device=device))
            order = rng.permutation(x.shape[1]).tolist()
            opt.zero_grad(set_to_none=True)
            loss = model.nll(xb, yb, order).mean() / len(order)
            loss.backward()
            opt.step()
            tot += float(loss.detach()); nb += 1
        log(f"stage epochs {ep + 1}/{epochs} loss {tot / max(nb, 1):.4f}")


@torch.inference_mode()
def scores(model, x, orders, batch_size, device):
    model.eval()
    out = []
    for s in range(0, len(x), batch_size):
        xb = torch.as_tensor(x[s:s + batch_size], dtype=torch.long, device=device)
        totals = []
        for lab in (0, 1):
            yb = torch.full_like(xb[:, 0], lab)
            joint = torch.stack([-model.nll(xb, yb, o) for o in orders])
            totals.append(torch.logsumexp(joint, dim=0))
        out.append((totals[1] - totals[0]).cpu().numpy())
    return np.concatenate(out)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
    log(f"device={device} smoke={SMOKE} cuda={torch.cuda.is_available()}")
    train = pd.read_csv(ROOT / "train.csv", dtype=str)
    test = pd.read_csv(ROOT / "test.csv", dtype=str)
    drop = {"id", "transaction_id", "is_fraud"}
    cols = [c for c in train.columns if c not in drop]
    if SMOKE:
        train, test = train.head(400), test.head(200)
    y = train["is_fraud"].astype(float).round().astype(np.int8).to_numpy()
    ids = train["id"].to_numpy()
    log(f"rows train={len(train)} test={len(test)} cols={len(cols)} fraud={int(y.sum())}")

    codes, sizes = build_codes([train, test], cols)
    Xtr = np.stack([codes[c][0] for c in cols], 1)
    Xte = np.stack([codes[c][1] for c in cols], 1)
    log(f"vocab sizes min={int(sizes.min())} max={int(sizes.max())}")

    folds = np.empty(len(y), dtype=np.int8)
    for f, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(ids, y)):
        folds[va] = f
    fit, valid = np.flatnonzero(folds != FOLD), np.flatnonzero(folds == FOLD)
    if SMOKE:
        fit, valid = fit[:24], valid[:8]
    log(f"fit={len(fit)} valid={len(valid)}")

    model = ColumnModel(sizes, WIDTH, LAYERS, HEADS).to(device)
    log(f"params={sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    rng = np.random.default_rng(42)
    xpre = np.concatenate([Xtr, Xte], 0)
    train_stage(model, xpre, None, PRETRAIN_EPOCHS, 3e-4, BS, rng, device)
    log(f"pretrain done, peak vram {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB"
        if torch.cuda.is_available() else "pretrain done")
    torch.save({"sd": model.state_dict(), "sizes": sizes}, OUT / "pretrain.pt")
    del xpre

    train_stage(model, Xtr[fit], y[fit], FINETUNE_EPOCHS, 5e-5, BS, rng, device)
    torch.save({"sd": model.state_dict(), "sizes": sizes}, OUT / "fold0_ft.pt")

    order_rng = np.random.default_rng(12345)
    orders = [order_rng.permutation(len(cols)).tolist() for _ in range(ORDERS)]
    pred = scores(model, Xtr[valid], orders, BS, device)
    single = float(roc_auc_score(y[valid], pred))
    log(f"single AUC {single:.9f} rows={len(valid)}")
    np.savez_compressed(OUT / "fold0_scores.npz", id=ids[valid], score=pred, y=y[valid])
    summary = {"single_auc": single, "rows": int(len(valid)), "fraud": int(y[valid].sum()),
               "orders": ORDERS, "epochs": [PRETRAIN_EPOCHS, FINETUNE_EPOCHS],
               "seconds": round(time.time() - T0, 1)}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(json.dumps(summary))


if __name__ == "__main__":
    main()
