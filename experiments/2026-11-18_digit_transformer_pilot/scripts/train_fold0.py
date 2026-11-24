"""Digit Transformer, single outer fold (fold 0 of the community seed-42 split).

Architecture is fixed by experiments/2026-11-18_digit_transformer_pilot/README.md; nothing here
searches hyperparameters. Early stopping uses an inner 10% split of the training rows only.

Usage:
  python train_fold0.py                 # full run
  python train_fold0.py --probe 100     # 100 steps, prints throughput and exits
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

EXP = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[3]
DATA = EXP / "data"
RES = EXP / "results"
LOG = EXP / "logs"

N_NUM, N_CAT, N_BOOL = 13, 5, 6
N_FIELDS = N_NUM + N_CAT + N_BOOL
MAXLEN = 8
VOCAB = 12
D_MODEL, N_HEAD, N_LAYER, D_FF, DROPOUT = 96, 4, 3, 192, 0.1
CHAR_DIM, CONV_DIM = 16, 32


class DigitTransformer(nn.Module):
    def __init__(self, cat_sizes: list[int]) -> None:
        super().__init__()
        self.char_emb = nn.Embedding(VOCAB, CHAR_DIM, padding_idx=0)
        self.pos_emb = nn.Embedding(MAXLEN, CHAR_DIM)
        self.conv = nn.Conv1d(CHAR_DIM, CONV_DIM, kernel_size=3, padding=1)
        self.proj = nn.Linear(CONV_DIM, D_MODEL)
        self.field_emb = nn.Embedding(N_FIELDS, D_MODEL)
        self.cat_embs = nn.ModuleList([nn.Embedding(size, D_MODEL) for size in cat_sizes])
        self.bool_emb = nn.Embedding(2, D_MODEL)
        self.cls = nn.Parameter(torch.zeros(1, 1, D_MODEL))
        layer = nn.TransformerEncoderLayer(
            d_model=D_MODEL, nhead=N_HEAD, dim_feedforward=D_FF, dropout=DROPOUT,
            activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=N_LAYER)
        self.norm = nn.LayerNorm(D_MODEL)
        self.head = nn.Linear(D_MODEL, 1)

    def forward(self, chars: torch.Tensor, cat: torch.Tensor, boo: torch.Tensor) -> torch.Tensor:
        b = chars.shape[0]
        pos = torch.arange(MAXLEN, device=chars.device)[None, :]
        h = self.char_emb(chars) + self.pos_emb(pos)[:, None, :, :]      # B,F,L,C
        h = h.reshape(b * N_NUM, MAXLEN, CHAR_DIM).transpose(1, 2)        # B*F,C,L
        h = torch.relu(self.conv(h)).amax(dim=2)                          # B*F,CONV
        h = self.proj(h).reshape(b, N_NUM, D_MODEL)
        tokens = [h]
        for j, emb in enumerate(self.cat_embs):
            tokens.append(emb(cat[:, j])[:, None, :])
        bo = self.bool_emb(boo)                                           # B,6,D
        tokens.append(bo)
        x = torch.cat(tokens, dim=1) + self.field_emb.weight[None, :, :]  # B,24,D
        x = torch.cat([self.cls.expand(b, -1, -1), x], dim=1)
        x = self.encoder(x)
        return self.head(self.norm(x[:, 0])).squeeze(-1)


def load_split(fold: int = 0, inner_seed: int = 2026):
    pack = np.load(DATA / "train_tokens.npz")
    y = pack["y"].astype(np.float32)
    ids = pack["ids"]
    meta = json.loads((DATA / "digit_tokens.json").read_text(encoding="utf-8"))
    cat_sizes = meta["splits"]["train"]["cat_sizes"]
    splits = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))
    tr_all, va = splits[fold]
    tr, inner = train_test_split(tr_all, test_size=0.10, stratify=y[tr_all], random_state=inner_seed)
    return pack, y, ids, cat_sizes, tr, inner, va


def to_tensors(pack, idx):
    return (torch.from_numpy(pack["chars"][idx].astype(np.int64)),
            torch.from_numpy(pack["cat"][idx].astype(np.int64)),
            torch.from_numpy(pack["bool"][idx].astype(np.int64)))


def batches(n: int, batch: int, rng: np.random.Generator, shuffle: bool = True):
    order = rng.permutation(n) if shuffle else np.arange(n)
    for start in range(0, n, batch):
        yield order[start:start + batch]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--probe", type=int, default=0, help="run N steps, report throughput, exit")
    ap.add_argument("--tag", default="fold0")
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} torch={torch.__version__}", flush=True)

    pack, y, ids, cat_sizes, tr, inner, va = load_split(args.fold)
    print(json.dumps({"fold": args.fold, "train": len(tr), "inner": len(inner), "val": len(va),
                      "pos_rate": float(y.mean()), "cat_sizes": cat_sizes}), flush=True)

    # keep everything on the GPU: a few hundred MB, and no DataLoader overhead
    chars_g = torch.from_numpy(pack["chars"].astype(np.int64)).to(device, non_blocking=True)
    cat_g = torch.from_numpy(pack["cat"].astype(np.int64)).to(device, non_blocking=True)
    bool_g = torch.from_numpy(pack["bool"].astype(np.int64)).to(device, non_blocking=True)
    y_g = torch.from_numpy(y).to(device, non_blocking=True)
    tr_t = torch.from_numpy(tr).to(device); in_t = torch.from_numpy(inner).to(device)
    va_t = torch.from_numpy(va).to(device)

    model = DigitTransformer(cat_sizes).to(device)
    n_param = sum(p.numel() for p in model.parameters())
    print(f"params={n_param/1e3:.1f}k", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps_per_epoch = math.ceil(len(tr) / args.batch)
    total_steps = steps_per_epoch * args.epochs
    warm = max(1, int(0.05 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total_steps - warm))))
    lossf = nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(args.seed)

    def predict(idx_t: torch.Tensor, bs: int = 8192) -> np.ndarray:
        model.eval(); out = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            for start in range(0, len(idx_t), bs):
                b = idx_t[start:start + bs]
                out.append(model(chars_g[b], cat_g[b], bool_g[b]).float())
        return torch.cat(out).cpu().numpy()

    step = 0
    t0 = time.time()
    if args.probe:
        model.train()
        for bi in batches(len(tr), args.batch, rng):
            b = tr_t[torch.from_numpy(bi).to(device)]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss = lossf(model(chars_g[b], cat_g[b], bool_g[b]), y_g[b])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            step += 1
            if step % 20 == 0:
                el = time.time() - t0
                print(f"probe step {step} loss={loss.item():.5f} rows/s={step*args.batch/el:.0f} "
                      f"({el/step*1000:.1f} ms/step)", flush=True)
            if step >= args.probe:
                break
        print(json.dumps({"probe_steps": step, "rows_per_s": step * args.batch / (time.time() - t0),
                          "epoch_seconds_projected": steps_per_epoch * args.batch / (step * args.batch / (time.time() - t0))}), flush=True)
        return

    history = []
    best = {"auc": -1.0, "epoch": -1, "state": None}
    for epoch in range(args.epochs):
        model.train(); t_ep = time.time(); run = 0.0; nb = 0
        for bi in batches(len(tr), args.batch, rng):
            b = tr_t[torch.from_numpy(bi).to(device)]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss = lossf(model(chars_g[b], cat_g[b], bool_g[b]), y_g[b])
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); sched.step(); run += loss.item(); nb += 1
        inner_logit = predict(in_t)
        auc = float(roc_auc_score(y[inner], inner_logit))
        rec = {"epoch": epoch, "train_loss": run / nb, "inner_auc": auc,
               "seconds": round(time.time() - t_ep, 2), "lr": opt.param_groups[0]["lr"]}
        history.append(rec); print(json.dumps(rec), flush=True)
        if auc > best["auc"]:
            best = {"auc": auc, "epoch": epoch, "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
        elif epoch - best["epoch"] >= args.patience:
            print(f"early stop at epoch {epoch} (best {best['epoch']} auc {best['auc']:.6f})", flush=True)
            break

    model.load_state_dict(best["state"])
    val_logit = predict(va_t)
    val_prob = 1.0 / (1.0 + np.exp(-val_logit.astype(np.float64)))
    own_auc = float(roc_auc_score(y[va], val_logit))
    print(json.dumps({"fold": args.fold, "val_auc": own_auc, "best_inner_epoch": best["epoch"],
                      "best_inner_auc": best["auc"], "params": n_param}), flush=True)

    RES.mkdir(parents=True, exist_ok=True); LOG.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RES / f"{args.tag}_oof.npz", val_idx=va, val_logit=val_logit.astype(np.float32),
                        val_prob=val_prob.astype(np.float32), y=y[va].astype(np.float32))
    torch.save(model.state_dict(), RES / f"{args.tag}_model.pt")
    summary = {"fold": args.fold, "val_auc": own_auc, "best_epoch": best["epoch"], "best_inner_auc": best["auc"],
               "epochs_run": len(history), "params": n_param, "batch": args.batch, "lr": args.lr,
               "wd": args.wd, "seed": args.seed, "history": history,
               "train_rows": int(len(tr)), "inner_rows": int(len(inner)), "val_rows": int(len(va))}
    (RES / f"{args.tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("wrote", RES / f"{args.tag}_summary.json")


if __name__ == "__main__":
    main()
