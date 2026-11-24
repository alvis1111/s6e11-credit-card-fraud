"""Two-arm fine-tune of the nat1 LM: CE (control) vs BCE on the dual-prefix score difference.

Both arms start from the same nat1 fold checkpoint, see the same rows in the same order, and use the
same step budget. Only the loss differs.

control   : the original objective -- CE over all tokens, label placed anywhere among the fields.
treatment : d = NLL(fields | label=False) - NLL(fields | label=True) on the same permutation,
            loss = BCEWithLogits(d, y). No CE term.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

import lm_nat as L

dev = L.dev


def log(*a):
    s = time.strftime("%m-%d %H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(L.OUT / "dual.log", "a", encoding="utf-8") as f:
        f.write(s + "\n")


def load_init(g, path: Path):
    m = L.LM(g["NTOK"], g["V"] + 1, g["T"]).to(dev)
    state = torch.load(path, map_location=dev, weights_only=True)
    missing = m.load_state_dict(state, strict=True)
    return m




def row_nll(m, inp, tgt, chunk=32):
    """Per-row NLL of the field tokens, computed in row chunks so the fp32 logits never materialise."""
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
        lg = m(inp, None)
    B, T, V = lg.shape
    ce = F.cross_entropy(lg.reshape(-1, V).float(), tgt.reshape(-1),
                         ignore_index=-100, reduction="none")
    return ce.view(B, T).sum(1)

def train_dual(m, R, ytr, rows, epochs, bs, lr, seed, tag):
    per = len(rows) // bs
    total = per * epochs
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.0, fused=(dev == "cuda"))
    gen = torch.Generator(device=dev)
    m.train()
    t0, run, seen = time.time(), 0.0, 0
    for ep in range(epochs):
        run = 0.0
        gen.manual_seed(seed * 1000 + ep)
        bt, tb = R.batches(rows, bs, np.random.RandomState((seed * 1000 + ep) % 2 ** 31))
        for s in range(per):
            step = ep * per + s
            for grp in opt.param_groups:
                grp["lr"] = lr * min(1.0, (step + 1) / 100) * max(0.0, 1 - step / total)
            idx, T = bt[s], tb[s]
            B = idx.numel()
            perm = R.perm(B, gen)
            lab0 = torch.zeros(B, dtype=torch.long, device=dev)
            inp_f, tgt = R.assemble(idx, lab0, perm, T)
            inp_t = inp_f.clone()
            inp_t[:, R.P] = R.labid[1]
            nll_f = row_nll(m, inp_f, tgt)
            nll_t = row_nll(m, inp_t, tgt)
            d = (nll_f - nll_t).float().clamp(-30, 30)
            loss = F.binary_cross_entropy_with_logits(d, ytr[idx].float())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            run += float(loss.detach())
            seen += B
            if (s + 1) % 2000 == 0:
                dt = time.time() - t0
                log(f"{tag} ep {ep + 1}/{epochs} step {s + 1}/{per} loss {run / 2000:.4f} "
                    f"{seen / dt:.0f} rows/s")
                run = 0.0
            if args.max_steps and s + 1 >= args.max_steps:
                log(f"{tag}: stopped at max_steps {args.max_steps}")
                return
        L.save_atomic({"model": m.state_dict(), "epoch": ep, "arm": "dual"}, L.CK / f"{tag}.pt")
        log(f"{tag}: epoch {ep + 1} done, {(time.time() - t0) / 60:.1f} min")
    return


def main():
    global args
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--arms", nargs="+", default=["control", "treatment"])
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.epochs, args.bs, args.max_steps = 1, 8, 2

    g = L.load_data()
    R = L.Rows(g)
    y = g["y"]
    ntr = g["ntr"]
    folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(ntr), y[:ntr]))
    tr_rows, va_rows = folds[args.fold]
    if args.smoke:
        tr_rows, va_rows = tr_rows[:64], va_rows[:64]
    ydev = torch.as_tensor(np.maximum(y, 0), device=dev)
    prior = float(y[tr_rows].mean())
    ckpt = Path(args.ckpt) if args.ckpt else None
    out = Path(args.out) if args.out else L.OUT
    out.mkdir(parents=True, exist_ok=True)
    summary = {"fold": args.fold, "prior": prior, "n_train": int(len(tr_rows)),
               "n_val": int(len(va_rows)), "epochs": args.epochs, "bs": args.bs,
               "lr": args.lr, "k": args.k, "arms": {}}

    for arm in args.arms:
        t0 = time.time()
        if ckpt is not None:
            m = load_init(g, ckpt / f"nat1_fold{args.fold}_model.pt")
        else:
            m = L.from_gpt2(g)
        if arm == "control":
            L.train(m, R, ydev, tr_rows, args.epochs, args.bs, args.lr,
                    f"control_fold{args.fold}", L.SEED + args.fold,
                    anywhere=bool(L.NATURAL), max_steps=args.max_steps or None)
        else:
            train_dual(m, R, ydev, tr_rows, args.epochs, args.bs, args.lr,
                       L.SEED + args.fold, f"treatment_fold{args.fold}")
        train_min = (time.time() - t0) / 60
        ll = L.score(m, R, va_rows, args.k, L.SEED + 100 + args.fold, bs=L.SCORE_BS)
        np.save(out / f"{arm}_oof_{args.fold}.npy", ll)
        auc = float(roc_auc_score(y[va_rows], L.bayes(ll, prior)))
        summary["arms"][arm] = {"auc": auc, "train_min": train_min,
                                "score_min": (time.time() - t0) / 60 - train_min,
                                "one_order_auc": float(roc_auc_score(y[va_rows], ll[:, 0, 1] - ll[:, 0, 0]))}
        log(f"fold {args.fold} {arm}: AUC {auc:.9f} (train {train_min:.1f} min)")
        (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
