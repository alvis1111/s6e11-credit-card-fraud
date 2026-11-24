"""Target-last GPT-2: fields first, then "is_fraud is", then a two-way label head.

Every LM member this project built so far is target-first: assume a label, score the whole
row, invert with Bayes. This variant asks the question at the end and reads the answer from
the final hidden state -- a different training objective (2026-11-15 plan, main direction).

Fixed design:
  start      ckpt/replica_b0_l0_n1.pt, the original-data-only model (no competition labels)
  freeze     blocks 0..9, wte, wpe
  train      blocks 10..11, ln_f, Linear(768, 2) head initialised from the True/False rows
  data       random field order per batch; one fixed order for prediction
  schedule   lr 2e-5 (linear decay), batch 64, bf16 autocast, 2 epochs per fold

Modes
  --check   label-prefix assertion, frozen-representation probe, 200-step throughput probe
  --train   folds 0 and 1: held-out OOF plus one test prediction per fold model
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

EXP = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[3]
LM_SCRIPTS = ROOT / "experiments" / "2026-11-12_lm_member_v1" / "scripts"
os.environ.update({"NATURAL": "1", "TAG": "nat1", "BOS": "0", "LABEMB": "0", "MODEL": "gpt2"})
sys.path.insert(0, str(LM_SCRIPTS))

import lm_member as M  # noqa: E402

dev = M.dev
LR = 2e-5
BS = 64
EPOCHS = 2
FREEZE = 10
CKPT = EXP / "ckpt"
RESULTS = EXP / "results"


class TargetLast(nn.Module):
    """Frozen front blocks, trainable tail, two-way head over the label tokens."""

    def __init__(self, base: nn.Module, lab_ids: torch.Tensor, n_freeze: int = FREEZE):
        super().__init__()
        self.base = base
        self.n_freeze = n_freeze
        self.head = nn.Linear(base.wte.embedding_dim, 2)
        with torch.no_grad():
            self.head.weight.copy_(base.wte.weight[lab_ids])
            self.head.bias.zero_()
        for p in base.parameters():
            p.requires_grad_(False)
        for blk in base.h[n_freeze:]:
            for p in blk.parameters():
                p.requires_grad_(True)
        for p in base.ln_f.parameters():
            p.requires_grad_(True)

    def forward(self, x, last_pos):
        b = self.base
        with torch.no_grad():
            h = b.drop(b.wte(x) + b.wpe.weight[: x.shape[1]])
            for blk in b.h[: self.n_freeze]:
                h = blk(h)
        for blk in b.h[self.n_freeze:]:
            h = blk(h)
        h = b.ln_f(h)
        idx = torch.arange(x.shape[0], device=x.device)
        return self.head(h[idx, last_pos])


def build(g):
    """Shared label prefix, the two label token ids, and the Rows wrapper."""
    R = M.Rows(g)
    labf = g["LABF"]
    n_lab = int((labf[0] >= 0).sum())
    assert n_lab == int((labf[1] >= 0).sum()) >= 2
    shared = labf[0][: n_lab - 1]
    assert np.array_equal(shared, labf[1][: n_lab - 1]), "label prefix differs between classes"
    assert labf[0][n_lab - 1] != labf[1][n_lab - 1], "labels share their final token"
    lab_ids = torch.tensor([int(labf[0][n_lab - 1]), int(labf[1][n_lab - 1])], device=dev)
    return R, torch.as_tensor(shared, device=dev), lab_ids, n_lab


def assemble(R, prefix, idx, perm=None, gen=None):
    """Fields in the given (or a random) order, then the shared label prefix.

    Returns the padded input and the position whose hidden state answers the question.
    """
    g = R.g
    B = idx.numel()
    if perm is None:
        perm = torch.rand(B, g["NC"], device=dev, generator=gen).argsort(1)
    seg = R.t[idx].long().gather(1, perm[:, :, None].expand(-1, -1, M.LMAX)).reshape(B, -1)
    valid = seg >= 0
    n_tok = valid.sum(1)
    pos = torch.where(valid, valid.cumsum(1) - 1, torch.full_like(seg, M.LMAX * g["NC"] + 1))
    P = prefix.numel()
    T = int(n_tok.max()) + P
    buf = torch.full((B, T), g["PAD"], dtype=torch.long, device=dev)
    buf.scatter_(1, pos.clamp_max(T - 1), seg.clamp_min(0))
    ar = torch.arange(P, device=dev)[None, :]
    buf[torch.arange(B, device=dev)[:, None], n_tok[:, None] + ar] = prefix[None, :]
    return buf, n_tok + P - 1


@torch.no_grad()
def hidden_at(base, R, prefix, rows, bs=128):
    out = np.zeros((len(rows), base.wte.embedding_dim), dtype=np.float32)
    base.eval()
    for s in range(0, len(rows), bs):
        idx = torch.as_tensor(rows[s:s + bs], device=dev)
        x, last = assemble(R, prefix, idx)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = base.drop(base.wte(x) + base.wpe.weight[: x.shape[1]])
            for blk in base.h:
                h = blk(h)
            h = base.ln_f(h)
        out[s:s + bs] = h[torch.arange(idx.numel(), device=dev), last].float().cpu().numpy()
    return out


@torch.no_grad()
def predict(model, R, prefix, rows, bs=128):
    """Positive-class probability under one fixed field order."""
    model.eval()
    out = np.zeros(len(rows), dtype=np.float32)
    for s in range(0, len(rows), bs):
        part = rows[s:s + bs]
        idx = torch.as_tensor(part, device=dev)
        perm = torch.arange(R.g["NC"], device=dev)[None, :].repeat(len(part), 1)
        x, last = assemble(R, prefix, idx, perm=perm)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x, last)
        out[s:s + len(part)] = torch.softmax(logits.float(), -1)[:, 1].cpu().numpy()
    return out


def train_fold(g, R, ydev, prefix, lab_ids, y, fit, va, fold, epochs, log):
    torch.manual_seed(10_000 + fold)          # fold 1 must not inherit fold 0's tail weights
    base = M.replica(g, R, ydev)              # reload the frozen original-only weights every fold
    model = TargetLast(base, lab_ids).to(dev)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=LR, weight_decay=0.0, fused=True)
    rs = np.random.RandomState(1000 + fold)
    gen = torch.Generator(device=dev).manual_seed(1000 + fold)
    per = len(fit) // BS
    total = per * epochs
    t0, step, run = time.time(), 0, 0.0
    for ep in range(epochs):
        model.train()
        order = rs.permutation(fit)
        for s in range(per):
            idx = torch.as_tensor(order[s * BS:(s + 1) * BS], device=dev)
            x, last = assemble(R, prefix, idx, gen=gen)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x, last)
            loss = F.cross_entropy(logits.float(), torch.as_tensor(y[idx.cpu().numpy()], device=dev))
            loss.backward()
            nn.utils.clip_grad_norm_(trainable, 1.0)
            for grp in opt.param_groups:
                grp["lr"] = LR * max(0.0, 1 - step / total)
            opt.step()
            opt.zero_grad(set_to_none=True)
            run += float(loss.detach())
            step += 1
            if (s + 1) % 1000 == 0:
                log(f"fold {fold} ep {ep+1}/{epochs} step {s+1}/{per} loss {run/1000:.4f} "
                    f"{step*BS/(time.time()-t0):.0f} rows/s")
                run = 0.0
        p = predict(model, R, prefix, va)
        log(f"fold {fold} ep {ep+1}: held-out AUC {roc_auc_score(y[va], p):.6f} "
            f"({(time.time()-t0)/60:.1f} min)")
        torch.save(model.state_dict(), CKPT / f"target_last_fold{fold}_ep{ep+1}.pt")
    return model, predict(model, R, prefix, va)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    CKPT.mkdir(parents=True, exist_ok=True)

    g = M.load_data()
    R, prefix, lab_ids, n_lab = build(g)
    y, ntr, nte = g["y"], g["ntr"], g["nte"]
    splits = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(ntr), y[:ntr]))
    folds = [va for _, va in splits]
    fit_rows = [np.setdiff1d(np.arange(ntr), va) for va in folds]
    print(f"prefix tokens {n_lab - 1}, label tokens {lab_ids.tolist()}, T {g['T']}", flush=True)

    base = M.replica(g, R, torch.as_tensor(np.maximum(y, 0), device=dev))
    probe = TargetLast(base, lab_ids).to(dev)
    n_par = sum(p.numel() for p in probe.parameters() if p.requires_grad)
    print(f"trainable params {n_par/1e6:.1f} M", flush=True)

    if args.check:
        rs = np.random.RandomState(0)
        tr = np.sort(rs.choice(fit_rows[0], 40000, replace=False))
        va = np.sort(rs.choice(folds[0], 10000, replace=False))
        t0 = time.time()
        h_tr, h_va = hidden_at(base, R, prefix, tr), hidden_at(base, R, prefix, va)
        secs = time.time() - t0
        clf = LogisticRegression(max_iter=2000, C=1.0).fit(h_tr, y[tr])
        auc = float(roc_auc_score(y[va], clf.decision_function(h_va)))
        print(f"frozen-representation probe: train {roc_auc_score(y[tr], clf.decision_function(h_tr)):.6f}, "
              f"held-out {auc:.6f}; {(len(tr)+len(va))/secs:.0f} rows/s", flush=True)

        trainable = [p for p in probe.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable, lr=LR, fused=True)
        gen = torch.Generator(device=dev).manual_seed(0)
        probe.train()
        t0, seen = time.time(), 0
        for _ in range(200):
            idx = torch.as_tensor(rs.choice(fit_rows[0], BS, replace=False), device=dev)
            x, last = assemble(R, prefix, idx, gen=gen)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = probe(x, last)
            loss = F.cross_entropy(logits.float(), torch.as_tensor(y[idx.cpu().numpy()], device=dev))
            loss.backward()
            nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            seen += BS
        torch.cuda.synchronize()
        rps = seen / (time.time() - t0)
        print(f"200 steps: {rps:.0f} rows/s, peak {torch.cuda.max_memory_allocated()/2**30:.2f} GB", flush=True)
        (RESULTS / "check.json").write_text(json.dumps({
            "probe_heldout_auc": auc, "rows_per_s_forward": round((len(tr)+len(va))/secs, 1),
            "rows_per_s_train": round(rps, 1), "trainable_params": int(n_par),
            "prefix_tokens": n_lab - 1, "label_token_ids": [int(i) for i in lab_ids.tolist()],
        }, indent=2), encoding="utf-8")
        del probe
        torch.cuda.empty_cache()

    if args.train:
        test_rows = np.arange(ntr, ntr + nte)
        oof, test = {}, {}
        for f in args.folds:
            model, p = train_fold(g, R, torch.as_tensor(np.maximum(y, 0), device=dev), prefix, lab_ids,
                                  y, fit_rows[f], folds[f], f, args.epochs, print)
            oof[f], test[f] = p, predict(model, R, prefix, test_rows)
            np.save(RESULTS / f"oof_fold{f}.npy", p)
            np.save(RESULTS / f"test_fold{f}.npy", test[f])
            print(f"fold {f}: held-out AUC {roc_auc_score(y[folds[f]], p):.6f}", flush=True)
            del model
            torch.cuda.empty_cache()
        np.savez_compressed(RESULTS / "target_last_two_folds.npz",
                            **{f"oof{f}": oof[f] for f in args.folds},
                            **{f"test{f}": test[f] for f in args.folds},
                            **{f"rows{f}": folds[f] for f in args.folds})
        print("saved two-fold OOF and test predictions", flush=True)


if __name__ == "__main__":
    main()
