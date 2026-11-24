"""Direction A: Qwen2.5-0.5B single-digit tokenizer, target-first Bayes LLR, fold 0.

Same code runs locally (SMOKE=1) and on Kaggle (default).
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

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

MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen2.5-0.5B")
MAX_LEN = 96 if SMOKE else 160
BS = 4 if SMOKE else 24
TRAIN_BUDGET_S = 120.0 if SMOKE else 4.5 * 3600
TOTAL_BUDGET_S = 300.0 if SMOKE else 8.2 * 3600
K_EVAL = 3
SEED = 42

NUM = ["amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km",
       "card_age_months", "customer_age", "account_balance_usd", "cvv_retry_count",
       "velocity_score", "time_of_day_hour", "day_of_week", "merchant_risk_score", "prior_disputes"]
CAT = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
FLAG = ["is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch",
        "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]
FIELDS = NUM + CAT + FLAG
LETTERS = [chr(ord("a") + i) for i in range(len(FIELDS))]
assert len(FIELDS) == 24, len(FIELDS)
_RNG = np.random.default_rng(2026)
EVAL_ORDERS = [np.arange(len(FIELDS)), np.arange(len(FIELDS))[::-1], _RNG.permutation(len(FIELDS))]

T0 = time.time()


def log(msg, fh=None):
    line = f"[{time.time() - T0:7.1f}s] {msg}"
    print(line, flush=True)
    if fh:
        fh.write(line + "\n")
        fh.flush()


def fmt(v, col):
    if col in CAT:
        return str(v)
    if col in FLAG:
        return "1" if float(v) > 0 else "0"
    f = float(v)
    if f == int(f) and abs(f) < 1e9:
        return str(int(f))
    return f"{f:g}"


def build_texts(df, perms):
    """perms: [n, 24] field order per row. Returns (texts, spans of field values)."""
    vals = {c: [fmt(v, c) for v in df[c].to_numpy()] for c in FIELDS}
    n = len(df)
    texts, spans = [], []
    for i in range(n):
        parts, sp, pos = [], [], 0
        for j in perms[i]:
            v = vals[FIELDS[j]][i]
            piece = f"{LETTERS[j]}={v}|"
            start = pos + 2
            parts.append(piece)
            sp.append((start, start + len(v)))
            pos += len(piece)
        texts.append("".join(parts))
        spans.append(sp)
    return texts, spans


def perms_fixed(n, order):
    return np.tile(np.asarray(order, dtype=int), (n, 1))


def perms_random(n, rng):
    return np.array([rng.permutation(len(FIELDS)) for _ in range(n)])


def tokenize(texts, spans, tok, chunk=20000):
    out_ids, out_mask = [], []
    for s0 in range(0, len(texts), chunk):
        enc = tok(texts[s0:s0 + chunk], add_special_tokens=False, truncation=True, max_length=MAX_LEN - 1,
                  return_offsets_mapping=True)
        for ids, offs, sp in zip(enc["input_ids"], enc["offset_mapping"], spans[s0:s0 + chunk]):
            if len(ids) == 0:
                ids = [tok.eos_token_id]
                offs = [(0, 0)]
            starts = np.array([s for s, _ in sp], dtype=np.int64)
            ends = np.array([e for _, e in sp], dtype=np.int64)
            tok_starts = np.array([s for s, _ in offs], dtype=np.int64)
            idx = np.searchsorted(starts, tok_starts, side="right") - 1
            ok = (idx >= 0) & (tok_starts < ends[np.clip(idx, 0, len(ends) - 1)])
            out_ids.append(np.asarray(ids, dtype=np.int32))
            out_mask.append(ok.astype(np.uint8))
    return out_ids, out_mask


class LoRALinear(nn.Module):
    """Minimal LoRA wrapper: base weight frozen, low-rank update trained."""

    def __init__(self, base, r=16, alpha=32, dropout=0.05):
        super().__init__()
        self.base = base
        self.scale = alpha / r
        self.A = nn.Parameter(torch.zeros(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        out = self.base(x)
        h = self.drop(x).to(self.A.dtype)
        return out + ((h @ self.A.t()) @ self.B.t()).to(out.dtype) * self.scale


TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def inject_lora(model, r=16, alpha=32):
    for p_ in model.parameters():
        p_.requires_grad = False
    replaced = 0
    for name, module in list(model.named_modules()):
        if not name.endswith(TARGETS):
            continue
        parent = model.get_submodule(name.rsplit(".", 1)[0])
        child = name.rsplit(".", 1)[1]
        setattr(parent, child, LoRALinear(module, r=r, alpha=alpha))
        replaced += 1
    for p_ in model.parameters():
        if p_.requires_grad:
            p_.data = p_.data.float()
    return replaced


class Rows(torch.utils.data.Dataset):
    def __init__(self, ids, masks, targets):
        self.ids, self.masks, self.targets = ids, masks, targets

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return self.ids[i], self.masks[i], self.targets[i]


def collate(batch, pad_id):
    B = len(batch)
    L = max(len(x[0]) for x in batch)
    ids = np.full((B, L), pad_id, dtype=np.int64)
    m = np.zeros((B, L), dtype=np.uint8)
    y = np.zeros(B, dtype=np.int64)
    for i, (a, b, c) in enumerate(batch):
        ids[i, :len(a)] = a
        m[i, :len(b)] = b
        y[i] = c
    return torch.from_numpy(ids), torch.from_numpy(m), torch.from_numpy(y)


def prefix_ids(tok, label):
    return tok(f"{label}|", add_special_tokens=False)["input_ids"]


def masked_nll(inner, ids, mask, labels, chunk=1024):
    """Sum NLL over value tokens; ids include prefix, mask covers value tokens (aligned)."""
    hidden = inner.model(input_ids=ids).last_hidden_state[:, :-1]
    tgt = ids[:, 1:]
    m = mask[:, 1:].bool()
    h = hidden[m]
    t = tgt[m]
    if h.numel() == 0:
        return torch.zeros(ids.shape[0], device=ids.device), torch.zeros(ids.shape[0], device=ids.device)
    total = torch.zeros(h.shape[0], device=ids.device)
    for i in range(0, h.shape[0], chunk):
        logits = inner.lm_head(h[i:i + chunk]).float()
        total[i:i + chunk] = -F.log_softmax(logits, dim=-1).gather(1, t[i:i + chunk].unsqueeze(1)).squeeze(1)
    # scatter back to rows
    row_idx = m.nonzero(as_tuple=False)[:, 0]
    out = torch.zeros(ids.shape[0], device=ids.device).index_add_(0, row_idx, total)
    cnt = torch.zeros(ids.shape[0], device=ids.device).index_add_(0, row_idx, torch.ones_like(total))
    return out, cnt


def main():
    with open(OUT / "train_log.txt", "w", encoding="utf-8") as fh:
        log(f"SMOKE={SMOKE} torch={torch.__version__} cuda={torch.cuda.is_available()}", fh)
        if not (ROOT / "train.csv").exists():
            import os as _os
            listing = []
            for base in ("/kaggle/input", "/kaggle/input/competitions"):
                if Path(base).exists():
                    listing += [f"{base}/{x}" for x in sorted(_os.listdir(base))[:20]]
            log(f"train.csv missing under {ROOT}; inputs: {listing}", fh)
            raise SystemExit(f"no train.csv (ROOT={ROOT})")
        df = pd.read_csv(ROOT / "train.csv")
        if SMOKE:
            df = df.groupby("is_fraud", group_keys=False).head(32).reset_index(drop=True)
        log(f"rows={len(df)} fraud={int(df.is_fraud.sum())}", fh)

        folds = np.empty(len(df), dtype=int)
        for f, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(df[["id"]], df.is_fraud)):
            folds[va] = f
        tr = np.where(folds != 0)[0]
        va = np.where(folds == 0)[0]
        if SMOKE:
            tr, va = tr[:48], va[:16]
        log(f"train={len(tr)} val={len(va)}", fh)

        tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            attn_implementation="eager")
        model.config.use_cache = False
        n_lora = inject_lora(model, r=16, alpha=32)
        log(f"lora layers={n_lora}", fh)
        if torch.cuda.is_available() and os.environ.get("QWEN_GC", "0") == "1":
            model.gradient_checkpointing_enable()
            model.enable_input_require_grads()
        model.train()
        log(f"trainable={sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6:.1f}M", fh)

        # ---- tokenize training rows (labelled with their true label) ----
        ids_tr, mask_tr, y_tr = [], [], []
        pids = {0: prefix_ids(tok, "normal"), 1: prefix_ids(tok, "fraud")}
        trsub = df.iloc[tr].reset_index(drop=True)
        texts, spans = build_texts(trsub, perms_random(len(trsub), np.random.default_rng(SEED)))
        ii, mm = tokenize(texts, spans, tok)
        for j in range(len(trsub)):
            lab = int(trsub.is_fraud[j])
            p = np.asarray(pids[lab], dtype=np.int32)
            ids_tr.append(np.concatenate([p, ii[j]]))
            mask_tr.append(np.concatenate([np.zeros(len(p), np.uint8), mm[j]]))
            y_tr.append(lab)
        log(f"tokenized train: {len(trsub)}", fh)
        ds = Rows(ids_tr, mask_tr, y_tr)
        dl = torch.utils.data.DataLoader(ds, batch_size=BS, shuffle=True, collate_fn=lambda b: collate(b, tok.pad_token_id))

        inner = model
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4, weight_decay=0.0)
        steps_per_epoch = len(dl)
        total_steps = min(steps_per_epoch, 200000)
        sched = get_cosine_schedule_with_warmup(opt, int(0.03 * total_steps), total_steps)
        scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(dev)

        step, t_start, tok_seen = 0, time.time(), 0
        model.train()
        stop = False
        for ep in range(1):
            for ids, m, y in dl:
                if time.time() - t_start > TRAIN_BUDGET_S:
                    log(f"train budget hit at step {step}", fh)
                    stop = True
                    break
                ids, m = ids.to(dev), m.to(dev)
                with torch.autocast(device_type=dev, dtype=torch.float16, enabled=dev == "cuda"):
                    nll, cnt = masked_nll(inner, ids, m, y)
                    loss = (nll / cnt.clamp(min=1)).mean()
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                tok_seen += int(m.sum())
                step += 1
                if step % 100 == 0:
                    log(f"step {step} loss {loss.item():.4f} tok/s {tok_seen/(time.time()-t_start):.0f}", fh)
            if stop:
                break
        train_elapsed = time.time() - t_start
        log(f"trained steps={step} tokens={tok_seen} elapsed={train_elapsed:.0f}s", fh)
        if torch.cuda.is_available():
            log(f"peak vram {torch.cuda.max_memory_allocated()/2**30:.2f} GiB", fh)
        try:
            torch.save({n: p_.detach().cpu() for n, p_ in model.named_parameters() if p_.requires_grad},
                       OUT / "lora.pt")
            log(f"adapter saved to {OUT / 'lora.pt'}", fh)
        except Exception as exc:
            log(f"adapter save failed: {exc}", fh)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # ---- score fold 0 val: 2 orders x 2 labels ----
        model.eval()
        nll = np.zeros((len(va), 2), dtype=np.float64)
        cnt = np.zeros((len(va), 2), dtype=np.int64)
        sub = df.iloc[va].reset_index(drop=True)
        partial = False
        orders_done = 0
        with torch.no_grad():
            for k, order in enumerate(EVAL_ORDERS):
                if time.time() - T0 > TOTAL_BUDGET_S - 180:
                    log(f"total budget guard hit before order {k}; partial scores", fh)
                    partial = True
                    break
                texts, spans = build_texts(sub, perms_fixed(len(sub), order))
                ii, mm = tokenize(texts, spans, tok)
                seqs, metas = [], []
                for j in range(len(sub)):
                    for lab in (0, 1):
                        p = np.asarray(pids[lab], dtype=np.int32)
                        seqs.append((np.concatenate([p, ii[j]]), np.concatenate([np.zeros(len(p), np.uint8), mm[j]])))
                        metas.append((j, lab))
                for s in range(0, len(seqs), BS * 2):
                    batch = seqs[s:s + BS * 2]
                    ids_t, m_t, _ = collate([(a, b, 0) for a, b in batch], tok.pad_token_id)
                    ids_t, m_t = ids_t.to(dev), m_t.to(dev)
                    with torch.autocast(device_type=dev, dtype=torch.float16, enabled=dev == "cuda"):
                        tot, c = masked_nll(inner, ids_t, m_t, None)
                    tot = tot.float().cpu().numpy()
                    c = c.float().cpu().numpy()
                    for bi, (j, lab) in enumerate(metas[s:s + BS * 2]):
                        nll[j, lab] += float(tot[bi])
                        cnt[j, lab] += int(c[bi])
                orders_done = k + 1
                log(f"scored order {k}: {orders_done*len(sub)*2} seqs", fh)

        d = (nll[:, 0] / np.maximum(cnt[:, 0], 1)) - (nll[:, 1] / np.maximum(cnt[:, 1], 1))
        if orders_done == 0:
            raise SystemExit("scoring never started")
        yv = df.is_fraud.to_numpy()[va]
        from sklearn.metrics import roc_auc_score
        auc = float(roc_auc_score(yv, d))
        res = {"model": MODEL_ID, "smoke": SMOKE, "val_rows": int(len(va)), "fraud": int(yv.sum()),
               "auc_d": auc, "steps": step, "tokens_seen": tok_seen, "peak_vram_gib": round(torch.cuda.max_memory_allocated()/2**30, 2) if torch.cuda.is_available() else 0.0,
               "train_seconds": round(train_elapsed, 1), "elapsed_total_s": round(time.time() - T0, 1), "max_len": MAX_LEN,
               "train_budget_s": TRAIN_BUDGET_S, "partial": partial, "orders_done": orders_done}
        np.save(OUT / "d_fold0.npy", d)
        np.save(OUT / "ids_fold0.npy", df.id.to_numpy()[va])
        np.save(OUT / "nll_fold0.npy", nll)
        (OUT / "summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        log(f"AUC(d)={auc:.9f}", fh)


if __name__ == "__main__":
    main()
