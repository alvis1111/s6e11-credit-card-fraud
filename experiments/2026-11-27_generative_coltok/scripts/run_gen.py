"""Column-token generative member (target-first Bayes) for S6E11 -- fold-0 decision screen.

Stages (each caches to results/):
  --build      per-column vocabularies + int16 code matrices for train/test/original
  --pretrain   label-free causal training on all rows (train+test+original), random column order
  --finetune   fold-0 inner-train only, label token first, loss on feature slots
  --score      LLR = sum logP(x|y=1) - sum logP(x|y=0) over 8 fixed orders, on inner-val and outer-val
  --blend      rank-logit blend with the tabular control (outer0_M.npz) and AUC gate

Design follows S6E10 7th (GenPure): one token per column, random column order per batch,
causal transformer, 6 layers / width 256, per-column embeddings and tied heads.
"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(r"C:\Users\GEM07\OneDrive\Desktop\s6e11-credit-card-fraud")
EXP = ROOT / "experiments" / "2026-11-27_generative_coltok"
RES = EXP / "results"; RES.mkdir(parents=True, exist_ok=True)
CAT = ['merchant_category', 'card_type', 'auth_method', 'channel', 'device_type']
VOCAB_CAP = 16384


def log(m): print(f"{time.strftime('%H:%M:%S')} {m}", flush=True)


def col_list(df):
    return [c for c in df.columns if c not in ("id", "transaction_id", "is_fraud")]


def build():
    tr = pd.read_csv(ROOT / "data" / "train.csv", dtype=str)
    te = pd.read_csv(ROOT / "data" / "test.csv", dtype=str)
    org = pd.read_csv(ROOT / "data" / "original" / "credit_card_fraud_2026.csv", dtype=str)
    cols = col_list(tr)
    log(f"cols={len(cols)}")
    vocabs, codes = {}, {}
    for c in cols:
        vals = pd.concat([tr[c], te[c], org[c]], ignore_index=True)
        vc = vals.value_counts()
        keep = list(vc.index[:VOCAB_CAP])
        vmap = {v: i + 2 for i, v in enumerate(keep)}   # 0 pad, 1 rare
        vocabs[c] = keep
        codes[c] = (
            tr[c].map(vmap).fillna(1).to_numpy(np.int32),
            te[c].map(vmap).fillna(1).to_numpy(np.int32),
            org[c].map(vmap).fillna(1).to_numpy(np.int32),
        )
        if c in ("amount_usd", "account_balance_usd"):
            log(f"  {c}: uniq={vals.nunique()} kept={len(keep)} rare_rate_tr={(codes[c][0]==1).mean():.3%}")
    np.savez_compressed(RES / "codes.npz",
                        **{f"{c}__{i}": codes[c][i] for c in cols for i in range(3)},
                        vocab_sizes=np.array([len(vocabs[c]) + 2 for c in cols], np.int64))
    (RES / "columns.json").write_text(json.dumps(cols), encoding="utf-8")
    y = tr.is_fraud.astype(float).to_numpy(np.int8)
    yo = org.is_fraud.astype(float).to_numpy(np.int8)
    np.save(RES / "y_train.npy", y); np.save(RES / "y_org.npy", yo)
    log(f"saved codes: train={len(tr)} test={len(te)} org={len(org)} pos={y.sum()}/{yo.sum()}")


class Data:
    def __init__(self):
        z = np.load(RES / "codes.npz")
        self.cols = json.loads((RES / "columns.json").read_text(encoding="utf-8"))
        self.sizes = z["vocab_sizes"]
        self.tr = np.stack([z[f"{c}__0"] for c in self.cols], 1).astype(np.int32)
        self.te = np.stack([z[f"{c}__1"] for c in self.cols], 1).astype(np.int32)
        self.org = np.stack([z[f"{c}__2"] for c in self.cols], 1).astype(np.int32)
        self.y = np.load(RES / "y_train.npy")
        self.yo = np.load(RES / "y_org.npy")


def make_model(ncol, sizes, d=256, layers=6, heads=8):
    import torch, torch.nn as nn
    torch.backends.cuda.matmul.allow_tf32 = True

    class Gen(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.ModuleList([nn.Embedding(int(s), d) for s in sizes])
            self.pos = nn.Embedding(ncol + 1, d)
            self.lab = nn.Embedding(2, d)
            layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True,
                                               norm_first=True, activation="gelu")
            self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            self.head = nn.ModuleList([nn.Linear(d, int(s), bias=False) for s in sizes])
            for h, e in zip(self.head, self.emb):
                h.weight = e.weight

        def forward(self, x, cols, has_label):
            B, T = x.shape
            dev = x.device
            h = self.pos(torch.arange(T, device=dev))[None].expand(B, T, -1).clone()
            off = 1 if has_label else 0
            if has_label:
                h[:, 0] = self.lab(x[:, 0])
            for j in range(cols.shape[0]):
                h[:, j + off] = h[:, j + off] + self.emb[cols[j]](x[:, j + off])
            mask = torch.triu(torch.ones(T, T, device=dev, dtype=torch.bool), 1)
            return self.enc(h, mask=mask)

    return Gen()


def pretrain(epochs=6, bs=512, lr=3e-4):
    import torch, torch.nn as nn
    d = Data(); ncol = len(d.cols)
    X = np.concatenate([d.tr, d.te, d.org], 0)
    m = make_model(ncol, d.sizes).cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=lr)
    cols = torch.arange(ncol, device="cuda")
    N = len(X); rng = np.random.default_rng(0)
    for ep in range(epochs):
        t0 = time.time(); tot = 0.0; nb = 0
        for s in range(0, N, bs):
            idx = np.arange(s, min(s + bs, N))
            perm = rng.permutation(ncol)
            xb = torch.from_numpy(X[np.ix_(idx, perm)]).cuda()
            with torch.autocast("cuda", torch.bfloat16):
                h = m(xb, cols, has_label=False)
                loss = sum(nn.functional.cross_entropy(m.head[cols[j]](h[:, j]).float(), xb[:, j].long()) for j in range(ncol)) / ncol
            loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
            tot += float(loss); nb += 1
        log(f"pretrain ep{ep+1}/{epochs} loss={tot/nb:.4f} {time.time()-t0:.0f}s")
    torch.save({"sd": m.state_dict(), "sizes": d.sizes}, RES / "pretrain.pt")
    log("pretrain saved")


def finetune(fold=0, epochs=24, bs=512, lr=5e-5):
    import torch, torch.nn as nn
    from sklearn.model_selection import StratifiedKFold
    d = Data(); ncol = len(d.cols)
    y = d.y
    splits = list(StratifiedKFold(5, shuffle=True, random_state=314159).split(np.zeros(len(y)), y))
    otr, ova = splits[fold]
    inner = list(StratifiedKFold(4, shuffle=True, random_state=42).split(np.zeros(len(otr)), y[otr]))
    it, iv = inner[0]
    tr_i, va_i = otr[it], otr[iv]
    np.save(RES / f"fold{fold}_idx.npy", np.array([0]))  # placeholder, real indices below
    np.savez(RES / f"fold{fold}_splits.npz", tr_i=tr_i, va_i=va_i, ova=ova)

    ck = torch.load(RES / "pretrain.pt", map_location="cuda")
    m = make_model(ncol, ck["sizes"]).cuda()
    missing = m.load_state_dict(ck["sd"], strict=False)
    log(f"loaded pretrain (missing={len(missing.missing_keys)})")
    opt = torch.optim.AdamW(m.parameters(), lr=lr)
    cols = torch.arange(ncol, device="cuda")
    Xtr = d.tr[tr_i]; ytr = y[tr_i]
    N = len(Xtr); rng = np.random.default_rng(fold)
    for ep in range(epochs):
        t0 = time.time(); tot = 0.0; nb = 0
        order = rng.permutation(N)
        for s in range(0, N, bs):
            b = order[s:s + bs]
            perm = rng.permutation(ncol)
            xb = np.empty((len(b), ncol + 1), np.int32)
            xb[:, 0] = ytr[b]
            xb[:, 1:] = Xtr[np.ix_(b, perm)]
            xb = torch.from_numpy(xb).cuda()
            with torch.autocast("cuda", torch.bfloat16):
                h = m(xb, cols, has_label=True)
                loss = sum(nn.functional.cross_entropy(m.head[cols[j]](h[:, j + 1]).float(), xb[:, j + 1].long()) for j in range(ncol)) / ncol
            loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
            tot += float(loss); nb += 1
        log(f"finetune ep{ep+1}/{epochs} loss={tot/nb:.4f} {time.time()-t0:.0f}s")
        torch.save({"sd": m.state_dict(), "sizes": d.sizes}, RES / f"fold{fold}_ft.pt")
    log("finetune saved")


def score(fold=0, orders=8, bs=512):
    import torch, torch.nn as nn
    d = Data(); ncol = len(d.cols)
    sp = np.load(RES / f"fold{fold}_splits.npz")
    ck = torch.load(RES / f"fold{fold}_ft.pt", map_location="cuda")
    m = make_model(ncol, ck["sizes"]).cuda(); m.load_state_dict(ck["sd"]); m.eval()
    cols = torch.arange(ncol, device="cuda")
    rng = np.random.default_rng(12345)
    perms = [rng.permutation(ncol) for _ in range(orders)]

    def llr(X, idx):
        out = []
        for s in range(0, len(idx), bs):
            b = idx[s:s + bs]
            acc = np.zeros(len(b), np.float64)
            for perm in perms:
                xb = np.empty((len(b), ncol + 1), np.int32)
                xb[:, 1:] = X[np.ix_(b, perm)]
                tot0 = np.zeros(len(b)); tot1 = np.zeros(len(b))
                for yv, tot in ((0, tot0), (1, tot1)):
                    xb[:, 0] = yv
                    xt = torch.from_numpy(xb).cuda()
                    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                        h = m(xt, cols, has_label=True)
                        lp = 0.0
                        for j in range(ncol):
                            lp = lp + torch.log_softmax(m.head[cols[j]](h[:, j + 1]).float(), -1).gather(
                                1, xt[:, j + 1:j + 2].long()).squeeze(1)
                    tot[:] = lp.float().cpu().numpy()
                acc += (tot1 - tot0)
            out.append(acc / len(perms))
        return np.concatenate(out)

    res = {}
    for name, idx in (("va", sp["va_i"]), ("ova", sp["ova"])):
        t0 = time.time()
        res[name] = llr(d.tr, idx)
        log(f"scored {name}: n={len(idx)} {time.time()-t0:.0f}s")
    np.savez(RES / f"fold{fold}_llr.npz", llr_va=res["va"], llr_ova=res["ova"])


def blend(fold=0):
    from scipy.stats import rankdata, spearmanr
    from sklearn.metrics import roc_auc_score
    d = Data(); y = d.y
    sp = np.load(RES / f"fold{fold}_splits.npz")
    ll = np.load(RES / f"fold{fold}_llr.npz")
    M = np.load(ROOT / "experiments" / "2026-11-27_snap_features" / "results" / "outer0_M.npz")
    assert np.array_equal(M["outer_index"], sp["ova"])
    base = M["outer_pred"]; yy = y[sp["ova"]]
    r_base = rankdata(base) / len(base); r_gen = rankdata(ll["llr_ova"]) / len(ll["llr_ova"])
    out = {"gen_auc": float(roc_auc_score(yy, ll["llr_ova"])),
           "base_auc": float(roc_auc_score(yy, base)),
           "spearman_base_gen": float(spearmanr(base, ll["llr_ova"]).correlation)}
    for w in (0.05, 0.10, 0.15, 0.20, 0.30):
        bl = (1 - w) * r_base + w * r_gen
        out[f"blend_{int(w*100)}"] = float(roc_auc_score(yy, bl))
        out[f"delta_{int(w*100)}"] = out[f"blend_{int(w*100)}"] - out["base_auc"]
    print(json.dumps(out, indent=1))
    (RES / f"fold{fold}_blend.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["build", "pretrain", "finetune", "score", "blend"])
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None)
    a = ap.parse_args()
    if a.stage == "build": build()
    elif a.stage == "pretrain": pretrain(*( (a.epochs,) if a.epochs else () ))
    elif a.stage == "finetune": finetune(fold=a.fold, *((a.epochs,) if a.epochs else ()))
    elif a.stage == "score": score(fold=a.fold)
    elif a.stage == "blend": blend(fold=a.fold)
