"""Column-token generative member (target-first Bayes) for S6E11 -- fold-0 decision screen.

Sequence per row: [label] f_1 ... f_24 with a random column order per batch.
Causal transformer; **position p predicts slot p+1** using that slot's column head (proper next-token shift:
the token's own embedding never enters its own prediction). The label slot conditions every feature
likelihood, so LLR = sum logP(x|y=1) - sum logP(x|y=0).

Stages (cached under results/): build | pretrain | finetune | score | blend
Design follows S6E10 7th (GenPure): 6 layers / width 256 / per-column embeddings, tied heads.
"""
import argparse, json, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(r"C:\Users\GEM07\OneDrive\Desktop\s6e11-credit-card-fraud")
EXP = ROOT / "experiments" / "2026-11-27_generative_coltok"
RES = EXP / "results"; RES.mkdir(parents=True, exist_ok=True)
VOCAB_CAP = 16384


def log(m): print(f"{time.strftime('%H:%M:%S')} {m}", flush=True)


def build():
    tr = pd.read_csv(ROOT / "data" / "train.csv", dtype=str)
    te = pd.read_csv(ROOT / "data" / "test.csv", dtype=str)
    org = pd.read_csv(ROOT / "data" / "original" / "credit_card_fraud_2026.csv", dtype=str)
    cols = [c for c in tr.columns if c not in ("id", "transaction_id", "is_fraud")]
    codes, sizes = {}, []
    for c in cols:
        vals = pd.concat([tr[c], te[c], org[c]], ignore_index=True)
        keep = list(vals.value_counts().index[:VOCAB_CAP])
        vmap = {v: i + 2 for i, v in enumerate(keep)}          # 0 = BOS/pad, 1 = rare
        codes[c] = tuple(df[c].map(vmap).fillna(1).to_numpy(np.int32) for df in (tr, te, org))
        sizes.append(len(keep) + 2)
        if c in ("amount_usd", "account_balance_usd"):
            log(f"  {c}: uniq={vals.nunique()} kept={len(keep)} rare_rate={(codes[c][0]==1).mean():.3%}")
    np.savez_compressed(RES / "codes.npz",
                        **{f"{c}__{i}": codes[c][i] for c in cols for i in range(3)},
                        vocab_sizes=np.array(sizes, np.int64))
    (RES / "columns.json").write_text(json.dumps(cols), encoding="utf-8")
    y = tr.is_fraud.astype(float).to_numpy(np.int8)
    yo = org.is_fraud.astype(float).to_numpy(np.int8)
    np.save(RES / "y_train.npy", y); np.save(RES / "y_org.npy", yo)
    log(f"cols={len(cols)} train={len(tr)} test={len(te)} org={len(org)} pos={y.sum()}/{yo.sum()}")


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
            self.head = nn.ModuleList([nn.Linear(d, int(s), bias=False) for s in sizes])
            for h, e in zip(self.head, self.emb):
                nn.init.normal_(e.weight, std=0.02)     # GPT-2 style init on tied weights
                h.weight = e.weight
            self.ln_f = nn.LayerNorm(d)
            self.pos = nn.Embedding(ncol + 1, d)
            self.lab = nn.Embedding(2, d)
            self.bos = nn.Embedding(1, d)
            layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True,
                                               norm_first=True, activation="gelu")
            self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)

        def forward(self, x, perm, has_label):
            B, T = x.shape
            dev = x.device
            h = self.pos(torch.arange(T, device=dev))[None].expand(B, T, -1).clone()
            if has_label:
                h[:, 0] = self.lab(x[:, 0])
            else:
                h[:, 0] = self.bos(torch.zeros(B, dtype=torch.long, device=dev))
            for j in range(len(perm)):
                h[:, j + 1] = h[:, j + 1] + self.emb[int(perm[j])](x[:, j + 1])
            mask = torch.triu(torch.ones(T, T, device=dev, dtype=torch.bool), 1)
            return self.ln_f(self.enc(h, mask=mask))

    return Gen()


def _loss(m, xb, perm, ncol):
    import torch.nn as nn
    h = m(xb, perm, True)
    tot = 0.0
    for j in range(ncol):
        tot = tot + nn.functional.cross_entropy(m.head[int(perm[j])](h[:, j]).float(), xb[:, j + 1].long())
    return tot / ncol


def pretrain(epochs=4, bs=512, lr=3e-4):
    import torch
    d = Data(); ncol = len(d.cols)
    X = np.concatenate([d.tr, d.te, d.org], 0)
    m = make_model(ncol, d.sizes).cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=lr)
    N = len(X); rng = np.random.default_rng(0)
    for ep in range(epochs):
        t0 = time.time(); tot = 0.0; nb = 0
        order = rng.permutation(N)
        for s in range(0, N, bs):
            b = order[s:s + bs]
            perm = rng.permutation(ncol)
            xb = np.empty((len(b), ncol + 1), np.int32)
            xb[:, 0] = 0
            xb[:, 1:] = X[np.ix_(b, perm)]
            xb = torch.from_numpy(xb).cuda()
            with torch.autocast("cuda", torch.bfloat16):
                loss = _loss(m, xb, perm, ncol)
            loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
            tot += float(loss.detach()); nb += 1
        log(f"pretrain ep{ep+1}/{epochs} loss={tot/nb:.4f} {time.time()-t0:.0f}s")
        torch.save({"sd": m.state_dict(), "sizes": d.sizes}, RES / "pretrain.pt")
    log("pretrain saved")


def finetune(fold=0, epochs=16, bs=512, lr=5e-5):
    import torch
    from sklearn.model_selection import StratifiedKFold
    d = Data(); ncol = len(d.cols); y = d.y
    splits = list(StratifiedKFold(5, shuffle=True, random_state=314159).split(np.zeros(len(y)), y))
    otr, ova = splits[fold]
    inner = list(StratifiedKFold(4, shuffle=True, random_state=42).split(np.zeros(len(otr)), y[otr]))
    it, iv = inner[0]
    tr_i, va_i = otr[it], otr[iv]
    np.savez(RES / f"fold{fold}_splits.npz", tr_i=tr_i, va_i=va_i, ova=ova)

    ck = torch.load(RES / "pretrain.pt", map_location="cuda", weights_only=False)
    m = make_model(ncol, ck["sizes"]).cuda(); m.load_state_dict(ck["sd"])
    opt = torch.optim.AdamW(m.parameters(), lr=lr)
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
                loss = _loss(m, xb, perm, ncol)
            loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
            tot += float(loss.detach()); nb += 1
        log(f"finetune ep{ep+1}/{epochs} loss={tot/nb:.4f} {time.time()-t0:.0f}s")
        torch.save({"sd": m.state_dict(), "sizes": d.sizes}, RES / f"fold{fold}_ft.pt")
    log("finetune saved")


def score(fold=0, orders=8, bs=512):
    import torch
    d = Data(); ncol = len(d.cols)
    sp = np.load(RES / f"fold{fold}_splits.npz")
    ck = torch.load(RES / f"fold{fold}_ft.pt", map_location="cuda", weights_only=False)
    m = make_model(ncol, ck["sizes"]).cuda(); m.load_state_dict(ck["sd"]); m.eval()
    rng = np.random.default_rng(12345)
    perms = [rng.permutation(ncol) for _ in range(orders)]

    def llr(X, idx):
        out = []
        for s in range(0, len(idx), bs):
            b = idx[s:s + bs]
            acc = np.zeros(len(b), np.float64)
            for perm in perms:
                logs = {}
                for yv in (0, 1):
                    xb = np.empty((len(b), ncol + 1), np.int32)
                    xb[:, 0] = yv
                    xb[:, 1:] = X[np.ix_(b, perm)]
                    xt = torch.from_numpy(xb).cuda()
                    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                        h = m(xt, perm, True)
                        lp = 0.0
                        for j in range(ncol):
                            lp = lp + torch.log_softmax(m.head[int(perm[j])](h[:, j]).float(), -1).gather(
                                1, xt[:, j + 1:j + 2].long()).squeeze(1)
                    logs[yv] = lp.float().cpu().numpy()
                acc += logs[1] - logs[0]
            out.append(acc / len(perms))
        return np.concatenate(out)

    for name, idx in (("va", sp["va_i"]), ("ova", sp["ova"])):
        t0 = time.time(); arr = llr(d.tr, idx)
        np.save(RES / f"fold{fold}_llr_{name}.npy", arr)
        log(f"scored {name}: n={len(idx)} {time.time()-t0:.0f}s")


def blend(fold=0):
    from scipy.stats import rankdata, spearmanr
    from sklearn.metrics import roc_auc_score
    d = Data(); y = d.y
    sp = np.load(RES / f"fold{fold}_splits.npz")
    ll = np.load(RES / f"fold{fold}_llr_ova.npy")
    M = np.load(ROOT / "experiments" / "2026-11-27_snap_features" / "results" / "outer0_M.npz")
    assert np.array_equal(M["outer_index"], sp["ova"]), "fold mismatch"
    base = M["outer_pred"]; yy = y[sp["ova"]]
    r_base = rankdata(base) / len(base); r_gen = rankdata(ll) / len(ll)
    out = {"gen_auc": float(roc_auc_score(yy, ll)),
           "base_auc": float(roc_auc_score(yy, base)),
           "spearman_base_gen": float(spearmanr(base, ll).correlation)}
    for w in (0.05, 0.10, 0.15, 0.20, 0.30):
        bl = (1 - w) * r_base + w * r_gen
        out[f"blend_{int(w*100)}"] = float(roc_auc_score(yy, bl))
        out[f"delta_{int(w*100)}"] = out[f"blend_{int(w*100)}"] - out["base_auc"]
    print(json.dumps(out, indent=1))
    (RES / f"fold{fold}_blend.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["build", "pretrain", "finetune", "score", "blend"])
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None)
    a = ap.parse_args()
    if a.stage == "build": build()
    elif a.stage == "pretrain": pretrain(*((a.epochs,) if a.epochs else ()))
    elif a.stage == "finetune": finetune(a.fold, *((a.epochs,) if a.epochs else ()))
    elif a.stage == "score": score(a.fold)
    elif a.stage == "blend": blend(a.fold)
