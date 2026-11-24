"""Two-fold test of an auxiliary no-flag fraud loss.

Arms (identical architecture, rows, seeds, epochs):
  control   : BCE(main head, all rows)
  treatment : BCE(main head, all rows) + lam * BCE(aux head, no-flag rows only)

Local smoke:  python train_aux.py --smoke --data-dir ../../../data/playground-series-s6e11 --out ../results_smoke
Kaggle:       python train_aux.py --data-dir /kaggle/input/playground-series-s6e11 --out /kaggle/working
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
from sklearn.model_selection import StratifiedKFold

FLAGS = [
    "cvv_retry_count", "prior_disputes", "is_new_merchant", "is_foreign_transaction",
    "used_vpn", "ip_country_mismatch", "billing_shipping_mismatch",
    "is_ai_generated_scam_attempt",
]
CATS = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
LOGGED = ["amount_usd", "distance_from_home_km", "account_balance_usd"]


class Net(nn.Module):
    def __init__(self, n_num: int, cards: list[int], hidden: int = 256, p: float = 0.1):
        super().__init__()
        dims = [min(16, max(2, int(np.ceil(np.sqrt(c))))) for c in cards]
        self.embs = nn.ModuleList([nn.Embedding(c + 1, d) for c, d in zip(cards, dims)])
        d_in = n_num + sum(dims)
        self.trunk = nn.Sequential(
            nn.Linear(d_in, hidden), nn.BatchNorm1d(hidden), nn.SiLU(), nn.Dropout(p),
            nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.SiLU(), nn.Dropout(p),
        )
        self.main = nn.Linear(hidden, 1)
        self.aux = nn.Linear(hidden, 1)

    def forward(self, xn, xc):
        e = [emb(xc[:, i]) for i, emb in enumerate(self.embs)]
        h = self.trunk(torch.cat([xn, *e], dim=1))
        return self.main(h).squeeze(1), self.aux(h).squeeze(1)


def signed_log1p(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x))


def resolve_data_dir(raw: str) -> Path:
    p = Path(raw)
    if (p / "train.csv").exists():
        return p
    root = Path("/kaggle/input")
    if root.exists():
        hits = sorted(h for h in root.rglob("train.csv") if "playground-series-s6e11" in str(h))
        if hits:
            print("resolved data dir:", hits[0].parent, flush=True)
            return hits[0].parent
        raise SystemExit(f"no train.csv under /kaggle/input; tree={[str(x) for x in root.iterdir()]}")
    raise SystemExit(f"missing {p}")


def load_frames(data_dir: Path):
    tr = pd.read_csv(data_dir / "train.csv")
    te = pd.read_csv(data_dir / "test.csv")
    for df in (tr, te):
        for c in LOGGED:
            df[c] = signed_log1p(df[c].to_numpy(dtype=np.float64)).astype(np.float32)
    feat_cols = [c for c in tr.columns if c not in ("id", "is_fraud")]
    num_cols = [c for c in feat_cols if c not in CATS]
    cards = []
    for c in CATS:
        cats = pd.Index(sorted(tr[c].astype(str).unique()))
        mapping = {v: i + 1 for i, v in enumerate(cats)}  # 0 = unknown
        tr[c] = tr[c].astype(str).map(mapping).fillna(0).astype(np.int64)
        te[c] = te[c].astype(str).map(mapping).fillna(0).astype(np.int64)
        cards.append(len(cats))
    return tr, te, num_cols, cards


def make_folds(ids: np.ndarray, y: np.ndarray) -> np.ndarray:
    folds = np.empty(len(y), dtype=np.int64)
    for f, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(ids, y)):
        folds[va] = f
    return folds


@torch.no_grad()
def predict(model: Net, xn: torch.Tensor, xc: torch.Tensor, bs: int = 32768) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(xn), bs):
        logit, _ = model(xn[i:i + bs], xc[i:i + bs])
        out.append(logit.float().cpu().numpy())
    return np.concatenate(out)


def train_arm(arm: str, lam: float, tr_idx, va_idx, Xn, Xc, y, clean, test_xn, test_xc,
              hidden: int, epochs: int, batch: int, seed: int, device: str, log: list,
              pos_weight: float, y_np: np.ndarray) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = Net(Xn.shape[1], CARDS, hidden=hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    bce = nn.BCEWithLogitsLoss()
    bce_aux = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))

    xn_tr, xc_tr, y_tr, cl_tr = Xn[tr_idx], Xc[tr_idx], y[tr_idx], clean[tr_idx]
    n = len(tr_idx)
    history = []
    t0 = time.time()
    for epoch in range(epochs):
        model.train()
        g = torch.Generator()  # CPU generator: identical permutation for both arms
        g.manual_seed(seed * 1000 + epoch)
        perm = torch.randperm(n, generator=g).to(device)
        total, seen = 0.0, 0
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            logit_m, logit_a = model(xn_tr[idx], xc_tr[idx])
            loss = bce(logit_m, y_tr[idx])
            if lam > 0:
                m = cl_tr[idx]
                if bool(m.any()):
                    loss = loss + lam * bce_aux(logit_a[m], y_tr[idx][m])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
            seen += len(idx)
        sched.step()
        va_auc = float(roc_auc(y_np[va_idx], predict(model, Xn[va_idx], Xc[va_idx])))
        history.append({"epoch": epoch, "loss": total / seen, "val_auc": va_auc})
        log.append(f"[{arm}] epoch {epoch:02d} loss {total / seen:.5f} val_auc {va_auc:.9f}")
        print(log[-1], flush=True)

    val_logit = predict(model, Xn[va_idx], Xc[va_idx])
    test_logit = predict(model, test_xn, test_xc)
    return {"val_logit": val_logit, "test_logit": test_logit, "history": history,
            "seconds": time.time() - t0, "auc": history[-1]["val_auc"]}


def roc_auc(y: np.ndarray, s: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/kaggle/input/playground-series-s6e11")
    ap.add_argument("--out", default="/kaggle/working")
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--lam", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data_dir = resolve_data_dir(args.data_dir)

    global CARDS
    tr, te, num_cols, CARDS = load_frames(data_dir)
    if args.smoke:
        tr = tr.iloc[:60000].reset_index(drop=True)
        args.epochs, args.batch, args.hidden = min(args.epochs, 2), 2048, 64
        args.device = "cpu"
    ids = tr["id"].to_numpy()
    y_np = tr["is_fraud"].to_numpy(dtype=np.float32)
    folds = make_folds(ids, tr["is_fraud"].to_numpy())
    clean_np = tr[FLAGS].eq(0).all(axis=1).to_numpy()

    print(f"rows {len(tr)}  positives {int(y_np.sum())}  clean {int(clean_np.sum())} "
          f"(frauds {int(y_np[clean_np].sum())})  cats cards {CARDS}", flush=True)
    print(f"folds {np.bincount(folds).tolist()}  device {args.device}", flush=True)

    Xn_np = tr[num_cols].to_numpy(dtype=np.float32)
    Xc_np = tr[CATS].to_numpy(dtype=np.int64)
    Tn_np = te[num_cols].to_numpy(dtype=np.float32)
    Tc_np = te[CATS].to_numpy(dtype=np.int64)

    # per-fold scaling, fit on the training part only
    summary = {"config": vars(args), "cards": CARDS, "num_cols": num_cols,
               "clean_rows": int(clean_np.sum()), "clean_frauds": int(y_np[clean_np].sum()),
               "folds": {}}
    log: list[str] = []
    for f in args.folds:
        tr_idx = np.where(folds != f)[0]
        va_idx = np.where(folds == f)[0]
        mu = Xn_np[tr_idx].mean(axis=0)
        sd = Xn_np[tr_idx].std(axis=0) + 1e-6
        Xn = torch.tensor((Xn_np - mu) / sd, dtype=torch.float32, device=args.device)
        Tn = torch.tensor((Tn_np - mu) / sd, dtype=torch.float32, device=args.device)
        Xc = torch.tensor(Xc_np, dtype=torch.int64, device=args.device)
        Tc = torch.tensor(Tc_np, dtype=torch.int64, device=args.device)
        y = torch.tensor(y_np, dtype=torch.float32, device=args.device)
        clean = torch.tensor(clean_np, dtype=torch.bool, device=args.device)
        n_cpos = float(y_np[tr_idx][clean_np[tr_idx]].sum())
        n_cneg = float(clean_np[tr_idx].sum() - n_cpos)
        pos_weight = n_cneg / max(n_cpos, 1.0)

        fold_res = {"n_val": int(len(va_idx)), "n_val_fraud": int(y_np[va_idx].sum()),
                    "n_val_clean_fraud": int(y_np[va_idx][clean_np[va_idx]].sum()), "arms": {}}
        for arm, lam in (("control", 0.0), ("treatment", args.lam)):
            r = train_arm(arm, lam, tr_idx, va_idx, Xn, Xc, y, clean, Tn, Tc,
                          args.hidden, args.epochs, args.batch, args.seed, args.device, log,
                          pos_weight, y_np)
            np.savez_compressed(out / f"{arm}_fold{f}.npz",
                                val_idx=va_idx.astype(np.int32),
                                val_logit=r["val_logit"].astype(np.float32),
                                test_logit=r["test_logit"].astype(np.float32),
                                auc=np.float64(r["auc"]))
            fold_res["arms"][arm] = {"auc": r["auc"], "seconds": r["seconds"],
                                     "history": r["history"]}
            print(f"== fold {f} {arm}: AUC {r['auc']:.9f} ({r['seconds']:.1f}s)", flush=True)
        fold_res["delta_treat_minus_control"] = (fold_res["arms"]["treatment"]["auc"]
                                                 - fold_res["arms"]["control"]["auc"])
        summary["folds"][str(f)] = fold_res
        (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (out / "train.log").write_text("\n".join(log) + "\n", encoding="utf-8")
    print("DONE", flush=True)


CARDS: list[int] = []

if __name__ == "__main__":
    main()
