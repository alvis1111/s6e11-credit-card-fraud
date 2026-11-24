"""3B: context-aware gate between the LM and non-LM expert scores (2026-11-20).

z = (1-g)*L(NonLM) + g*L(LM),  g = sigmoid(w'x + b)
x = 19 numeric features (z-scored) + 5 one-hot categoricals + |L(LM) - L(NonLM)|.
Control: same form with a scalar g0. Both fitted per seed-42 outer fold, strong L2, LBFGS.
Gate passes only if it beats the constant-weight control by +5e-5 with >= 4/5 folds; the
replacement gate (vs the primary) is reported too.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
N = 699960
CAT = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]


def main() -> None:
    sys.path.insert(0, str(ROOT / "experiments" / "2026-11-20_nested_stack" / "scripts"))
    import fit_two_level as f2

    meta = json.loads((ROOT / "experiments/2026-11-20_nested_stack/results/members.json").read_text(encoding="utf-8"))
    usable = {m["name"] for m in meta["members"] if m.get("usable") and "dup_of" not in m}
    y = pd.read_csv(ROOT / "data/playground-series-s6e11/train.csv", usecols=["is_fraud"]).is_fraud.to_numpy()
    feats = pd.read_csv(ROOT / "data/playground-series-s6e11/train.csv").drop(columns=["id", "is_fraud"])
    folds = np.empty(N, dtype=np.int8)
    for f, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(N), y)):
        folds[va] = f

    auc = {m["name"]: m["auc"] for m in meta["members"] if m.get("usable") and "dup_of" not in m}
    by_group = {}
    for name, arr, fam in f2.iter_members():
        if name not in usable:
            continue
        by_group.setdefault(f2.group_of(name, fam), []).append(name)
    # LM expert: mean of all LM members; non-LM expert: mean of the best member per non-LM family
    best = {g: max(ns, key=lambda n: auc[n]) for g, ns in by_group.items() if g != "LM"}
    want_lm = set(by_group["LM"])
    want_non = set(best.values())
    lm_sum, non_sum, n_lm = np.zeros(N), np.zeros(N), 0
    for name, arr, fam in f2.iter_members():
        if name in want_lm:
            lm_sum += f2.L(arr); n_lm += 1
        elif name in want_non:
            non_sum += f2.L(arr)
    assert n_lm == len(want_lm) == 5 and len(want_non) == len(best)
    s_lm = lm_sum / n_lm
    s_non = non_sum / len(want_non)
    nonlm_groups = sorted(best)

    num = [c for c in feats.columns if c not in CAT]
    blocks = [((feats[num].to_numpy(np.float32) - feats[num].mean().to_numpy(np.float32)) /
               feats[num].std().to_numpy(np.float32))]
    for c in CAT:
        d = pd.get_dummies(feats[c].astype("category"), prefix=c, dtype=np.float32)
        blocks.append(d.to_numpy(np.float32))
    X = np.column_stack(blocks + [np.abs(s_lm - s_non)[:, None].astype(np.float32)])
    X = np.nan_to_num(X, nan=0.0)
    print(f"gate features {X.shape}, LM/nonLM spearman {np.corrcoef(rankdata(s_lm), rankdata(s_non))[0,1]:.4f}", flush=True)

    prim = np.load(ROOT / "experiments/2026-11-19_amount_rarity/data/kernel_input/primary_oof.npy").astype(float)
    base = float(roc_auc_score(np.concatenate([y[folds == f] for f in range(5)]),
                               np.concatenate([(rankdata(prim[folds == f]) - 0.5) / (folds == f).sum() for f in range(5)])))
    yt = torch.tensor(y, dtype=torch.float64)
    Xt = torch.tensor(X, dtype=torch.float64)
    sl = torch.tensor(s_lm, dtype=torch.float64)
    sn = torch.tensor(s_non, dtype=torch.float64)

    def fit_gate(tr, wd=1e-2):
        w = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True)
        b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], lr=0.5, max_iter=120, history_size=10)
        diff = (sl - sn)[tr]
        def closure():
            opt.zero_grad()
            g = torch.sigmoid(Xt[tr] @ w + b)
            z = sn[tr] + g * diff
            loss = torch.nn.functional.binary_cross_entropy_with_logits(z, yt[tr]) + wd * (w @ w) / 2
            loss.backward()
            return loss
        opt.step(closure)
        return w.detach(), float(b.detach())

    def fit_const(tr, wd=1e-2):
        a = torch.zeros(1, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([a], lr=0.5, max_iter=100)
        diff = (sl - sn)[tr]
        def closure():
            opt.zero_grad()
            z = sn[tr] + torch.sigmoid(a) * diff
            loss = torch.nn.functional.binary_cross_entropy_with_logits(z, yt[tr]) + wd * (a * a) / 2
            loss.backward()
            return loss
        opt.step(closure)
        return float(a.detach())

    rows = {}
    for label, kind in (("gate", "gate"), ("constant", "const")):
        held, hy, per = [], [], []
        for f in range(5):
            tr = torch.tensor(folds != f)
            va = folds == f
            if kind == "gate":
                w, b = fit_gate(tr)
                g = torch.sigmoid(Xt[va] @ w + b)
                z = (sn[va] + g * (sl - sn)[va]).numpy()
            else:
                a = fit_const(tr)
                g0 = 1 / (1 + np.exp(-a))
                z = s_non[va] + g0 * (s_lm - s_non)[va]
            held.append((rankdata(z) - 0.5) / len(z)); hy.append(y[va])
            per.append(float(roc_auc_score(y[va], z) - roc_auc_score(y[va], prim[va])))
        pooled = float(roc_auc_score(np.concatenate(hy), np.concatenate(held)))
        rows[label] = {"pooled": pooled, "pooled_delta": pooled - base, "per_fold": per,
                       "folds_better": int(sum(d > 0 for d in per))}
        print(label, json.dumps(rows[label]), flush=True)

    out = {"inputs": {"groups_nonlm": nonlm_groups, "lm_spearman_nonlm": float(np.corrcoef(rankdata(s_lm), rankdata(s_non))[0, 1])},
           "primary_pooled_foldrank": base, "variants": rows}
    out["gate_minus_constant"] = rows["gate"]["pooled"] - rows["constant"]["pooled"]
    out["gate_vs_constant_folds_better"] = int(sum(
        a > b for a, b in zip(rows["gate"]["per_fold"], rows["constant"]["per_fold"])))
    out["passed_gate_vs_constant"] = bool(out["gate_minus_constant"] >= 5e-5 and out["gate_vs_constant_folds_better"] >= 4)
    (EXP / "results").mkdir(exist_ok=True)
    (EXP / "results" / "gate.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("gate_minus_constant", "gate_vs_constant_folds_better", "passed_gate_vs_constant")}, indent=2))


if __name__ == "__main__":
    main()
