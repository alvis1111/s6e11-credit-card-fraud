"""Two-level grouped nested stack from the archived OOF pool (2026-11-20).

Level 1 (no fitting): each family group becomes the equal-weight mean of its members' rank-logits.
Level 2 (nested): for each seed-42 fold, fit LogisticRegression on the other four folds' group
means, score the held-out fold; rotate. Two variants:
    stack      : the group means only (zero public-board feedback)
    stack + K1 : plus K1 as one more column
Gate: pooled (fold-rank concat) >= primary + 5e-5 and >= 4/5 folds better.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
N = 699960


def L(a):
    a = np.asarray(a, np.float64).ravel()
    return logit(np.clip((rankdata(a) - 0.5) / len(a), 1e-7, 1 - 1e-7)).astype(np.float32)


def group_of(name: str, family: str) -> str:
    s = f"{name} {family}".lower()
    if name.startswith("alex:"):
        return "ALEX"
    if "digit" in s:
        return "DIGIT"
    if any(k in s for k in ("tabpfn", "tabm")):
        return "NN"
    if any(k in s for k in ("realmlp", "mlp", "neural", " nn", "nn ")):
        return "NN"
    if "ebm" in s:
        return "EBM"
    if any(k in s for k in ("gpt2", "lm7", "megalm", "language model")):
        return "LM"
    if "vae" in s or "gpdvae" in s:
        return "GEN"
    if any(k in s for k in ("lightgbm", "lgb", "xgboost", "xgb", "catboost", "gbdt", "boost", "booster",
                            "tree", "forest", "gb_", "gbn", "gbx", "gbr", "gbc", "gbe")):
        return "GBDT"
    if any(k in s for k in ("glm", "logistic", "linear", "spline")):
        return "GLM"
    return "OTHER"


def iter_members():
    bank = ROOT / "experiments" / "2026-11-18_board_step_d_repro" / "data" / "raw"
    bman = pd.read_csv(bank / "manifest.csv")
    for _, r in bman.iterrows():
        p = bank / f"oof_{r['name']}.npy"
        if p.exists():
            yield f"bank:{r['name']}", np.load(p), str(r["family"])
    zb = np.load(ROOT / "experiments/2026-11-14_public_lm_recheck/data/bundle/rank1_q17_streams.npz")
    for k in [k for k in zb.files if k.startswith("oof_")]:
        yield f"bundle:{k[4:]}", zb[k], ""
    singles = [
        ("gpt2_seed2026", ROOT / "experiments/2026-11-14_public_lm_recheck/data/gpt2s2026/gpt2_s2026_oof_5fold.npy", "LM"),
        ("lm7_5fold", ROOT / "experiments/2026-11-14_public_lm_recheck/data/lm7/lm7_oof_5fold.npy", "LM"),
        ("megalm_sha181c", ROOT / "experiments/2026-11-14_public_lm_recheck/data/lm7/megalm_oof_sha181c.npy", "LM"),
        ("realmlp_v15", ROOT / "experiments/2026-11-18_step_e_oof/data/rmlp_pytabkit/oof_preds.csv", "RealMLP"),
        ("realmlp_v28", ROOT / "experiments/2026-11-18_realmlp_v5_v28_transfer/data/v28/oof_preds.csv", "RealMLP"),
        ("realmlp_v5", ROOT / "experiments/2026-11-18_realmlp_v5_v28_transfer/data/v5/oof_preds.csv", "RealMLP"),
        ("megayak_mlp8", ROOT / "experiments/2026-11-18_megayak_realmlp_screen/data/mlp_oof.npy", "RealMLP"),
        ("megayak_lm_1119", ROOT / "experiments/2026-11-20_lm_update_check/data/lm_oof.npy", "LM"),
    ]
    for name, p, fam in singles:
        if p.suffix == ".csv":
            d = pd.read_csv(p).sort_values("id")
            yield name, d.iloc[:, -1].to_numpy(), fam
        else:
            yield name, np.load(p), fam
    alex = ROOT / "experiments/2026-11-14_public_lm_recheck/data/alex"
    for p in sorted(alex.glob("oof_*.npy")):
        yield f"alex:{p.stem[4:]}", np.load(p), ""
    for p in sorted((ROOT / "experiments/2026-11-11_alex_residual_pool/data").glob("oof_*.npy")):
        yield f"alexp:{p.stem[4:]}", np.load(p), ""
    za = np.load(ROOT / "experiments/2026-11-18_new_oof_hunt/data/amanatar/s6e11_sovereign_095423_vault.npz")
    for k in [k for k in za.files if k.startswith("oof_")]:
        yield f"aman:{k[4:]}", za[k], ""
    bp = ROOT / "experiments/2026-11-18_new_oof_hunt/data/busyaprime"
    oof = np.load(bp / "oof.npy", mmap_mode="r")
    bman2 = pd.read_csv(bp / "manifest.csv")
    for i, r in bman2.iterrows():
        yield f"busy:{r['name']}", np.asarray(oof[:, i]), str(r["family"])
    gdir = ROOT / "experiments/2026-11-11_golem_screen/data"
    gman = pd.read_csv(gdir / "manifest.csv")
    for _, r in gman.iterrows():
        p = gdir / f"oof_{r['member']}.npy"
        if p.exists():
            yield f"golem:{r['member']}", np.load(p), str(r["model_family"])
    zd = np.load(ROOT / "experiments/2026-11-03_digit_te_bag/results/production_predictions.npz")
    yield "self:digit_te_bag", zd["digit_te_bag_oof"], "digit/TE"
    yield "self:digit_te_single", zd["digit_te_single_oof"], "digit/TE"


def main() -> None:
    meta = json.loads((EXP / "results" / "members.json").read_text(encoding="utf-8"))
    usable = {m["name"] for m in meta["members"] if m.get("usable") and "dup_of" not in m}
    y = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "train.csv", usecols=["is_fraud"]).is_fraud.to_numpy()
    folds = np.empty(N, dtype=np.int8)
    for f, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(N), y)):
        folds[va] = f

    sums, counts, groups = {}, {}, {}
    used = []
    for name, arr, fam in iter_members():
        if name not in usable:
            continue
        g = group_of(name, fam)
        v = L(arr)
        if g not in sums:
            sums[g] = np.zeros(N, np.float64); counts[g] = 0
        sums[g] += v; counts[g] += 1
        groups.setdefault(g, []).append(name)
        used.append(name)
    G = sorted(sums)
    X = np.column_stack([sums[g] / counts[g] for g in G]).astype(np.float32)
    print(json.dumps({"used": len(used), "groups": {g: counts[g] for g in G}}, indent=2), flush=True)

    prim = np.load(ROOT / "experiments" / "2026-11-19_amount_rarity" / "data" / "kernel_input" / "primary_oof.npy").astype(float)
    k1 = np.load(ROOT / "experiments" / "2026-11-17_cv_replay_audit" / "results" / "K1_O.npy").astype(float)
    Lk1 = L(k1)

    def nested(feats, name):
        held, held_y = [], []
        per = []
        for f in range(5):
            tr, va = folds != f, folds == f
            clf = LogisticRegression(C=1.0, max_iter=3000)
            clf.fit(feats[tr], y[tr])
            p = clf.decision_function(feats[va])
            held.append((rankdata(p) - 0.5) / len(p)); held_y.append(y[va])
            per.append(float(roc_auc_score(y[va], p) - roc_auc_score(y[va], prim[va])))
        pooled = float(roc_auc_score(np.concatenate(held_y), np.concatenate(held)))
        base_pooled = float(roc_auc_score(np.concatenate(held_y), np.concatenate(
            [(rankdata(prim[folds == f]) - 0.5) / (folds == f).sum() for f in range(5)])))
        return {"name": name, "pooled": pooled, "pooled_primary": base_pooled,
                "pooled_delta": pooled - base_pooled, "per_fold": per,
                "folds_better": int(sum(d > 0 for d in per))}

    out = {"groups": {g: counts[g] for g in G}, "members_used": len(used),
           "variants": [nested(X, "stack_only"),
                        nested(np.column_stack([X, Lk1]), "stack_plus_k1")]}
    for v in out["variants"]:
        v["passed"] = bool(v["pooled_delta"] >= 5e-5 and v["folds_better"] >= 4)
    (EXP / "results" / "nested_stack.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out["variants"], indent=2))


if __name__ == "__main__":
    main()
