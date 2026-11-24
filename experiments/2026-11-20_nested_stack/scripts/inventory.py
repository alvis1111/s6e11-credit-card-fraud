"""Inventory every archived OOF vector for the P2 nested refit (2026-11-20).

For each member: load, check length/finiteness, compute OOF AUC, hash the raw bytes and the rank
order (to catch exact duplicates), and - where a manifest states per-fold AUCs - verify the fold
split is the seed-42 one. Writes results/members.json; the fitting step loads sources on demand
instead of storing a 200 x 700k matrix.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
N = 699960


def sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a, dtype=np.float32).tobytes()).hexdigest()


def rank_sha(a: np.ndarray) -> str:
    r = rankdata(a).astype(np.int64)
    return hashlib.sha256(r.tobytes()).hexdigest()


def L(a: np.ndarray) -> np.ndarray:
    return logit(np.clip((rankdata(a) - 0.5) / len(a), 1e-7, 1 - 1e-7))


def main() -> None:
    y = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "train.csv", usecols=["is_fraud"]).is_fraud.to_numpy()
    members: list[dict] = []

    def add(name, arr, source, family="", auc_manifest=None, fold_aucs=None):
        a = np.asarray(arr, dtype=np.float64).ravel()
        rec = {"name": name, "source": source, "family": family, "rows": int(a.size)}
        if a.size != N or not np.isfinite(a).all():
            rec.update({"usable": False, "reason": f"rows={a.size} finite={bool(np.isfinite(a).all())}"})
            members.append(rec)
            return
        rec["auc"] = float(roc_auc_score(y, a))
        rec["sha"] = sha(a); rec["rank_sha"] = rank_sha(a)
        if auc_manifest is not None:
            rec["auc_manifest"] = float(auc_manifest)
            rec["auc_matches_manifest"] = bool(abs(rec["auc"] - auc_manifest) < 1e-6)
        if fold_aucs is not None:
            per = [float(roc_auc_score(y[folds == f], a[folds == f])) for f in range(5)]
            rec["fold_aucs"] = per
            rec["folds_match_manifest"] = bool(np.allclose(per, fold_aucs, atol=1e-9))
        rec["usable"] = True
        members.append(rec)

    # seed-42 folds
    from sklearn.model_selection import StratifiedKFold
    folds = np.empty(N, dtype=np.int8)
    for f, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(N), y)):
        folds[va] = f

    # 1. goodpjw 70-member bank
    bank = ROOT / "experiments" / "2026-11-18_board_step_d_repro" / "data" / "raw"
    bman = pd.read_csv(bank / "manifest.csv")
    for _, r in bman.iterrows():
        p = bank / f"oof_{r['name']}.npy"
        if p.exists():
            add(f"bank:{r['name']}", np.load(p), "bank70", str(r["family"]), r["oof_auc"],
                [r[f"fold{f}"] for f in range(5)])

    # 2. Aman bundle (16 streams)
    zb = np.load(ROOT / "experiments" / "2026-11-14_public_lm_recheck" / "data" / "bundle" / "rank1_q17_streams.npz")
    for k in [k for k in zb.files if k.startswith("oof_")]:
        add(f"bundle:{k[4:]}", zb[k], "bundle16")

    # 3. single-file members
    singles = [
        ("gpt2_seed2026", ROOT / "experiments/2026-11-14_public_lm_recheck/data/gpt2s2026/gpt2_s2026_oof_5fold.npy", "LM"),
        ("lm7_5fold", ROOT / "experiments/2026-11-14_public_lm_recheck/data/lm7/lm7_oof_5fold.npy", "LM"),
        ("megalm_sha181c", ROOT / "experiments/2026-11-14_public_lm_recheck/data/lm7/megalm_oof_sha181c.npy", "LM"),
        ("realmlp_v15", ROOT / "experiments/2026-11-18_step_e_oof/data/rmlp_pytabkit/oof_preds.csv", "NN"),
        ("realmlp_v28", ROOT / "experiments/2026-11-18_realmlp_v5_v28_transfer/data/v28/oof_preds.csv", "NN"),
        ("realmlp_v5", ROOT / "experiments/2026-11-18_realmlp_v5_v28_transfer/data/v5/oof_preds.csv", "NN"),
        ("megayak_mlp8", ROOT / "experiments/2026-11-18_megayak_realmlp_screen/data/mlp_oof.npy", "NN"),
        ("megayak_lm_1119", ROOT / "experiments/2026-11-20_lm_update_check/data/lm_oof.npy", "LM"),
    ]
    for name, p, fam in singles:
        if p.suffix == ".csv":
            d = pd.read_csv(p).sort_values("id")
            assert np.array_equal(d["id"].to_numpy(), np.arange(N)), name
            add(name, d.iloc[:, -1].to_numpy(), "single", fam)
        else:
            add(name, np.load(p), "single", fam)

    # 4. alex library (OOF only)
    alex = ROOT / "experiments" / "2026-11-14_public_lm_recheck" / "data" / "alex"
    for p in sorted(alex.glob("oof_*.npy")):
        add(f"alex:{p.stem[4:]}", np.load(p), "alex38", "tree/GLM")
    for p in sorted((ROOT / "experiments/2026-11-11_alex_residual_pool/data").glob("oof_*.npy")):
        add(f"alexp:{p.stem[4:]}", np.load(p), "alex_pool", "tree/GLM")

    # 5. Aman sovereign vault
    za = np.load(ROOT / "experiments" / "2026-11-18_new_oof_hunt" / "data" / "amanatar" / "s6e11_sovereign_095423_vault.npz")
    for k in [k for k in za.files if k.startswith("oof_")]:
        add(f"aman:{k[4:]}", za[k], "aman_vault")

    # 6. busyaprime 52
    bp = ROOT / "experiments" / "2026-11-18_new_oof_hunt" / "data" / "busyaprime"
    oof = np.load(bp / "oof.npy", mmap_mode="r")
    bman2 = pd.read_csv(bp / "manifest.csv")
    for i, r in bman2.iterrows():
        add(f"busy:{r['name']}", np.asarray(oof[:, i]), "busy52", str(r["family"]), r["oof_auc"])

    # 7. golem 9
    gdir = ROOT / "experiments" / "2026-11-11_golem_screen" / "data"
    gman = pd.read_csv(gdir / "manifest.csv")
    for _, r in gman.iterrows():
        p = gdir / f"oof_{r['member']}.npy"
        if p.exists():
            add(f"golem:{r['member']}", np.load(p), "golem9", str(r["model_family"]), r["oof_auc"],
                [r[f"fold{f}_auc"] for f in range(5)])

    # 8. self digit TE
    zd = np.load(ROOT / "experiments/2026-11-03_digit_te_bag/results/production_predictions.npz")
    add("self:digit_te_bag", zd["digit_te_bag_oof"], "self", "digit/TE")
    add("self:digit_te_single", zd["digit_te_single_oof"], "self", "digit/TE")

    # dedupe
    seen_sha, seen_rank = {}, {}
    for m in members:
        if not m.get("usable"):
            continue
        if m["sha"] in seen_sha:
            m["dup_of"] = seen_sha[m["sha"]]; m["dup_kind"] = "exact"
        elif m["rank_sha"] in seen_rank:
            m["dup_of"] = seen_rank[m["rank_sha"]]; m["dup_kind"] = "rank"
        else:
            seen_sha[m["sha"]] = m["name"]; seen_rank[m["rank_sha"]] = m["name"]

    usable = [m for m in members if m.get("usable") and "dup_of" not in m]
    out = {"n_members": len(members), "usable_unique": len(usable),
           "duplicates": [{"name": m["name"], "dup_of": m["dup_of"], "kind": m["dup_kind"]}
                          for m in members if m.get("dup_of")],
           "unusable": [{"name": m["name"], "reason": m.get("reason")} for m in members if not m.get("usable")],
           "sources": {}, "members": members}
    for m in usable:
        out["sources"][m["source"]] = out["sources"].get(m["source"], 0) + 1
    (EXP / "results").mkdir(exist_ok=True)
    (EXP / "results" / "members.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("n_members", "usable_unique", "sources")}, indent=2))
    print("dupes", len(out["duplicates"]), "unusable", len(out["unusable"]))
    bad = [m["name"] for m in members if m.get("auc_matches_manifest") is False
           or m.get("folds_match_manifest") is False]
    print("manifest mismatches", bad[:20], len(bad))


if __name__ == "__main__":
    main()
