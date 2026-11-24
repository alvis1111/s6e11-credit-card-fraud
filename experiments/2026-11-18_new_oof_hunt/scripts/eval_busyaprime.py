"""Does busyaprime's 52-member pool (plus TabM) add to K1? (2026-11-18)

The pool is new to this project: 52 OOF/test members from another author's pipeline plus a
TabM model we could not train here (8 GB GPU). Manifest reports per-member OOF AUC.

Frozen design:
  base    K1_O (0.9526642487), rebuilt by replay_k1.py
  test A  nested two-vector logistic [L(K1), L(candidate)] per fold, 53 candidates
  test B  nested logistic on [L(K1), all 52 members]
  test C  nested logistic on [L(K1), members whose |spearman with K1| < 0.95]
  gate    pooled delta >= +5e-5 over K1 with >= 4/5 folds (tests B and C)

Caveat recorded in the output: the pool ships no fold vector, so fold alignment is assumed
from the shared seed-42 split; pooled AUC does not depend on that assumption, per-fold
deltas do.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

EXP = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[3]
DATA = EXP / "data" / "busyaprime"
K1 = ROOT / "experiments" / "2026-11-17_cv_replay_audit" / "results" / "K1_O.npy"


def L(v):
    v = np.asarray(v, dtype=np.float64).ravel()
    return logit(np.clip((rankdata(v) - 0.5) / len(v), 1e-7, 1 - 1e-7))


def nested(Xcols, y, splits, base_fold_auc, C=1.0):
    per, pool = [], []
    for f, (_, va) in enumerate(splits):
        fit = np.setdiff1d(np.arange(len(y)), va)
        clf = LogisticRegression(C=C, solver="liblinear", dual=False, tol=1e-4, max_iter=300)
        clf.fit(np.column_stack([c[fit] for c in Xcols]), y[fit])
        p = clf.decision_function(np.column_stack([c[va] for c in Xcols]))
        pool.append(p)
        per.append(float(roc_auc_score(y[va], p) - base_fold_auc[f]))
    return per, pool


def main() -> None:
    t0 = time.time()
    y = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "train.csv", usecols=["is_fraud"])["is_fraud"].to_numpy(np.int8)
    man = pd.read_csv(DATA / "manifest.csv")
    oof = np.load(DATA / "oof.npy")
    tabm = np.load(DATA / "tabm_oof.npy")
    k1 = np.load(K1)
    assert oof.shape == (len(y), len(man)) and tabm.shape == (len(y),)
    splits = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))
    LK = L(k1)
    base_fold_auc = [roc_auc_score(y[va], LK[va]) for _, va in splits]
    yv = np.concatenate([y[va] for _, va in splits])
    LK_pool = np.concatenate([LK[va] for _, va in splits])
    base_pool = roc_auc_score(yv, LK_pool)

    out = {"source": "busyaprime/s6e11-33-own-members", "base": "K1_O",
           "oof_sha256": hashlib.sha256((DATA / "oof.npy").read_bytes()).hexdigest(),
           "tabm_sha256": hashlib.sha256((DATA / "tabm_oof.npy").read_bytes()).hexdigest(),
           "fold_caveat": "pool ships no fold vector; per-fold deltas assume the shared seed-42 split",
           "members": {}, "joint": {}}

    cands = {str(n): L(oof[:, i]) for i, n in enumerate(man["name"])}
    cands["tabm"] = L(tabm)
    raw = {str(n): oof[:, i].astype(np.float64) for i, n in enumerate(man["name"])}
    raw["tabm"] = tabm.astype(np.float64)
    rows = []
    for name, lv in cands.items():
        per, _ = nested([LK, lv], y, splits, base_fold_auc)
        pooled = float(np.mean(per))
        rho = float(spearmanr(lv, LK).statistic)
        rows.append((name, float(roc_auc_score(y, raw[name])), rho, pooled, sum(x > 0 for x in per)))
        out["members"][name] = {"own_auc": rows[-1][1], "spearman": rho, "nested2_fold_mean": pooled,
                                "per_fold": per, "folds_better": rows[-1][4]}
    rows.sort(key=lambda r: -r[3])
    print("top 10 members by nested two-vector delta:", flush=True)
    for r in rows[:10]:
        print(f"  {r[0]:34s} own {r[1]:.6f} rho {r[2]:+.4f} delta {r[3]:+.9f} {r[4]}/5", flush=True)

    per_b, pool_b = nested([LK] + [cands[n] for n in man["name"]], y, splits, base_fold_auc)
    out["joint"]["all52"] = {"per_fold_delta": per_b, "fold_mean_delta": float(np.mean(per_b)),
                             "pooled_auc": float(roc_auc_score(yv, np.concatenate(pool_b))),
                             "base_pooled_auc": float(base_pool),
                             "folds_better": int(sum(x > 0 for x in per_b))}
    div = [n for n in cands if abs(float(spearmanr(cands[n], LK).statistic)) < 0.95]
    out["joint"]["diverse"] = {"names": div}
    if len(div) >= 2:
        per_c, pool_c = nested([LK] + [cands[n] for n in div], y, splits, base_fold_auc)
        out["joint"]["diverse"].update({"per_fold_delta": per_c, "fold_mean_delta": float(np.mean(per_c)),
                                        "pooled_auc": float(roc_auc_score(yv, np.concatenate(pool_c))),
                                        "folds_better": int(sum(x > 0 for x in per_c))})
    for k in ("all52", "diverse"):
        if "fold_mean_delta" in out["joint"][k]:
            out["joint"][k]["passed"] = bool(out["joint"][k]["folds_better"] >= 4 and out["joint"][k]["fold_mean_delta"] >= 5e-5)
    out["seconds"] = round(time.time() - t0, 1)
    (EXP / "results").mkdir(parents=True, exist_ok=True)
    (EXP / "results" / "busyaprime_vs_k1.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("NOTE: this script reports fold-mean deltas only; see eval_tabm_detail.py for the concatenated metric.", flush=True)
    print("JOINT " + json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "names" and kk != "per_fold_delta"}
                                 for k, v in out["joint"].items()}), flush=True)


if __name__ == "__main__":
    main()
