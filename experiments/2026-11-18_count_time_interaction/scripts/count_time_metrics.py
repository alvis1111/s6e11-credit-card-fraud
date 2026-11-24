"""Count x time interaction: the same design, with the pooled metric fixed (2026-11-18)

The reviewer's script scores the pooled AUC by concatenating decision values from five
separately fitted logistics, which mixes scales. This run keeps their feature construction
exactly as written (imported from scripts/check_count_time_reviewer.py, SHA pinned in the
manifest) and reports, for each variant:

  fold_mean_delta   mean over folds of the per-fold AUC delta
  pooled_delta      one AUC over concatenated per-fold predictions, after ranking each
                    fold's predictions inside its own fold

Variants: control [z, common] vs candidate [z, common, unusual] (the reviewer's test), and
[z] vs [z, unusual] (the interaction without the "common transaction" flag).
"""

from __future__ import annotations

import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

EXP = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("rev", EXP / "scripts" / "check_count_time_reviewer.py")
rev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rev)


def L(v):
    v = np.asarray(v, dtype=np.float64).ravel()
    return logit(np.clip((rankdata(v) - 0.5) / len(v), 1e-7, 1 - 1e-7))


def main() -> None:
    t0 = time.time()
    data = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "train.csv",
                       usecols=["id", "is_fraud", "txn_count_last_24h", *rev.NUMERIC])
    y = data.is_fraud.to_numpy()
    k1 = np.load(ROOT / "experiments" / "2026-11-17_cv_replay_audit" / "results" / "K1_O.npy")
    z = logit((rankdata(k1) - .5) / len(k1))
    base = roc_auc_score(y, k1)
    assert abs(base - 0.9526642487071364) < 1e-10

    splits = list(StratifiedKFold(5, shuffle=True, random_state=42).split(z, y))
    variants = {"z": (0,), "z+unusual": (0, 2), "z+common": (0, 1), "z+common+unusual": (0, 1, 2)}
    scores = {k: np.empty(len(y)) for k in variants}
    conv = {}
    for f, (fit, val) in enumerate(splits):
        common, unusual = rev.make_features(data, fit)
        X = np.column_stack((z, common, unusual))
        for name, cols in variants.items():
            clf = LogisticRegression(C=1, solver="lbfgs", max_iter=300, tol=1e-7)
            clf.fit(X[fit][:, cols], y[fit])
            conv[f"{name}@{f}"] = int(clf.n_iter_.max())
            scores[name][val] = clf.decision_function(X[val][:, cols])
        print(f"fold {f} done", flush=True)

    def metrics(a, b):
        per = [float(roc_auc_score(y[val], b[val]) - roc_auc_score(y[val], a[val])) for _, val in splits]
        ya = np.concatenate([y[val] for _, val in splits])
        pa = np.concatenate([L(a[val]) for _, val in splits])
        pb = np.concatenate([L(b[val]) for _, val in splits])
        return {"fold_mean": float(np.mean(per)), "per_fold": per,
                "folds_better": int(sum(d > 0 for d in per)),
                "pooled": float(roc_auc_score(ya, pb) - roc_auc_score(ya, pa))}

    out = {"k1_auc": base, "design": "reviewer feature construction, metrics fixed",
           "max_n_iter": max(conv.values())}
    out["candidate_vs_control"] = metrics(scores["z+common"], scores["z+common+unusual"])
    out["candidate_vs_k1"] = metrics(L(k1), scores["z+common+unusual"])
    out["unusual_only_vs_z"] = metrics(scores["z"], scores["z+unusual"])
    out["unusual_only_vs_k1"] = metrics(L(k1), scores["z+unusual"])
    out["gates"] = {}
    for key in ("candidate_vs_control", "candidate_vs_k1", "unusual_only_vs_z", "unusual_only_vs_k1"):
        m = out[key]
        out["gates"][key] = bool(m["fold_mean"] >= 5e-5 and m["pooled"] >= 5e-5 and m["folds_better"] >= 4)
    out["seconds"] = round(time.time() - t0, 1)
    for k in ("candidate_vs_control", "candidate_vs_k1", "unusual_only_vs_z", "unusual_only_vs_k1"):
        m = out[k]
        print(f"{k:24s} fold_mean {m['fold_mean']:+.9f} pooled {m['pooled']:+.9f} folds {m['folds_better']}/5", flush=True)
    print("GATES " + json.dumps(out["gates"]), flush=True)
    (EXP / "results").mkdir(parents=True, exist_ok=True)
    (EXP / "results" / "count_time_metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
