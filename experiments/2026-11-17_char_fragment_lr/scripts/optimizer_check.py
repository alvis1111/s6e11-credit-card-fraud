"""Optimizer check for the character-fragment run, representation unchanged.

The 2026-11-17 review showed the saved probabilities saturate (4.5% / 20.1% exact zero),
which destroys the ordering, and that the first run had no convergence evidence. This script
keeps the same 11 fields and the same token rules and only adds diagnostics:

  * an inner validation slice carved out of the outer training fold (stratified, seed 0);
  * four passes instead of two, with inner-val log loss, inner-val AUC on the raw margins,
    margin quantiles, coefficient norm and the share of |margin| beyond the sigmoid's
    saturation point after every pass;
  * margins saved alongside probabilities, so outer AUC can be computed both ways.

No hyper-parameter is tuned here; the point is to learn whether the configuration is
undertrained or saturated, not to improve the score.
"""

from __future__ import annotations

import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

EXP = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("run_char", EXP / "scripts" / "run_char.py")
rc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rc)

PASSES = 4
BATCH = 50_000
SAT = 37.0          # |margin| beyond this, float32 sigmoid rounds to exactly 0 or 1


def margins(clf, vec, texts):
    return clf.decision_function(vec.transform(texts))


def main() -> None:
    (EXP / "results").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tr = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "train.csv")
    text = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "train.csv",
                       usecols=rc.NUM, dtype=str)
    y = tr["is_fraud"].to_numpy(np.int8)
    X_text = rc.tokens_for({c: text[c].to_numpy() for c in rc.NUM},
                           {c: tr[c].astype(str).to_numpy() for c in rc.CAT}, len(tr))
    print(f"[{time.time()-t0:5.0f}s] tokens built", flush=True)

    splits = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))
    p12 = np.load(ROOT / "experiments" / "2026-11-11_part12_wide_lm" / "data" / "wide_lm_stack_nested.npy")
    pooled = {"y": [], "base": [], "blend": []}
    summary = []
    for fold in (0, 1):
        va = splits[fold][1]
        fit_rows = np.setdiff1d(np.arange(len(y)), va)
        inner = list(StratifiedKFold(10, shuffle=True, random_state=0).split(np.zeros(len(fit_rows)), y[fit_rows]))
        inner_fit_pos, inner_val_pos = inner[0]
        inner_fit, inner_val = fit_rows[inner_fit_pos], fit_rows[inner_val_pos]
        print(f"fold {fold}: outer val {len(va)}, inner fit {len(inner_fit)}, inner val {len(inner_val)}", flush=True)

        vec = HashingVectorizer(n_features=rc.N_FEATURES, alternate_sign=False, norm=None,
                                analyzer="word", token_pattern=r"\S+", dtype=np.float32)
        clf = SGDClassifier(loss="log_loss", alpha=rc.ALPHA, max_iter=1, tol=None,
                            learning_rate="optimal", random_state=0)
        rng = np.random.RandomState(0)
        Xi_val = vec.transform([X_text[i] for i in inner_val])
        Xo_val = vec.transform([X_text[i] for i in va])
        trace = []
        for p in range(PASSES):
            order = rng.permutation(inner_fit)
            for s in range(0, len(order), BATCH):
                idx = order[s:s + BATCH]
                clf.partial_fit(vec.transform([X_text[i] for i in idx]), y[idx], classes=np.array([0, 1]))
            m_in = clf.decision_function(Xi_val)
            p_in = expit(m_in)
            rec = {
                "pass": p + 1,
                "inner_logloss": float(log_loss(y[inner_val], np.clip(p_in, 1e-12, 1 - 1e-12), labels=[0, 1])),
                "inner_auc_margin": float(roc_auc_score(y[inner_val], m_in)),
                "inner_auc_proba": float(roc_auc_score(y[inner_val], p_in)),
                "margin_p01": float(np.quantile(m_in, 0.01)), "margin_p50": float(np.median(m_in)),
                "margin_p99": float(np.quantile(m_in, 0.99)),
                "share_abs_margin_gt_37": float((np.abs(m_in) > SAT).mean()),
                "coef_norm": float(np.linalg.norm(clf.coef_)),
            }
            trace.append(rec)
            print("  " + json.dumps(rec), flush=True)

        m_out = clf.decision_function(Xo_val)
        p_out = expit(m_out)
        base = p12[va]
        blend = 0.95 * rc.L(base) + 0.05 * rc.L(m_out)
        outer = {"auc_margin": float(roc_auc_score(y[va], m_out)),
                 "auc_proba": float(roc_auc_score(y[va], p_out)),
                 "exact0": int((p_out == 0).sum()), "exact1": int((p_out == 1).sum()),
                 "share_abs_margin_gt_37": float((np.abs(m_out) > SAT).mean()),
                 "part12_auc": float(roc_auc_score(y[va], base)),
                 "blend_auc": float(roc_auc_score(y[va], blend)),
                 "delta": float(roc_auc_score(y[va], blend) - roc_auc_score(y[va], base))}
        print(f"OUTER fold {fold} " + json.dumps(outer), flush=True)
        np.save(EXP / "results" / f"check_margin_fold{fold}.npy", m_out)
        pooled["y"].append(y[va]); pooled["base"].append(rc.L(base)); pooled["blend"].append(rc.L(blend))
        summary.append({"fold": fold, "trace": trace, "outer": outer})

    yv = np.concatenate([np.asarray(a) for a in pooled["y"]])
    pb = np.concatenate([np.asarray(a) for a in pooled["base"]])
    pl = np.concatenate([np.asarray(a) for a in pooled["blend"]])
    pooled_out = {"part12_auc": float(roc_auc_score(yv, pb)), "blend_auc": float(roc_auc_score(yv, pl))}
    pooled_out["delta"] = pooled_out["blend_auc"] - pooled_out["part12_auc"]
    pooled_out["folds_better"] = int(sum(s["outer"]["delta"] > 0 for s in summary))
    print("POOLED " + json.dumps(pooled_out), flush=True)
    out = {"design": "same representation, 4 passes, inner validation diagnostics, margins saved",
           "folds": summary, "pooled": pooled_out,
           "gate_meaning": "diagnostic only; a positive margin-based delta still needs 4/5 folds and +5e-5",
           "seconds": round(time.time() - t0, 1)}
    (EXP / "results" / "optimizer_check.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
