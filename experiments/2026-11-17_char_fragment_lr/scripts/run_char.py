"""Character-fragment representation of the six numeric CSV strings + linear classifier.

Design fixed before the run (2026-11-16 plan, option A):
  source      the six numeric columns read as raw text from train.csv (never re-formatted
              from floats): amount_usd, hours_since_last_txn, distance_from_home_km,
              account_balance_usd, velocity_score, merchant_risk_score
  tokens      per column, namespace-prefixed fragments of the literal string:
                <col>:ilen:k        number of integer digits
                <col>:i1..i3:xyz    first 1, 2, 3 characters of the integer part
                <col>:il1:z         last character of the integer part
                <col>:flen:k        number of fractional digits
                <col>:f1..f3:xyz    first 1, 2, 3 characters of the fraction
              the five categorical columns contribute cat:<col>:<value>
  vectoriser  HashingVectorizer(n_features=2**18, alternate_sign=False, norm=None),
              namespace kept in the token text
  model       SGDClassifier(loss='log_loss'), two shuffled passes per fold, alpha=1e-7
  folds       community seed-42 stratified five folds; only folds 0 and 1 are run
  gate        both folds improve on the fixed 95% Part 12 + 5% candidate rank-logit blend
              and the pooled delta is at least +5e-5

Wall-clock guard: the script stops starting new batches after 30 minutes and reports what
it finished; a truncated run is reported as such, never as a result.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

EXP = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[3]
NUM = ["amount_usd", "hours_since_last_txn", "distance_from_home_km",
       "account_balance_usd", "velocity_score", "merchant_risk_score"]
CAT = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
N_FEATURES = 2 ** 18
ALPHA = 1e-7
PASSES = 2
BATCH = 50_000
BUDGET_S = 30 * 60
P12 = ROOT / "experiments" / "2026-11-11_part12_wide_lm" / "data" / "wide_lm_stack_nested.npy"
WEIGHT = 0.05


def tokens_for(text_cols: dict[str, np.ndarray], cats: dict[str, np.ndarray], n: int) -> list[str]:
    out = [""] * n
    parts: list[list[str]] = [[] for _ in range(n)]
    for col, values in text_cols.items():
        for i, raw in enumerate(values):
            s = raw.strip()
            integer, _, frac = s.partition(".")
            toks = [f"{col}:ilen:{len(integer)}"]
            for k in (1, 2, 3):
                if len(integer) >= k:
                    toks.append(f"{col}:i{k}:{integer[:k]}")
            toks.append(f"{col}:il1:{integer[-1:]}")
            if frac:
                toks.append(f"{col}:flen:{len(frac)}")
                for k in (1, 2, 3):
                    if len(frac) >= k:
                        toks.append(f"{col}:f{k}:{frac[:k]}")
            parts[i].extend(toks)
    for col, values in cats.items():
        for i, v in enumerate(values):
            parts[i].append(f"cat:{col}:{v}")
    for i in range(n):
        out[i] = " ".join(parts[i])
    return out


def run_fold(X_text: list[str], y: np.ndarray, fit_rows: np.ndarray, val_rows: np.ndarray,
             deadline: float, log) -> tuple[np.ndarray, dict]:
    t_start = time.time()
    vec = HashingVectorizer(n_features=N_FEATURES, alternate_sign=False, norm=None,
                            analyzer="word", token_pattern=r"\S+", dtype=np.float32)
    clf = SGDClassifier(loss="log_loss", alpha=ALPHA, max_iter=1, tol=None,
                        learning_rate="optimal", random_state=0)
    rng = np.random.RandomState(0)
    classes = np.array([0, 1])
    passes_done, secs = 0, 0.0
    for p in range(PASSES):
        order = rng.permutation(fit_rows)
        for s in range(0, len(order), BATCH):
            if time.time() > deadline:
                log(f"deadline hit inside pass {p + 1}; stopping early")
                break
            idx = order[s:s + BATCH]
            Xb = vec.transform([X_text[i] for i in idx])
            clf.partial_fit(Xb, y[idx], classes=classes)
            secs += 0.0
        else:
            passes_done += 1
            continue
        break
    pred = clf.predict_proba(vec.transform([X_text[i] for i in val_rows]))[:, 1]
    return pred, {"passes_done": passes_done, "elapsed": round(time.time() - t_start, 1)}


def L(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).ravel()
    return logit(np.clip((rankdata(v) - 0.5) / len(v), 1e-7, 1 - 1e-7))


def main() -> None:
    (EXP / "results").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    deadline = t0 + BUDGET_S
    log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)

    tr = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "train.csv")
    text = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "train.csv",
                       usecols=NUM, dtype=str)
    y = tr["is_fraud"].to_numpy(np.int8)
    X_text = tokens_for({c: text[c].to_numpy() for c in NUM},
                        {c: tr[c].astype(str).to_numpy() for c in CAT}, len(tr))
    log(f"tokens built; mean chars/row {sum(len(s) for s in X_text) / len(X_text):.0f}")

    splits = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))
    p12 = np.load(P12)
    out = {"design": "char fragments + hashed sparse + SGD logistic; folds 0-1 only",
           "n_features": N_FEATURES, "alpha": ALPHA, "passes": PASSES, "weight": WEIGHT,
           "folds": []}
    pooled_y, pooled_base, pooled_blend = [], [], []
    for f in (0, 1):
        va = splits[f][1]
        fit_rows = np.setdiff1d(np.arange(len(y)), va)
        t1 = time.time()
        pred, info = run_fold(X_text, y, fit_rows, va, deadline, log)
        auc = float(roc_auc_score(y[va], pred))
        base = p12[va]
        blend = (1 - WEIGHT) * L(base) + WEIGHT * L(pred)
        a_base, a_blend = float(roc_auc_score(y[va], base)), float(roc_auc_score(y[va], blend))
        rec = {"fold": f, "rows": int(len(va)), "own_auc": auc, "part12_auc": a_base,
               "blend_auc": a_blend, "delta": a_blend - a_base,
               "passes_done": info["passes_done"], "seconds": info["elapsed"]}
        out["folds"].append(rec)
        pooled_y.append(y[va]); pooled_base.append(L(base)); pooled_blend.append(L(blend))
        log(json.dumps(rec))
        np.save(EXP / "results" / f"oof_char_fold{f}.npy", pred)
        (EXP / "results" / "char_fragments.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    yv = np.concatenate([np.asarray(a) for a in pooled_y])
    pb = np.concatenate([np.asarray(a) for a in pooled_base])
    pl = np.concatenate([np.asarray(a) for a in pooled_blend])
    pooled = {"part12_auc": float(roc_auc_score(yv, pb)), "blend_auc": float(roc_auc_score(yv, pl))}
    pooled["delta"] = pooled["blend_auc"] - pooled["part12_auc"]
    pooled["folds_better"] = int(sum(r["delta"] > 0 for r in out["folds"]))
    pooled["passed_gate"] = bool(pooled["folds_better"] == 2 and pooled["delta"] >= 5e-5)
    out["pooled"] = pooled
    out["seconds"] = round(time.time() - t0, 1)
    out["truncated"] = any(r["passes_done"] < PASSES for r in out["folds"])
    (EXP / "results" / "char_fragments.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    log("POOLED " + json.dumps(pooled))


if __name__ == "__main__":
    main()
