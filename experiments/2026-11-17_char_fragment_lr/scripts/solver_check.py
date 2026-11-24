"""Solver-stable check for the character-fragment representation (review step A).

The first run used SGDClassifier(loss='log_loss', alpha=1e-7, learning_rate='optimal'),
which drove margins to the hundreds and produced exact 0/1 probabilities by float64
underflow. This script keeps the same 11 fields, the same tokens and the same hashing, and
only changes the solver:

    LogisticRegression(C=1.0, solver='liblinear', dual=False, tol=1e-4, max_iter=200)

Reported: ConvergenceWarning presence, n_iter_, a numerically stable logistic loss
mean(logaddexp(0, m) - y*m) on raw margins, inner AUC from margins, coefficient norm,
exact 0/1 counts in predict_proba, and wall time. A run that hits max_iter is reported as
not converged, not as a validated configuration.
"""

from __future__ import annotations

import importlib.util
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

EXP = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("run_char", EXP / "scripts" / "run_char.py")
rc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rc)

BUDGET_S = 30 * 60


def stable_loss(m, y):
    return float(np.mean(np.logaddexp(0.0, m) - y * m))


def main() -> None:
    t0 = time.time()
    tr = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "train.csv")
    text = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "train.csv", usecols=rc.NUM, dtype=str)
    y = tr["is_fraud"].to_numpy(np.int8)
    X_text = rc.tokens_for({c: text[c].to_numpy() for c in rc.NUM},
                           {c: tr[c].astype(str).to_numpy() for c in rc.CAT}, len(tr))
    print(f"[{time.time()-t0:5.0f}s] tokens built", flush=True)

    splits = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))
    va = splits[0][1]
    fit_rows = np.setdiff1d(np.arange(len(y)), va)
    inner = list(StratifiedKFold(10, shuffle=True, random_state=0).split(np.zeros(len(fit_rows)), y[fit_rows]))
    itr, iva = fit_rows[inner[0][0]], fit_rows[inner[0][1]]
    print(f"inner fit {len(itr)}, inner val {len(iva)}, outer val {len(va)}", flush=True)

    vec = HashingVectorizer(n_features=rc.N_FEATURES, alternate_sign=False, norm=None,
                            analyzer="word", token_pattern=r"\S+", dtype=np.float64)
    Xtr = vec.transform([X_text[i] for i in itr])
    Xiv = vec.transform([X_text[i] for i in iva])
    print(f"[{time.time()-t0:5.0f}s] hashed: train {Xtr.shape} nnz/row {Xtr.getnnz()/Xtr.shape[0]:.0f}", flush=True)

    clf = LogisticRegression(C=1.0, solver="liblinear", dual=False, tol=1e-4, max_iter=200)
    caught: list[str] = []
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always", ConvergenceWarning)
        t_fit = time.time()
        clf.fit(Xtr, y[itr])
        fit_s = time.time() - t_fit
        caught = [str(w.message) for w in rec if issubclass(w.category, ConvergenceWarning)]

    m_in = clf.decision_function(Xiv)
    out = {
        "solver": "liblinear", "C": 1.0, "tol": 1e-4, "max_iter": 200,
        "fit_seconds": round(fit_s, 1), "n_iter": int(np.ravel(clf.n_iter_)[0]),
        "converged": not caught, "convergence_warnings": caught[:3],
        "inner_auc_margin": float(roc_auc_score(y[iva], m_in)),
        "inner_logloss_stable": stable_loss(m_in, y[iva]),
        "coef_norm": float(np.linalg.norm(clf.coef_)),
        "margin_p01": float(np.quantile(m_in, 0.01)), "margin_p50": float(np.median(m_in)),
        "margin_p99": float(np.quantile(m_in, 0.99)),
        "margin_min": float(m_in.min()), "margin_max": float(m_in.max()),
        "rows_below_minus745": int((m_in < -745).sum()),
        "seconds_total": round(time.time() - t0, 1),
    }
    np.save(EXP / "results" / "liblinear_margin_fold0.npy", m_in)
    (EXP / "results" / "solver_check.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
