"""Kaggle CPU experiment: fixed-score K1 plus a regularized correction from transaction fields."""
import argparse
import hashlib
import json
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder


def rank_logit(a):
    return logit((rankdata(a) - .5) / len(a))


def bins_for_fold(training, other):
    # All transformations are fitted on this fold's training features.
    def encode(frame):
        parts = {}
        for name in training.columns:
            if name in edges:
                parts[name] = np.searchsorted(edges[name], frame[name], side="left")
            else:
                parts[name] = frame[name].astype(str).to_numpy()
        return pd.DataFrame(parts)

    edges = {c: np.unique(np.quantile(training[c], np.arange(1, 8) / 8))
             for c in training if pd.api.types.is_numeric_dtype(training[c]) and training[c].nunique() > 16}
    enc = OneHotEncoder(handle_unknown="ignore")
    train_matrix = enc.fit_transform(encode(training))
    return train_matrix, [enc.transform(encode(v)) for v in other]


def sample_pairs(y, score, seed):
    rng = np.random.default_rng(seed)
    positives = np.flatnonzero(y == 1)
    negatives = np.flatnonzero(y == 0)
    order = negatives[np.argsort(score[negatives], kind="stable")]
    n = len(order)
    position = np.searchsorted(score[order], score[positives])
    radius = max(1, int(np.ceil(.02 * n)))
    lo, hi = np.maximum(0, position - radius), np.minimum(n, position + radius)
    width = hi - lo
    local = lo[:, None] + (rng.random((len(positives), 16)) * width[:, None]).astype(int)
    anywhere = rng.integers(0, n, size=local.shape)
    sampled = np.column_stack((local, anywhere))
    is_local = (sampled >= lo[:, None]) & (sampled < hi[:, None])
    # Correct for the half-local, half-uniform sampling mixture so the target is global.
    weight = 1 / (.5 + .5 * is_local * n / width[:, None])
    return np.repeat(positives, sampled.shape[1]), order[sampled.ravel()], weight.ravel()


def objective(coef, matrix, base, pos, neg, weight):
    score = base + matrix @ coef
    margin = score[pos] - score[neg]
    mass = weight / len(weight)
    g = mass * expit(-margin)
    g_row = np.bincount(neg, weights=g, minlength=len(base)) - np.bincount(pos, weights=g, minlength=len(base))
    loss = np.dot(mass, np.logaddexp(0, -margin)) + .5 * np.dot(coef, coef)
    return loss, np.asarray(matrix.T @ g_row).ravel() + coef


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--k1", type=Path, required=True)
    parser.add_argument("--test", type=Path)
    parser.add_argument("--k1-test", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if (args.test is None) != (args.k1_test is None):
        parser.error("Supply both --test and --k1-test or omit both.")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("--out must be new or empty; each run keeps its own results.")
    train = pd.read_csv(args.train)
    ids = train.pop("id")
    y = train.pop("is_fraud").to_numpy()
    k1 = np.load(args.k1, allow_pickle=False)
    if not (ids.is_unique and len(y) == 699960 and len(train.columns) == 24
            and k1.shape == y.shape and np.isfinite(k1).all()
            and abs(roc_auc_score(y, k1) - .9526642487071364) < 1e-11):
        raise ValueError("Training rows or K1 version differ from the reference dataset.")
    score = rank_logit(k1)
    test = test_score = test_ids = None
    if args.test is not None:
        if hashlib.sha256(args.k1_test.read_bytes()).hexdigest() != "0db9a63bf70e120302a818bf96af68c048ff50750b2545c0d2f402a1d57ca71b":
            raise ValueError("Use the archived K1 test CSV.")
        test = pd.read_csv(args.test)
        test_ids = test.pop("id")
        reference = pd.read_csv(args.k1_test)
        if not (test_ids.is_unique and test_ids.equals(reference.id) and test.columns.equals(train.columns)):
            raise ValueError("Test rows or feature columns are misaligned.")
        test_score = rank_logit(reference.is_fraud.to_numpy())

    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    oof = np.empty(len(y))
    summary, test_scores = [], []
    for f, (fit, val) in enumerate(cv.split(score, y)):
        others = [train.iloc[val]] + ([] if test is None else [test])
        x, transformed = bins_for_fold(train.iloc[fit], others)
        pos, neg, weight = sample_pairs(y[fit], score[fit], 701 + f)
        optim = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B",
                         args=(x, score[fit], pos, neg, weight), options={"maxiter": 80, "gtol": 1e-7})
        if not optim.success:
            raise RuntimeError(optim.message)
        oof[val] = score[val] + transformed[0] @ optim.x
        if test_score is not None:
            test_scores.append(test_score + transformed[1] @ optim.x)
        summary.append(float(roc_auc_score(y[val], oof[val]) - roc_auc_score(y[val], score[val])))
    delta = float(roc_auc_score(y, oof) - roc_auc_score(y, score))
    passed = delta >= .00005 and sum(v > 0 for v in summary) >= 4
    report = {"k1_auc": roc_auc_score(y, score), "candidate_auc": roc_auc_score(y, oof),
              "pooled_delta": delta, "fold_deltas": summary, "passed": passed,
              "limitation": "Exploratory meta-level test on previously used folds; K1 upstream was not retrained."}
    args.out.mkdir(exist_ok=True, parents=True)
    np.save(args.out / "oof.npy", oof)
    if passed and test_scores:
        pred = expit(np.mean(test_scores, axis=0))
        if not np.isfinite(pred).all():
            raise ValueError("Non-finite predictions.")
        pd.DataFrame({"id": test_ids, "is_fraud": pred}).to_csv(args.out / "submission_candidate.csv", index=False)
    (args.out / "result.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
