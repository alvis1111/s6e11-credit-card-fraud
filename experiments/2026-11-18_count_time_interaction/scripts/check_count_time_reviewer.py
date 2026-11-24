"""Kaggle CPU: python check_count_time.py --train train.csv --k1 K1_O.npy"""
import argparse
import os

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import json
import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


NUMERIC = ["amount_usd", "account_balance_usd", "distance_from_home_km",
           "hours_since_last_txn", "velocity_score", "merchant_risk_score"]


def make_features(frame, fit):
    # For training rows, omit the row's own occurrence from frequency tables.
    inside = np.zeros(len(frame), dtype=int)
    inside[fit] = 1
    support = np.zeros(len(frame))
    for name in NUMERIC:
        counts = frame[name].iloc[fit].value_counts()
        support += np.log1p(frame[name].map(counts).fillna(0).to_numpy() - inside)
    common = support > np.quantile(support[fit], .2)
    hours = frame.hours_since_last_txn.to_numpy()
    edges = np.unique(np.quantile(hours[fit], np.arange(1, 10) / 10))
    hour_bin = np.searchsorted(edges, hours)
    count = frame.txn_count_last_24h.to_numpy(dtype=int)
    assert count.min() >= 0
    table = np.ones((count[fit].max() + 2, len(edges) + 1))
    count = np.minimum(count, len(table) - 1)
    np.add.at(table, (count[fit], hour_bin[fit]), 1)
    expected = (table.sum(axis=1)[count] - inside) * (table.sum(axis=0)[hour_bin] - inside)
    observed = (table.sum() - inside) * (table[count, hour_bin] - inside)
    surprise = np.log(expected / observed)
    cutoff = np.quantile(surprise[fit][common[fit]], .8)
    return common, common & (surprise >= cutoff)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True)
    parser.add_argument("--k1", required=True)
    args = parser.parse_args()
    data = pd.read_csv(args.train, usecols=["id", "is_fraud", "txn_count_last_24h", *NUMERIC])
    y = data.is_fraud.to_numpy()
    k1 = np.load(args.k1, allow_pickle=False)
    assert data.id.is_unique and k1.shape == y.shape and np.isfinite(k1).all()
    base_auc = roc_auc_score(y, k1)
    assert abs(base_auc - .9526642487071364) < 1e-10, "Check K1 version and row order"
    z = logit((rankdata(k1) - .5) / len(k1))
    scores = np.empty((len(y), 2))
    per_fold = []
    for fit, val in StratifiedKFold(5, shuffle=True, random_state=42).split(z, y):
        common, unusual = make_features(data, fit)
        X = np.column_stack((z, common, unusual))
        for idx, n_cols in enumerate((2, 3)):
            clf = LogisticRegression(C=1, solver="lbfgs", max_iter=300, tol=1e-7)
            clf.fit(X[fit, :n_cols], y[fit])
            assert clf.n_iter_.max() < clf.max_iter
            scores[val, idx] = clf.decision_function(X[val, :n_cols])
        aucs = [roc_auc_score(y[val], scores[val, i]) for i in range(2)]
        per_fold.append([aucs[1] - aucs[0], aucs[1] - roc_auc_score(y[val], z[val])])
    a, b = [roc_auc_score(y, scores[:, i]) for i in range(2)]
    deltas = np.asarray(per_fold)
    report = dict(k1_auc=base_auc, control_auc=a, candidate_auc=b, delta_vs_control=b-a,
                  delta_vs_k1=b-base_auc, fold_delta_vs_control_and_k1=per_fold,
                  meets_screen=bool(min(b-a, b-base_auc) >= .00005 and (np.sum(deltas > 0, axis=0) >= 4).all()))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
