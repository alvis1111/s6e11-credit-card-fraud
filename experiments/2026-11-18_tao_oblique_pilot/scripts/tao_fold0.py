"""TAO-style oblique-tree features: leakage-free single-fold pilot (2026-11-18).

The public TAO code reuses training data across folds and picks weights on the same OOF, so it
cannot be adopted as-is. This pilot tests the underlying question on one fold only:

    do oblique (linear-split) tree features add anything to a plain GBDT on the raw fields?

Design, fixed before the run:
  fold            community seed-42 fold 0; fit on the other four folds (559,968 rows)
  control A       LightGBM on the 24 raw fields
  candidate B     same LightGBM plus 30 leaf-value features from oblique trees fitted ONLY on
                  the fold's training rows (subsample of 150k), depth 3, 12 random projections
                  per node, leaf values = training-fold positive rate with a prior
  primary         L(K1) + 0.15*(L(v5) - L(v28)), the OOF vector behind submission_cv_0.95385
  report          AUC(A), AUC(B), B-A, and fixed 5% / 10% blends of B against the primary
  screening hint  B beats A and the 5% blend against the primary is >= +2e-5 on this fold;
                  only then is a five-fold run worth the compute
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

EXP = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[3]
K1 = ROOT / "experiments" / "2026-11-17_cv_replay_audit" / "results" / "K1_O.npy"
V5 = Path(r"C:/Users/GEM07/Documents/Codex/2026-11-01/https-www-kaggle-com-competitions-playground/outputs/evidence_review_2026-11-18/v5/oof_preds.csv")
V28 = Path(r"C:/Users/GEM07/Documents/Codex/2026-11-01/https-www-kaggle-com-competitions-playground/outputs/evidence_review_2026-11-18/v28/oof_preds.csv")
CAT = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
N_TREES, DEPTH, N_PROJ, SUB = 30, 3, 12, 150_000
SEED = 20261118


def L(v):
    v = np.asarray(v, dtype=np.float64).ravel()
    return logit(np.clip((rankdata(v) - 0.5) / len(v), 1e-7, 1 - 1e-7))


class ObliqueForest:
    """Depth-limited trees whose splits are linear projections of the numeric block."""

    def __init__(self, n_trees=N_TREES, depth=DEPTH, n_proj=N_PROJ, seed=SEED):
        self.n_trees, self.depth, self.n_proj, self.rng = n_trees, depth, n_proj, np.random.default_rng(seed)

    def fit(self, Z, y):
        self.trees = []
        n, d = Z.shape
        for _ in range(self.n_trees):
            nodes = [(np.arange(n), 0)]
            tree = []
            while nodes:
                idx, dep = nodes.pop()
                if dep >= self.depth or len(idx) < 5_000 or y[idx].min() == y[idx].max():
                    tree.append({"leaf": True, "p": float((y[idx].sum() + 20 * 0.05) / (len(idx) + 20))})
                    continue
                best = None
                for _p in range(self.n_proj):
                    w = self.rng.normal(size=d)
                    w /= np.linalg.norm(w)
                    proj = Z[idx] @ w
                    qs = np.quantile(proj, [0.25, 0.5, 0.75])
                    for t in qs:
                        left = proj <= t
                        if left.sum() < 2_000 or (~left).sum() < 2_000:
                            continue
                        score = self._gini(y[idx][left], y[idx][~left])
                        if best is None or score < best[0]:
                            best = (score, w, float(t), left)
                if best is None:
                    tree.append({"leaf": True, "p": float((y[idx].sum() + 20 * 0.05) / (len(idx) + 20))})
                    continue
                _, w, t, left = best
                tree.append({"leaf": False, "w": w, "t": t, "node": len(tree)})
                pos = len(tree) - 1
                nodes.append((idx[left], dep + 1))
                nodes.append((idx[~left], dep + 1))
            self.trees.append(tree)
        return self

    @staticmethod
    def _gini(a, b):
        na, nb = len(a), len(b)
        ga = 1 - (a.mean() ** 2 + (1 - a.mean()) ** 2)
        gb = 1 - (b.mean() ** 2 + (1 - b.mean()) ** 2)
        return (na * ga + nb * gb) / (na + nb)

    def transform(self, Z):
        out = np.empty((len(Z), self.n_trees), dtype=np.float32)
        for ti, tree in enumerate(self.trees):
            node = np.zeros(len(Z), dtype=int)
            active = np.ones(len(Z), dtype=bool)
            for step in range(2 ** (self.depth + 1)):
                if step >= len(tree):
                    break
                nd = tree[step]
                if nd["leaf"]:
                    sel = active & (node == step)
                    out[sel, ti] = nd["p"]
                    continue
                sel = active & (node == step)
                if not sel.any():
                    continue
                go_left = (Z[sel] @ nd["w"]) <= nd["t"]
                idx = np.flatnonzero(sel)
                node[idx[go_left]] = 2 * step + 1
                node[idx[~go_left]] = 2 * step + 2
            # any row still on an internal node falls back to the root value
            left_over = ~np.isin(node, [i for i, t in enumerate(tree) if t.get("leaf")])
            if left_over.any():
                leaf_vals = [t["p"] for t in tree if t.get("leaf")]
                out[left_over, ti] = float(np.mean(leaf_vals)) if leaf_vals else 0.05
        return out


def main() -> None:
    t0 = time.time()
    tr = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "train.csv")
    y = tr["is_fraud"].to_numpy(np.int8)
    num_cols = [c for c in tr.columns if c not in CAT + ["id", "is_fraud"]]
    Z = tr[num_cols].to_numpy(np.float64)
    cat_codes = np.column_stack([tr[c].astype("category").cat.codes for c in CAT]).astype(np.float32)

    k1 = np.load(K1)
    v5 = pd.read_csv(V5)["is_fraud"].to_numpy(np.float64)
    v28 = pd.read_csv(V28)["is_fraud"].to_numpy(np.float64)
    primary = L(k1) + 0.15 * (L(v5) - L(v28))

    splits = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))
    fit, val = splits[0]
    rng = np.random.default_rng(SEED)
    sub = rng.choice(fit, size=min(SUB, len(fit)), replace=False)

    forest = ObliqueForest().fit(Z[sub], y[sub])
    F = forest.transform(Z)
    print(f"oblique forest: {N_TREES} trees, {time.time()-t0:.0f}s", flush=True)

    params = dict(objective="binary", learning_rate=0.03, num_leaves=63, min_child_samples=100,
                  feature_fraction=0.9, bagging_fraction=0.9, bagging_freq=1, verbose=-1,
                  num_threads=2, seed=SEED)
    base_feats = np.column_stack([Z, cat_codes])
    A = lgb.train(params, lgb.Dataset(base_feats[fit], y[fit], categorical_feature=list(range(len(num_cols), len(num_cols) + len(CAT)))),
                  num_boost_round=800)
    B = lgb.train(params, lgb.Dataset(np.column_stack([base_feats, F])[fit], y[fit],
                                      categorical_feature=list(range(len(num_cols), len(num_cols) + len(CAT)))),
                  num_boost_round=800)
    pa = A.predict(base_feats[val])
    pb = B.predict(np.column_stack([base_feats, F])[val])
    out = {"rows_fit": int(len(fit)), "rows_val": int(len(val)),
           "A_auc": float(roc_auc_score(y[val], pa)), "B_auc": float(roc_auc_score(y[val], pb))}
    out["B_minus_A"] = out["B_auc"] - out["A_auc"]
    prim = primary[val]
    out["primary_auc"] = float(roc_auc_score(y[val], prim))
    for w in (0.05, 0.10):
        blend = (1 - w) * L(prim) + w * L(pb)
        out[f"blend_{int(w*100)}_auc"] = float(roc_auc_score(y[val], blend))
        out[f"blend_{int(w*100)}_delta"] = out[f"blend_{int(w*100)}_auc"] - out["primary_auc"]
    out["screening_hint_met"] = bool(out["B_minus_A"] > 0 and out["blend_5_delta"] >= 2e-5)
    out["seconds"] = round(time.time() - t0, 1)
    (EXP / "results").mkdir(parents=True, exist_ok=True)
    (EXP / "results" / "tao_fold0.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
