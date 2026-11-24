"""Train one full-budget EBM outer bag on one repeated-CV fold."""
import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = Path(__file__).resolve().parents[1]
OUT = EXPERIMENT / "runs"
OUT.mkdir(parents=True, exist_ok=True)
CV_SEED = 2026


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--bag", type=int, required=True)
    args = parser.parse_args()
    raw = pd.read_csv(ROOT / "data" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv")
    y = raw["is_fraud"].to_numpy(dtype=np.int8)
    x = raw.drop(columns=["id", "is_fraud"])
    xt = test.drop(columns="id")
    train_idx, val_idx = list(StratifiedKFold(5, shuffle=True, random_state=CV_SEED).split(x, y))[args.fold]
    dest = OUT / f"ebm_fold{args.fold}_bag{args.bag}.npz"
    if dest.exists():
        print(f"CACHED fold={args.fold} bag={args.bag}", flush=True)
        return
    params = {
        "interactions": 10, "max_bins": 1024, "max_interaction_bins": 64,
        "outer_bags": 1, "learning_rate": 0.02, "max_rounds": 8000,
        "early_stopping_rounds": 100, "min_samples_leaf": 20,
        "reg_lambda": 1.0, "n_jobs": 8, "random_state": 42 + args.bag,
    }
    started = time.time()
    print(f"START full EBM fold={args.fold} bag={args.bag}", flush=True)
    model = ExplainableBoostingClassifier(**params)
    model.fit(x.iloc[train_idx], y[train_idx])
    val_pred = model.predict_proba(x.iloc[val_idx])[:, 1]
    test_pred = model.predict_proba(xt)[:, 1]
    val_score = model.decision_function(x.iloc[val_idx])
    test_score = model.decision_function(xt)
    result = {
        "fold": args.fold, "bag": args.bag, "cv_seed": CV_SEED,
        "seconds": time.time() - started, "auc": roc_auc_score(y[val_idx], val_pred),
        "best_iteration": np.asarray(model.best_iteration_).tolist(),
        "term_names": list(model.term_names_),
        "interaction_terms": [t for t in model.term_names_ if " & " in t],
        "params": params,
    }
    np.savez_compressed(dest, index=val_idx, val=val_pred, pred=test_pred, val_score=val_score, test_score=test_score)
    dest.with_suffix(".json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    joblib.dump(model, dest.with_suffix(".joblib"), compress=3)
    print("RESULT " + json.dumps({k: v for k, v in result.items() if k not in ("params", "term_names")}), flush=True)
    del model


if __name__ == "__main__":
    main()
