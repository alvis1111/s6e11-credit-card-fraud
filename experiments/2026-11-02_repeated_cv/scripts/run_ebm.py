"""Train the frozen four-bag EBM on repeated CV folds with a recorded time budget."""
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
    parser.add_argument("--folds", type=int, nargs="+", required=True)
    args = parser.parse_args()
    raw = pd.read_csv(ROOT / "data" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv")
    y = raw["is_fraud"].to_numpy(dtype=np.int8)
    x = raw.drop(columns=["id", "is_fraud"])
    xt = test.drop(columns="id")
    splits = list(StratifiedKFold(5, shuffle=True, random_state=CV_SEED).split(x, y))
    for fold in args.folds:
        dest = OUT / f"ebm_fold{fold}.npz"
        if dest.exists():
            print(f"CACHED ebm fold={fold}", flush=True)
            continue
        train_idx, val_idx = splits[fold]
        started = time.time()
        def stop_at_budget(bag, step, progress, score, _started=started):
            return time.time() - _started > 240
        params = {
            "interactions": 10, "max_bins": 1024, "max_interaction_bins": 64,
            "outer_bags": 4, "learning_rate": 0.02, "max_rounds": 8000,
            "early_stopping_rounds": 100, "min_samples_leaf": 20,
            "reg_lambda": 1.0, "n_jobs": 8, "random_state": 42,
            "callback": stop_at_budget,
        }
        print(f"START ebm fold={fold}", flush=True)
        model = ExplainableBoostingClassifier(**params)
        model.fit(x.iloc[train_idx], y[train_idx])
        elapsed = time.time() - started
        val_pred = model.predict_proba(x.iloc[val_idx])[:, 1]
        test_pred = model.predict_proba(xt)[:, 1]
        result = {
            "variant": "ebm", "fold": fold, "cv_seed": CV_SEED,
            "seconds": elapsed, "time_callback_triggered": elapsed > 240,
            "auc": roc_auc_score(y[val_idx], val_pred),
            "best_iteration": np.asarray(model.best_iteration_).tolist(),
            "term_names": list(model.term_names_),
            "params": {k: v for k, v in params.items() if k != "callback"},
        }
        np.savez_compressed(dest, index=val_idx, val=val_pred, pred=test_pred)
        dest.with_suffix(".json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        model.callback = None
        joblib.dump(model, dest.with_suffix(".joblib"), compress=3)
        print("RESULT " + json.dumps({k: v for k, v in result.items() if k not in ("params", "term_names")}), flush=True)
        del model


if __name__ == "__main__":
    main()
