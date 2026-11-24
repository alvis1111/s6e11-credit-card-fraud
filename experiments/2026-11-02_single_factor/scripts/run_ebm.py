"""Single-factor EBM tests with a fixed 50% EBM blend and bounded wall time."""
import argparse
import json
import os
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
HIGH = np.load(ROOT / "experiments" / "2026-11-02_high_bin_ebm" / "results" / "high_bin_predictions.npz")
REFINED = np.load(ROOT / "experiments" / "2026-11-02_ebm_refine" / "results" / "predictions.npz")
CONFIGS = {
    "bins2048": {"max_bins": 2048, "interactions": 10},
    "interactions0": {"max_bins": 1024, "interactions": 0},
}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=CONFIGS, required=True)
    parser.add_argument("--folds", type=int, nargs="+", required=True)
    args = parser.parse_args()
    raw = pd.read_csv(ROOT / "data" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv")
    y = raw["is_fraud"].to_numpy(dtype=np.int8)
    x = raw.drop(columns=["id", "is_fraud"])
    xt = test.drop(columns="id")
    splits = list(StratifiedKFold(5, shuffle=True, random_state=42).split(x, y))
    high_oof = HIGH["high_bin_both_oof"]
    refined_oof = REFINED["refined_ebm_oof"]
    base50 = 0.5 * high_oof + 0.5 * refined_oof

    for fold in args.folds:
        train_idx, val_idx = splits[fold]
        dest = OUT / f"{args.variant}_fold{fold}.npz"
        if dest.exists():
            print(f"CACHED {args.variant} fold={fold}", flush=True)
            continue
        started = time.time()
        def stop_at_budget(bag, step, progress, score, _started=started):
            return time.time() - _started > 240
        params = {
            **CONFIGS[args.variant],
            "max_interaction_bins": 64,
            "outer_bags": 4,
            "learning_rate": 0.02,
            "max_rounds": 8000,
            "early_stopping_rounds": 100,
            "min_samples_leaf": 20,
            "reg_lambda": 1.0,
            "n_jobs": 8,
            "random_state": 42,
            "callback": stop_at_budget,
        }
        print(f"START {args.variant} fold={fold}", flush=True)
        model = ExplainableBoostingClassifier(**params)
        model.fit(x.iloc[train_idx], y[train_idx])
        elapsed = time.time() - started
        val_pred = model.predict_proba(x.iloc[val_idx])[:, 1]
        test_pred = model.predict_proba(xt)[:, 1]
        candidate50 = 0.5 * high_oof[val_idx] + 0.5 * val_pred
        candidate30 = 0.7 * high_oof[val_idx] + 0.3 * val_pred
        base30 = 0.7 * high_oof[val_idx] + 0.3 * refined_oof[val_idx]
        auc = lambda p: float(roc_auc_score(y[val_idx], p))
        result = {
            "variant": args.variant,
            "fold": fold,
            "seconds": elapsed,
            "time_callback_triggered": elapsed > 240,
            "auc": auc(val_pred),
            "base50_auc": auc(base50[val_idx]),
            "candidate50_auc": auc(candidate50),
            "base30_auc": auc(base30),
            "candidate30_auc": auc(candidate30),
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
