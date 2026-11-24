"""Evaluate completed two-outer-fold feature ablations against saved controls."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = Path(__file__).resolve().parents[1]
RUNS = EXPERIMENT / "runs"
RESULTS = EXPERIMENT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
CONTROL_RUNS = ROOT / "experiments" / "2026-11-02_nested_stacking" / "runs"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outer-folds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--variants", nargs="+", default=["decimal", "frequency"])
    parser.add_argument("--output", default="ablation_metrics.json")
    args = parser.parse_args()
    y = pd.read_csv(ROOT / "data" / "train.csv", usecols=["is_fraud"])["is_fraud"].to_numpy(dtype=np.int8)
    folds = []
    pooled = {"y": [], "control": []}
    for variant in args.variants:
        pooled[variant] = []

    for outer_fold in args.outer_folds:
        control_parts = []
        outer_index = None
        for inner_fold in range(4):
            z = np.load(CONTROL_RUNS / f"outer{outer_fold}_repeat42_inner{inner_fold}_lgb.npz")
            if outer_index is None:
                outer_index = z["outer_index"]
            assert np.array_equal(z["outer_index"], outer_index)
            control_parts.append(z["outer_val"])
        control = np.mean(control_parts, axis=0)
        fold = {
            "outer_fold": outer_fold, "rows": int(len(outer_index)),
            "control_auc": roc_auc_score(y[outer_index], control), "variants": {},
        }
        pooled["y"].append(y[outer_index])
        pooled["control"].append(control)
        for variant in args.variants:
            parts = []
            for inner_fold in range(4):
                stem = RUNS / f"outer{outer_fold}_{variant}_inner{inner_fold}"
                z = np.load(stem.with_suffix(".npz"))
                assert np.array_equal(z["outer_index"], outer_index)
                parts.append(z["outer_val"])
            pred = np.mean(parts, axis=0)
            auc = roc_auc_score(y[outer_index], pred)
            fold["variants"][variant] = {"auc": auc, "delta": auc - fold["control_auc"]}
            pooled[variant].append(pred)
        folds.append(fold)

    pooled_y = np.concatenate(pooled["y"])
    pooled_control = np.concatenate(pooled["control"])
    pooled_control_auc = roc_auc_score(pooled_y, pooled_control)
    pooled_metrics = {"control_auc": pooled_control_auc, "variants": {}}
    for variant in args.variants:
        pred = np.concatenate(pooled[variant])
        auc = roc_auc_score(pooled_y, pred)
        pooled_metrics["variants"][variant] = {"auc": auc, "delta": auc - pooled_control_auc}
    result = {
        "outer_folds": args.outer_folds, "rows": int(len(pooled_y)),
        "control": "Mean of the four existing repeat=42 nested LightGBM outer predictions",
        "folds": folds, "pooled": pooled_metrics,
        "scope_limit": "Feature ablation against the repeat=42 LightGBM control; outer folds 0 and 1 were used for screening, and this is not a stacking increment test.",
        "candidate_generated": False,
    }
    (RESULTS / args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
