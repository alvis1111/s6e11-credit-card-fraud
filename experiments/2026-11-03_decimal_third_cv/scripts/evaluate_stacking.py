"""Evaluate adding decimal features to the third-CV LightGBM component."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = Path(__file__).resolve().parents[1]
RUNS = EXPERIMENT / "runs"
RESULTS = EXPERIMENT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
BASE_RUNS = ROOT / "experiments" / "2026-11-02_nested_stacking" / "runs"
FIRST_RUNS = ROOT / "experiments" / "2026-11-03_decimal_frequency" / "runs"
SECOND = ROOT / "experiments" / "2026-11-03_decimal_second_cv"
SECOND_RUNS = SECOND / "runs"
SECOND_RESULTS = SECOND / "results"
SEEDS = (42, 2026, 777)


def logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outer-folds", type=int, nargs="+", default=[0, 1])
    args = parser.parse_args()
    y = pd.read_csv(ROOT / "data" / "train.csv", usecols=["is_fraud"])["is_fraud"].to_numpy(dtype=np.int8)
    folds = []
    pooled_y, pooled_control, pooled_candidate, pooled_third = [], [], [], []

    for outer_fold in args.outer_folds:
        outer_train, outer_val = list(StratifiedKFold(5, shuffle=True, random_state=314159).split(np.zeros(len(y)), y))[outer_fold]
        position = np.full(len(y), -1, dtype=np.int64)
        position[outer_train] = np.arange(len(outer_train))
        inner_features = np.zeros((len(outer_train), 6))
        outer_features = np.zeros((len(outer_val), 6))
        third_outer_parts = []

        for repeat_number, seed in enumerate(SEEDS):
            inner_high_parts, inner_ebm_parts = {}, {}
            outer_xgb, outer_lgb, outer_ebm = [], [], []
            variants = ["xgb", "lgb", "ebm_native"] if seed == 42 else [
                "xgb", "lgb", "ebm_bag0", "ebm_bag1", "ebm_bag2", "ebm_bag3"
            ]
            for inner_fold in range(4):
                fold_predictions = {}
                for variant in variants:
                    if seed == 42 and variant == "lgb":
                        stem = FIRST_RUNS / f"outer{outer_fold}_decimal_inner{inner_fold}"
                    elif seed == 2026 and variant == "lgb":
                        stem = SECOND_RUNS / f"outer{outer_fold}_second_decimal_inner{inner_fold}"
                    elif seed == 777 and variant == "lgb":
                        stem = RUNS / f"outer{outer_fold}_third_decimal_inner{inner_fold}"
                    else:
                        stem = BASE_RUNS / f"outer{outer_fold}_repeat{seed}_inner{inner_fold}_{variant}"
                    z = np.load(stem.with_suffix(".npz"))
                    assert np.array_equal(z["outer_index"], outer_val)
                    pos = position[z["inner_index"]]
                    assert np.all(pos >= 0)
                    fold_predictions[variant] = (pos, z["inner_val"], z["outer_val"])
                outer_xgb.append(fold_predictions["xgb"][2])
                outer_lgb.append(fold_predictions["lgb"][2])
                inner_high_parts[inner_fold] = (
                    fold_predictions["xgb"][0],
                    0.5 * fold_predictions["xgb"][1] + 0.5 * fold_predictions["lgb"][1],
                )
                if seed == 42:
                    ebm_inner = fold_predictions["ebm_native"][1]
                    outer_ebm.append(fold_predictions["ebm_native"][2])
                else:
                    ebm_inner = np.mean([fold_predictions[f"ebm_bag{b}"][1] for b in range(4)], axis=0)
                    outer_ebm.append(np.mean([fold_predictions[f"ebm_bag{b}"][2] for b in range(4)], axis=0))
                inner_ebm_parts[inner_fold] = (fold_predictions["xgb"][0], ebm_inner)
                if seed == 777:
                    third_outer_parts.append(fold_predictions["lgb"][2])

            high_col, ebm_col = 2 * repeat_number, 2 * repeat_number + 1
            for inner_fold in range(4):
                pos, high_pred = inner_high_parts[inner_fold]
                ebm_pos, ebm_pred = inner_ebm_parts[inner_fold]
                assert np.array_equal(pos, ebm_pos)
                inner_features[pos, high_col] = high_pred
                inner_features[pos, ebm_col] = ebm_pred
            outer_features[:, high_col] = 0.5 * np.mean(outer_xgb, axis=0) + 0.5 * np.mean(outer_lgb, axis=0)
            outer_features[:, ebm_col] = np.mean(outer_ebm, axis=0)
        third_outer = np.mean(third_outer_parts, axis=0)
        assert np.isfinite(inner_features).all() and np.isfinite(outer_features).all()

        model = make_pipeline(StandardScaler(), LogisticRegression(C=1e-5, solver="lbfgs", max_iter=500, tol=1e-7))
        model.fit(logit(inner_features), y[outer_train])
        candidate = model.predict_proba(logit(outer_features))[:, 1]
        control_z = np.load(SECOND_RESULTS / f"outer{outer_fold}_second_decimal_stacked.npz")
        assert np.array_equal(control_z["outer_index"], outer_val)
        control = control_z["stacked"]
        control_auc = roc_auc_score(y[outer_val], control)
        candidate_auc = roc_auc_score(y[outer_val], candidate)
        folds.append({
            "outer_fold": outer_fold, "rows": int(len(outer_val)),
            "third_decimal_lgb_auc": roc_auc_score(y[outer_val], third_outer),
            "control_stacked_auc": control_auc,
            "candidate_stacked_auc": candidate_auc, "delta": candidate_auc - control_auc,
        })
        pooled_y.append(y[outer_val])
        pooled_control.append(control)
        pooled_candidate.append(candidate)
        pooled_third.append(third_outer)
        np.savez_compressed(RESULTS / f"outer{outer_fold}_third_decimal_stacked.npz",
                            outer_index=outer_val, stacked=candidate, third_decimal_lgb=third_outer)

    yy = np.concatenate(pooled_y)
    control = np.concatenate(pooled_control)
    candidate = np.concatenate(pooled_candidate)
    third = np.concatenate(pooled_third)
    control_auc = roc_auc_score(yy, control)
    candidate_auc = roc_auc_score(yy, candidate)
    result = {
        "method": "Decimal features on all three CV LightGBM components",
        "outer_folds": args.outer_folds, "rows": int(len(yy)), "folds": folds,
        "pooled": {
            "third_decimal_lgb_auc": roc_auc_score(yy, third),
            "control_stacked_auc": control_auc,
            "candidate_stacked_auc": candidate_auc,
            "delta": candidate_auc - control_auc,
        },
        "selection_note": "Outer folds 0 and 1 are screening folds; any expansion must be reported separately.",
        "candidate_generated": False,
    }
    (RESULTS / "third_decimal_stacking_increment.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
