"""Evaluate depth-3 decimal CatBoost as a seventh nested stacking feature."""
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
BASE = ROOT / "experiments" / "2026-11-02_nested_stacking"
BASE_RUNS = BASE / "runs"
DECIMAL = ROOT / "experiments" / "2026-11-03_decimal_frequency"
DECIMAL_RUNS = DECIMAL / "runs"
DECIMAL_RESULTS = DECIMAL / "results"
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
    pooled_y, pooled_control, pooled_candidate, pooled_cat = [], [], [], []

    for outer_fold in args.outer_folds:
        outer_train, outer_val = list(StratifiedKFold(5, shuffle=True, random_state=314159).split(np.zeros(len(y)), y))[outer_fold]
        position = np.full(len(y), -1, dtype=np.int64)
        position[outer_train] = np.arange(len(outer_train))
        inner_features = np.zeros((len(outer_train), 7))
        outer_features = np.zeros((len(outer_val), 7))
        cat_outer_parts = []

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
                        stem = DECIMAL_RUNS / f"outer{outer_fold}_decimal_inner{inner_fold}"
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

                if seed == 42:
                    cat_z = np.load(RUNS / f"outer{outer_fold}_decimal_cat_inner{inner_fold}.npz")
                    assert np.array_equal(position[cat_z["inner_index"]], fold_predictions["xgb"][0])
                    assert np.array_equal(cat_z["outer_index"], outer_val)
                    inner_features[fold_predictions["xgb"][0], 6] = cat_z["inner_val"]
                    cat_outer_parts.append(cat_z["outer_val"])

            high_col, ebm_col = 2 * repeat_number, 2 * repeat_number + 1
            for inner_fold in range(4):
                pos, high_pred = inner_high_parts[inner_fold]
                ebm_pos, ebm_pred = inner_ebm_parts[inner_fold]
                assert np.array_equal(pos, ebm_pos)
                inner_features[pos, high_col] = high_pred
                inner_features[pos, ebm_col] = ebm_pred
            outer_features[:, high_col] = 0.5 * np.mean(outer_xgb, axis=0) + 0.5 * np.mean(outer_lgb, axis=0)
            outer_features[:, ebm_col] = np.mean(outer_ebm, axis=0)
        outer_features[:, 6] = np.mean(cat_outer_parts, axis=0)
        assert np.isfinite(inner_features).all() and np.isfinite(outer_features).all()

        model = make_pipeline(StandardScaler(), LogisticRegression(C=1e-5, solver="lbfgs", max_iter=500, tol=1e-7))
        model.fit(logit(inner_features), y[outer_train])
        candidate = model.predict_proba(logit(outer_features))[:, 1]
        control_z = np.load(DECIMAL_RESULTS / f"outer{outer_fold}_decimal_stacked.npz")
        assert np.array_equal(control_z["outer_index"], outer_val)
        control = control_z["stacked"]
        control_auc = roc_auc_score(y[outer_val], control)
        candidate_auc = roc_auc_score(y[outer_val], candidate)
        cat_auc = roc_auc_score(y[outer_val], outer_features[:, 6])
        folds.append({
            "outer_fold": outer_fold, "rows": int(len(outer_val)),
            "decimal_cat_auc": cat_auc, "control_stacked_auc": control_auc,
            "candidate_stacked_auc": candidate_auc, "delta": candidate_auc - control_auc,
        })
        pooled_y.append(y[outer_val])
        pooled_control.append(control)
        pooled_candidate.append(candidate)
        pooled_cat.append(outer_features[:, 6])
        np.savez_compressed(RESULTS / f"outer{outer_fold}_decimal_cat_stacked.npz",
                            outer_index=outer_val, stacked=candidate, decimal_cat=outer_features[:, 6])

    yy = np.concatenate(pooled_y)
    control = np.concatenate(pooled_control)
    candidate = np.concatenate(pooled_candidate)
    cat = np.concatenate(pooled_cat)
    control_auc = roc_auc_score(yy, control)
    candidate_auc = roc_auc_score(yy, candidate)
    result = {
        "method": "Decimal Stacking plus depth-3 decimal CatBoost as a seventh logit feature",
        "outer_folds": args.outer_folds, "rows": int(len(yy)), "folds": folds,
        "pooled": {
            "decimal_cat_auc": roc_auc_score(yy, cat),
            "control_stacked_auc": control_auc,
            "candidate_stacked_auc": candidate_auc,
            "delta": candidate_auc - control_auc,
        },
        "selection_note": "Outer folds 0 and 1 are screening folds; any expansion must be reported separately.",
        "candidate_generated": False,
    }
    (RESULTS / "decimal_cat_stacking_increment.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
