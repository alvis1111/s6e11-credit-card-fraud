"""Evaluate a three-TE-seed digit LGBM as a seventh nested-stack feature."""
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
TE_SEEDS = (0, 137, 271)


def logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outer-folds", type=int, nargs="+", default=[0, 1])
    args = parser.parse_args()
    y = pd.read_csv(ROOT / "data" / "train.csv", usecols=["is_fraud"])["is_fraud"].to_numpy(dtype=np.int8)
    folds = []
    pooled = {name: [] for name in ("y", "control", "candidate", "single", "bag", "second")}

    for outer_fold in args.outer_folds:
        outer_train, outer_val = list(StratifiedKFold(5, shuffle=True, random_state=314159).split(np.zeros(len(y)), y))[outer_fold]
        position = np.full(len(y), -1, dtype=np.int64)
        position[outer_train] = np.arange(len(outer_train))
        inner_features = np.zeros((len(outer_train), 7))
        outer_features = np.zeros((len(outer_val), 7))
        single_outer_parts, bag_outer_parts, second_outer_parts = [], [], []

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
                if seed == 2026:
                    second_outer_parts.append(fold_predictions["lgb"][2])
                    te_runs = [np.load(RUNS / f"outer{outer_fold}_digitte_inner{inner_fold}_seed{s}.npz") for s in TE_SEEDS]
                    for z in te_runs:
                        assert np.array_equal(z["inner_index"], te_runs[0]["inner_index"])
                        assert np.array_equal(position[z["inner_index"]], fold_predictions["xgb"][0])
                        assert np.array_equal(z["outer_index"], outer_val)
                    pos = position[te_runs[0]["inner_index"]]
                    inner_features[pos, 6] = np.mean([z["inner_val"] for z in te_runs], axis=0)
                    single_outer_parts.append(te_runs[0]["outer_val"])
                    bag_outer_parts.append(np.mean([z["outer_val"] for z in te_runs], axis=0))

            high_col, ebm_col = 2 * repeat_number, 2 * repeat_number + 1
            for inner_fold in range(4):
                pos, high_pred = inner_high_parts[inner_fold]
                ebm_pos, ebm_pred = inner_ebm_parts[inner_fold]
                assert np.array_equal(pos, ebm_pos)
                inner_features[pos, high_col] = high_pred
                inner_features[pos, ebm_col] = ebm_pred
            outer_features[:, high_col] = 0.5 * np.mean(outer_xgb, axis=0) + 0.5 * np.mean(outer_lgb, axis=0)
            outer_features[:, ebm_col] = np.mean(outer_ebm, axis=0)

        single_outer = np.mean(single_outer_parts, axis=0)
        bag_outer = np.mean(bag_outer_parts, axis=0)
        second_outer = np.mean(second_outer_parts, axis=0)
        outer_features[:, 6] = bag_outer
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
            "second_decimal_lgb_auc": roc_auc_score(y[outer_val], second_outer),
            "digit_te_single_seed_auc": roc_auc_score(y[outer_val], single_outer),
            "digit_te_three_seed_auc": roc_auc_score(y[outer_val], bag_outer),
            "three_seed_minus_single": roc_auc_score(y[outer_val], bag_outer) - roc_auc_score(y[outer_val], single_outer),
            "control_stacked_auc": control_auc,
            "candidate_stacked_auc": candidate_auc, "delta": candidate_auc - control_auc,
        })
        for name, values in (("y", y[outer_val]), ("control", control), ("candidate", candidate),
                             ("single", single_outer), ("bag", bag_outer), ("second", second_outer)):
            pooled[name].append(values)
        np.savez_compressed(RESULTS / f"outer{outer_fold}_digit_te_stacked.npz",
                            outer_index=outer_val, stacked=candidate,
                            digit_te_single=single_outer, digit_te_bag=bag_outer)

    yy = np.concatenate(pooled["y"])
    control = np.concatenate(pooled["control"])
    candidate = np.concatenate(pooled["candidate"])
    single = np.concatenate(pooled["single"])
    bag = np.concatenate(pooled["bag"])
    second = np.concatenate(pooled["second"])
    control_auc = roc_auc_score(yy, control)
    candidate_auc = roc_auc_score(yy, candidate)
    single_auc = roc_auc_score(yy, single)
    bag_auc = roc_auc_score(yy, bag)
    delta = candidate_auc - control_auc
    result = {
        "method": "60 fold-safe value/digit TE features; three TE seeds; seventh stacking feature",
        "outer_folds": args.outer_folds, "rows": int(len(yy)), "folds": folds,
        "pooled": {
            "second_decimal_lgb_auc": roc_auc_score(yy, second),
            "digit_te_single_seed_auc": single_auc,
            "digit_te_three_seed_auc": bag_auc,
            "three_seed_minus_single": bag_auc - single_auc,
            "control_stacked_auc": control_auc,
            "candidate_stacked_auc": candidate_auc, "delta": delta,
        },
        "screening_gate": {
            "minimum_pooled_delta": 0.00005,
            "required_positive_outer_folds": len(args.outer_folds),
            "positive_outer_folds": sum(row["delta"] > 0 for row in folds),
            "passed": bool(delta >= 0.00005 and all(row["delta"] > 0 for row in folds)),
        },
        "selection_note": "Outer folds 0 and 1 are reused screening folds; results are not independent confirmation.",
        "candidate_generated": False,
    }
    (RESULTS / "digit_te_stacking_increment.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
