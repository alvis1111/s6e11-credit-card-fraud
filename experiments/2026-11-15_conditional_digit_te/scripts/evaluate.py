"""Evaluate category-conditional digit TE in paired two-fold nested stacks."""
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
SECOND_RUNS = ROOT / "experiments" / "2026-11-03_decimal_second_cv" / "runs"
DIGIT_RUNS = ROOT / "experiments" / "2026-11-03_digit_te_bag" / "runs"
SEEDS = (42, 2026, 777)
GROUPS = ("merchant_digit", "channel_digit", "card_digit")
THRESHOLD = 0.00005
REFERENCE_CONTROL = 0.9484248557425498


def logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def fit_stack(inner, outer, y_train):
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1e-5, solver="lbfgs", max_iter=500, tol=1e-7))
    model.fit(logit(inner), y_train)
    return model.predict_proba(logit(outer))[:, 1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outer-folds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--groups", nargs="+", choices=list(GROUPS), default=list(GROUPS))
    args = parser.parse_args()
    y = pd.read_csv(ROOT / "data" / "train.csv", usecols=["is_fraud"])["is_fraud"].to_numpy(dtype=np.int8)
    pooled = {group: {"y": [], "control": [], "candidate": [], "control_member": [], "candidate_member": []} for group in args.groups}
    fold_rows = {group: [] for group in args.groups}

    for outer_fold in args.outer_folds:
        outer_train, outer_val = list(StratifiedKFold(5, shuffle=True, random_state=314159).split(np.zeros(len(y)), y))[outer_fold]
        position = np.full(len(y), -1, dtype=np.int64)
        position[outer_train] = np.arange(len(outer_train))
        inner_six = np.zeros((len(outer_train), 6))
        outer_six = np.zeros((len(outer_val), 6))
        control_inner = np.zeros(len(outer_train))
        control_outer_parts = []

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
                inner_high_parts[inner_fold] = (fold_predictions["xgb"][0], 0.5 * fold_predictions["xgb"][1] + 0.5 * fold_predictions["lgb"][1])
                if seed == 42:
                    ebm_inner = fold_predictions["ebm_native"][1]
                    outer_ebm.append(fold_predictions["ebm_native"][2])
                else:
                    ebm_inner = np.mean([fold_predictions[f"ebm_bag{b}"][1] for b in range(4)], axis=0)
                    outer_ebm.append(np.mean([fold_predictions[f"ebm_bag{b}"][2] for b in range(4)], axis=0))
                inner_ebm_parts[inner_fold] = (fold_predictions["xgb"][0], ebm_inner)
                if seed == 2026:
                    z = np.load(DIGIT_RUNS / f"outer{outer_fold}_digitte_inner{inner_fold}_seed0.npz")
                    assert np.array_equal(z["outer_index"], outer_val)
                    pos = position[z["inner_index"]]
                    assert np.array_equal(pos, fold_predictions["xgb"][0])
                    control_inner[pos] = z["inner_val"]
                    control_outer_parts.append(z["outer_val"])

            high_col, ebm_col = 2 * repeat_number, 2 * repeat_number + 1
            for inner_fold in range(4):
                pos, high_pred = inner_high_parts[inner_fold]
                ebm_pos, ebm_pred = inner_ebm_parts[inner_fold]
                assert np.array_equal(pos, ebm_pos)
                inner_six[pos, high_col] = high_pred
                inner_six[pos, ebm_col] = ebm_pred
            outer_six[:, high_col] = 0.5 * np.mean(outer_xgb, axis=0) + 0.5 * np.mean(outer_lgb, axis=0)
            outer_six[:, ebm_col] = np.mean(outer_ebm, axis=0)

        control_outer = np.mean(control_outer_parts, axis=0)
        control_inner_features = np.column_stack([inner_six, control_inner])
        control_outer_features = np.column_stack([outer_six, control_outer])
        assert np.isfinite(control_inner_features).all() and np.isfinite(control_outer_features).all()
        control = fit_stack(control_inner_features, control_outer_features, y[outer_train])
        np.savez_compressed(RESULTS / f"outer{outer_fold}_single_control.npz", outer_index=outer_val,
                            stacked=control, member=control_outer)

        for group in args.groups:
            candidate_inner = np.zeros(len(outer_train))
            candidate_outer_parts = []
            for inner_fold in range(4):
                z = np.load(RUNS / f"outer{outer_fold}_{group}_inner{inner_fold}_seed0.npz")
                assert np.array_equal(z["outer_index"], outer_val)
                pos = position[z["inner_index"]]
                assert np.all(pos >= 0)
                candidate_inner[pos] = z["inner_val"]
                candidate_outer_parts.append(z["outer_val"])
            candidate_outer = np.mean(candidate_outer_parts, axis=0)
            candidate = fit_stack(np.column_stack([inner_six, candidate_inner]),
                                  np.column_stack([outer_six, candidate_outer]), y[outer_train])
            control_auc = roc_auc_score(y[outer_val], control)
            candidate_auc = roc_auc_score(y[outer_val], candidate)
            fold_rows[group].append({
                "outer_fold": outer_fold, "rows": len(outer_val),
                "control_member_auc": roc_auc_score(y[outer_val], control_outer),
                "candidate_member_auc": roc_auc_score(y[outer_val], candidate_outer),
                "control_stacked_auc": control_auc, "candidate_stacked_auc": candidate_auc,
                "delta": candidate_auc - control_auc,
            })
            values = pooled[group]
            for name, array in (("y", y[outer_val]), ("control", control), ("candidate", candidate),
                                ("control_member", control_outer), ("candidate_member", candidate_outer)):
                values[name].append(array)
            np.savez_compressed(RESULTS / f"outer{outer_fold}_{group}_stacked.npz", outer_index=outer_val,
                                stacked=candidate, member=candidate_outer)

    group_results = {}
    for group in args.groups:
        values = pooled[group]
        yy = np.concatenate(values["y"])
        control = np.concatenate(values["control"])
        candidate = np.concatenate(values["candidate"])
        control_member = np.concatenate(values["control_member"])
        candidate_member = np.concatenate(values["candidate_member"])
        control_auc = roc_auc_score(yy, control)
        candidate_auc = roc_auc_score(yy, candidate)
        delta = candidate_auc - control_auc
        if abs(control_auc - REFERENCE_CONTROL) > 1e-9:
            raise ValueError(f"Paired control changed: {control_auc} != {REFERENCE_CONTROL}")
        group_results[group] = {
            "rows": len(yy), "folds": fold_rows[group],
            "pooled": {
                "control_member_auc": roc_auc_score(yy, control_member),
                "candidate_member_auc": roc_auc_score(yy, candidate_member),
                "control_stacked_auc": control_auc,
                "candidate_stacked_auc": candidate_auc,
                "delta": delta,
            },
            "screening_gate": {
                "minimum_each_outer_delta": THRESHOLD,
                "minimum_pooled_delta": THRESHOLD,
                "outer_deltas": [row["delta"] for row in fold_rows[group]],
                "folds_above_threshold": sum(row["delta"] >= THRESHOLD for row in fold_rows[group]),
                "passed": bool(delta >= THRESHOLD and all(row["delta"] >= THRESHOLD for row in fold_rows[group])),
            },
        }
    result = {
        "method": "Paired single-TE-seed replacement; 36 category-conditional digit keys added to the 60 existing TE keys",
        "outer_folds": args.outer_folds, "groups": group_results,
        "control_reference_auc": REFERENCE_CONTROL,
        "selection_note": "Outer folds 0 and 1 are reused screening folds. This is a screening ablation, not independent confirmation or a production candidate.",
        "candidate_generated": False,
    }
    (RESULTS / "conditional_digit_screening.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
