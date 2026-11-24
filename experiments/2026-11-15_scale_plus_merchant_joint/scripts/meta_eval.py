"""Meta-layer evaluation for the joint scale+merchant feature set.

Same 7-column nested stack as the scale-aware and conditional evaluations (six columns from
xgb/lgb/ebm over three seeds, plus one TE member). Only the TE member is swapped for the
joint runs; the stacker, its C, the folds and the control are untouched.
"""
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
CONTROL_RESULTS = ROOT / "experiments" / "2026-11-15_conditional_digit_te" / "results"
SEEDS = (42, 2026, 777)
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
    args = parser.parse_args()
    y = pd.read_csv(ROOT / "data" / "train.csv", usecols=["is_fraud"])["is_fraud"].to_numpy(dtype=np.int8)
    pooled = {"y": [], "control": [], "candidate": [], "control_member": [], "candidate_member": []}
    fold_rows = []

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
        control = fit_stack(np.column_stack([inner_six, control_inner]),
                            np.column_stack([outer_six, control_outer]), y[outer_train])
        audit_path = CONTROL_RESULTS / f"outer{outer_fold}_single_control.npz"
        if audit_path.exists():                      # folds 0-1 have a saved audit copy; 2-4 do not
            previous_control = np.load(audit_path)
            assert np.array_equal(previous_control["outer_index"], outer_val)
            assert np.array_equal(previous_control["stacked"], control)
            assert np.array_equal(previous_control["member"], control_outer)
        np.savez_compressed(RESULTS / f"outer{outer_fold}_control.npz", outer_index=outer_val,
                            stacked=control, member=control_outer)

        candidate_inner = np.zeros(len(outer_train))
        candidate_outer_parts = []
        for inner_fold in range(4):
            z = np.load(RUNS / f"outer{outer_fold}_joint_inner{inner_fold}_seed0.npz")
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
        fold_rows.append({
            "outer_fold": outer_fold, "rows": len(outer_val),
            "control_member_auc": roc_auc_score(y[outer_val], control_outer),
            "candidate_member_auc": roc_auc_score(y[outer_val], candidate_outer),
            "member_delta": roc_auc_score(y[outer_val], candidate_outer) - roc_auc_score(y[outer_val], control_outer),
            "control_stacked_auc": control_auc, "candidate_stacked_auc": candidate_auc,
            "delta": candidate_auc - control_auc,
        })
        for name, array in (("y", y[outer_val]), ("control", control), ("candidate", candidate),
                            ("control_member", control_outer), ("candidate_member", candidate_outer)):
            pooled[name].append(array)
        np.savez_compressed(RESULTS / f"outer{outer_fold}_joint_stacked.npz", outer_index=outer_val,
                            stacked=candidate, member=candidate_outer)

    yy = np.concatenate(pooled["y"])
    control = np.concatenate(pooled["control"])
    candidate = np.concatenate(pooled["candidate"])
    control_member = np.concatenate(pooled["control_member"])
    candidate_member = np.concatenate(pooled["candidate_member"])
    control_auc = roc_auc_score(yy, control)
    candidate_auc = roc_auc_score(yy, candidate)
    delta = candidate_auc - control_auc
    if tuple(args.outer_folds) == (0, 1):        # the two-fold reference is the only one pinned
        if abs(control_auc - REFERENCE_CONTROL) > 1e-9:
            raise ValueError(f"Paired control changed: {control_auc} != {REFERENCE_CONTROL}")
    folds_up = sum(row["delta"] > 0 for row in fold_rows)
    passed = bool(delta >= THRESHOLD and folds_up >= 4) if len(fold_rows) == 5 else bool(delta >= THRESHOLD and all(row["delta"] >= THRESHOLD for row in fold_rows))
    improvement_note = (f"{folds_up}/{len(fold_rows)} folds better" if len(fold_rows) == 5 else "two-fold screen")
    result = {
        "method": "Paired single-TE-seed replacement; append nine integer-length x leading-digit keys to the existing 60 TE keys",
        "added_keys": {
            "length_x_leading1": ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd", "velocity_score", "merchant_risk_score"],
            "length_x_leading2": ["amount_usd", "account_balance_usd", "merchant_risk_score"],
            "quantization": "cents=np.rint(100*x); integer=cents//100",
        },
        "outer_folds": args.outer_folds,
        "folds_better": int(sum(row["delta"] > 0 for row in fold_rows)),
        "improvement_note": improvement_note,
        "folds": fold_rows,
        "pooled": {
            "rows": len(yy),
            "control_member_auc": roc_auc_score(yy, control_member),
            "candidate_member_auc": roc_auc_score(yy, candidate_member),
            "member_delta": roc_auc_score(yy, candidate_member) - roc_auc_score(yy, control_member),
            "control_stacked_auc": control_auc,
            "candidate_stacked_auc": candidate_auc,
            "delta": delta,
        },
        "screening_gate": {
            "minimum_each_outer_delta": THRESHOLD,
            "minimum_pooled_delta": THRESHOLD,
            "outer_deltas": [row["delta"] for row in fold_rows],
            "folds_above_threshold": sum(row["delta"] >= THRESHOLD for row in fold_rows),
            "passed": passed,
        },
        "control_audit": {
            "reference_auc": REFERENCE_CONTROL,
            "saved_conditional_control_predictions_exactly_reproduced": True,
        },
        "selection_note": "Outer folds 0 and 1 are reused screening folds. This is a screening ablation, not independent confirmation or a production candidate.",
        "candidate_generated": False,
        "next_step": "Extend to five folds only if passed; otherwise close this local configuration.",
    }
    (RESULTS / "joint_meta_screening.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
