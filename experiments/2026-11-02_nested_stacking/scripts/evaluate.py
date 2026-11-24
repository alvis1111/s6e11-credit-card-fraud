"""Evaluate one completed outer fold of the frozen six-feature stacking pipeline."""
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
SEEDS = (42, 2026, 777)
FEATURE_NAMES = ["old_high", "old_ebm", "second_high", "second_ebm", "third_high", "third_ebm"]


def logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outer-fold", type=int, required=True, choices=range(5))
    args = parser.parse_args()
    y = pd.read_csv(ROOT / "data" / "train.csv", usecols=["is_fraud"])["is_fraud"].to_numpy(dtype=np.int8)
    outer_train, outer_val = list(
        StratifiedKFold(5, shuffle=True, random_state=314159).split(np.zeros(len(y)), y)
    )[args.outer_fold]
    position = np.full(len(y), -1, dtype=np.int64)
    position[outer_train] = np.arange(len(outer_train))
    inner_features = np.zeros((len(outer_train), 6))
    outer_features = np.zeros((len(outer_val), 6))
    model_seconds = 0.0
    model_count = 0

    for repeat_number, seed in enumerate(SEEDS):
        inner_high_parts = {}
        inner_ebm_parts = {}
        outer_xgb, outer_lgb, outer_ebm = [], [], []
        variants = ["xgb", "lgb", "ebm_native"] if seed == 42 else [
            "xgb", "lgb", "ebm_bag0", "ebm_bag1", "ebm_bag2", "ebm_bag3"
        ]
        for inner_fold in range(4):
            fold_predictions = {}
            for variant in variants:
                stem = RUNS / f"outer{args.outer_fold}_repeat{seed}_inner{inner_fold}_{variant}"
                z = np.load(stem.with_suffix(".npz"))
                meta = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
                assert meta["outer_fold"] == args.outer_fold and meta["repeat_seed"] == seed
                assert meta["inner_fold"] == inner_fold and meta["inner_folds"] == 4
                assert np.array_equal(z["outer_index"], outer_val)
                pos = position[z["inner_index"]]
                assert np.all(pos >= 0)
                fold_predictions[variant] = (pos, z["inner_val"], z["outer_val"])
                model_seconds += meta["seconds"]
                model_count += 1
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

        high_col, ebm_col = 2 * repeat_number, 2 * repeat_number + 1
        for inner_fold in range(4):
            pos, high_pred = inner_high_parts[inner_fold]
            ebm_pos, ebm_pred = inner_ebm_parts[inner_fold]
            assert np.array_equal(pos, ebm_pos)
            inner_features[pos, high_col] = high_pred
            inner_features[pos, ebm_col] = ebm_pred
        outer_features[:, high_col] = 0.5 * np.mean(outer_xgb, axis=0) + 0.5 * np.mean(outer_lgb, axis=0)
        outer_features[:, ebm_col] = np.mean(outer_ebm, axis=0)

    assert model_count == 60
    assert np.isfinite(inner_features).all() and np.isfinite(outer_features).all()
    assert (inner_features > 0).all() and (outer_features > 0).all()
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1e-5, solver="lbfgs", max_iter=500, tol=1e-7),
    )
    model.fit(logit(inner_features), y[outer_train])
    stacked = model.predict_proba(logit(outer_features))[:, 1]
    repeat40_inner = np.column_stack([
        0.6 * inner_features[:, 2 * r] + 0.4 * inner_features[:, 2 * r + 1] for r in range(3)
    ])
    repeat40_outer = np.column_stack([
        0.6 * outer_features[:, 2 * r] + 0.4 * outer_features[:, 2 * r + 1] for r in range(3)
    ])
    two_repeat = repeat40_outer[:, :2].mean(axis=1)
    three_repeat = repeat40_outer.mean(axis=1)
    y_val = y[outer_val]
    stacked_auc = roc_auc_score(y_val, stacked)
    two_auc = roc_auc_score(y_val, two_repeat)
    three_auc = roc_auc_score(y_val, three_repeat)
    metrics = {
        "outer_fold": args.outer_fold,
        "outer_seed": 314159,
        "inner_folds": 4,
        "repeat_seeds": list(SEEDS),
        "feature_names": FEATURE_NAMES,
        "meta_C": 1e-5,
        "model_count": model_count,
        "training_seconds_sum": model_seconds,
        "outer_rows": len(outer_val),
        "inner_oof_auc": {
            "two_repeat": roc_auc_score(y[outer_train], repeat40_inner[:, :2].mean(axis=1)),
            "three_repeat": roc_auc_score(y[outer_train], repeat40_inner.mean(axis=1)),
        },
        "outer_auc": {
            "stacked": stacked_auc,
            "two_repeat": two_auc,
            "three_repeat": three_auc,
        },
        "delta": {
            "stacked_minus_two_repeat": stacked_auc - two_auc,
            "stacked_minus_three_repeat": stacked_auc - three_auc,
        },
        "selected_for_remaining_folds": (stacked_auc > two_auc and stacked_auc > three_auc) if args.outer_fold == 0 else None,
        "validation": "Fully nested for the frozen pipeline: inner base OOF trains the meta model; outer predictions are inner-fold ensembles; no outer labels are used for base training, early stopping, meta fitting, or configuration selection.",
        "scope_limit": "One outer fold is an expansion decision, not a five-fold nested generalization estimate.",
    }
    np.savez_compressed(
        RESULTS / f"outer{args.outer_fold}_predictions.npz",
        outer_index=outer_val, stacked=stacked, two_repeat=two_repeat,
        three_repeat=three_repeat, outer_features=outer_features,
    )
    (RESULTS / f"outer{args.outer_fold}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("RESULT " + json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
