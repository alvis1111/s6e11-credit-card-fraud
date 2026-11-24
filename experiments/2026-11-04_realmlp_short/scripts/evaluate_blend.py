"""Evaluate fixed RealMLP logit blends against the current best outer predictions."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = Path(__file__).resolve().parents[1]
RUNS = EXPERIMENT / "runs"
RESULTS = EXPERIMENT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)


def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outer-folds", type=int, nargs="+", default=[0, 1])
    args = parser.parse_args()
    y = pd.read_csv(ROOT / "data" / "train.csv", usecols=["is_fraud"])["is_fraud"].to_numpy(dtype=np.int8)
    gpt = np.load(ROOT / "experiments" / "2026-11-04_gpt2_public_blend" / "data" / "public" / "oof.npy")
    weights = (0.05, 0.10, 0.20)
    pooled = {w: {"y": [], "base": [], "blend": []} for w in weights}
    pooled.update({"model": {"y": [], "pred": []}})
    fold_results = []

    for fold in args.outer_folds:
        outer_train, outer_val = list(StratifiedKFold(5, shuffle=True, random_state=314159).split(np.zeros(len(y)), y))[fold]
        z = np.load(ROOT / "experiments" / "2026-11-03_digit_te_bag" / "results" / f"outer{fold}_digit_te_stacked.npz")
        assert np.array_equal(z["outer_index"], outer_val)
        te50 = expit(0.5 * logit(z["stacked"]) + 0.5 * logit(z["digit_te_bag"]))
        base = expit(0.8 * logit(te50) + 0.2 * gpt[outer_val])
        model_z = np.load(RUNS / f"realmlp_outer{fold}.npz")
        assert np.array_equal(model_z["outer_index"], outer_val)
        pred = model_z["outer_val"]
        row = {"outer_fold": fold, "base_auc": roc_auc_score(y[outer_val], base),
               "realmlp_auc": roc_auc_score(y[outer_val], pred), "weights": {}}
        pooled["model"]["y"].append(y[outer_val])
        pooled["model"]["pred"].append(pred)
        for weight in weights:
            blend = expit((1 - weight) * logit(base) + weight * logit(pred))
            score = roc_auc_score(y[outer_val], blend)
            base_score = row["base_auc"]
            row["weights"][str(weight)] = {"blend_auc": score, "delta": score - base_score}
            pooled[weight]["y"].append(y[outer_val])
            pooled[weight]["base"].append(base)
            pooled[weight]["blend"].append(blend)
        fold_results.append(row)

    weight_results = {}
    for weight in weights:
        yy = np.concatenate(pooled[weight]["y"])
        base = np.concatenate(pooled[weight]["base"])
        blend = np.concatenate(pooled[weight]["blend"])
        base_score = roc_auc_score(yy, base)
        score = roc_auc_score(yy, blend)
        delta = score - base_score
        weight_results[str(weight)] = {
            "base_auc": base_score, "blend_auc": score, "delta": delta,
            "positive_outer_folds": sum(row["weights"][str(weight)]["delta"] > 0 for row in fold_results),
            "passed": bool(delta >= 0.00005 and all(row["weights"][str(weight)]["delta"] > 0 for row in fold_results)),
        }
    result = {
        "method": "Short RealMLP; fixed 5/10/20% logit blends with current TE-logit50 + 20% public GPT-2 recipe",
        "outer_folds": args.outer_folds,
        "realmlp_pooled_auc": roc_auc_score(np.concatenate(pooled["model"]["y"]), np.concatenate(pooled["model"]["pred"])),
        "folds": fold_results, "weights": weight_results,
        "screening_gate": {"minimum_pooled_delta": 0.00005, "required_positive_outer_folds": len(args.outer_folds)},
        "validation_limit": "RealMLP preprocessing and early stopping exclude outer labels. The base still includes public GPT-2 OOF, so the combined result is exploratory rather than fully nested confirmation.",
        "candidate_generated": False,
    }
    (RESULTS / "blend_screening.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
