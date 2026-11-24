"""Train EBM pilots and test small blends with the high-bin dual model."""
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
HIGH_BIN = np.load(EXPERIMENT / "results" / "high_bin_predictions.npz")

parser = argparse.ArgumentParser()
parser.add_argument("--interactions", type=int, nargs="+", required=True)
parser.add_argument("--folds", type=int, nargs="+", required=True)
args = parser.parse_args()

raw = pd.read_csv(ROOT / "data" / "train.csv")
test = pd.read_csv(ROOT / "data" / "test.csv")
y = raw["is_fraud"].to_numpy(dtype=np.int8)
x = raw.drop(columns=["id", "is_fraud"])
xt = test.drop(columns="id")
splits = list(StratifiedKFold(5, shuffle=True, random_state=42).split(x, y))
baseline_oof = HIGH_BIN["high_bin_both_oof"]

for fold in args.folds:
    train_idx, val_idx = splits[fold]
    baseline_val = baseline_oof[val_idx]
    print(f"fold={fold} high_bin_baseline={roc_auc_score(y[val_idx], baseline_val):.9f}", flush=True)
    for interactions in args.interactions:
        name = f"ebm_i{interactions}"
        dest = OUT / f"{name}_fold{fold}.npz"
        if dest.exists():
            print(f"CACHED {name} fold={fold}", flush=True)
            continue
        started = time.time()
        print(f"START {name} fold={fold}", flush=True)
        model = ExplainableBoostingClassifier(
            interactions=interactions,
            max_bins=1024,
            max_interaction_bins=64,
            outer_bags=2,
            learning_rate=0.02,
            max_rounds=2500,
            early_stopping_rounds=50,
            min_samples_leaf=20,
            reg_lambda=1.0,
            n_jobs=8,
            random_state=42,
        )
        model.fit(x.iloc[train_idx], y[train_idx])
        val_pred = model.predict_proba(x.iloc[val_idx])[:, 1]
        test_pred = model.predict_proba(xt)[:, 1]
        result = {
            "variant": name,
            "fold": fold,
            "seconds": time.time() - started,
            "auc": roc_auc_score(y[val_idx], val_pred),
            "baseline_auc": roc_auc_score(y[val_idx], baseline_val),
            "blend_auc": {
                str(weight): roc_auc_score(y[val_idx], (1 - weight) * baseline_val + weight * val_pred)
                for weight in (0.05, 0.10, 0.20, 0.30)
            },
            "term_names": list(model.term_names_),
            "params": {
                "interactions": interactions, "max_bins": 1024, "max_interaction_bins": 64,
                "outer_bags": 2, "learning_rate": 0.02, "max_rounds": 2500,
                "early_stopping_rounds": 50, "min_samples_leaf": 20,
                "reg_lambda": 1.0, "random_state": 42,
            },
        }
        np.savez_compressed(dest, index=val_idx, val=val_pred, pred=test_pred)
        dest.with_suffix(".json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        joblib.dump(model, dest.with_suffix(".joblib"), compress=3)
        print("RESULT " + json.dumps({k: v for k, v in result.items() if k not in ("params", "term_names")}), flush=True)
        del model
