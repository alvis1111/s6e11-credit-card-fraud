"""Short RealMLP outer-fold screening with strictly fold-local preprocessing."""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import TargetEncoder

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENT / "vendor"))
sys.path.insert(0, str(EXPERIMENT / "scripts"))
from pytabkit import RealMLP_TD_Classifier
from features import feature_engineering

RUNS = EXPERIMENT / "runs"
RESULTS = EXPERIMENT / "results"
RUNS.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

PARAMS = {
    "val_metric_name": "1-auc_ovr",
    "use_early_stopping": True,
    "early_stopping_additive_patience": 10,
    "early_stopping_multiplicative_patience": 1,
    "lr": 0.075,
    "wd": 0.0236,
    "sq_mom": 0.988,
    "lr_sched": "flat_anneal",
    "first_layer_lr_factor": 0.25,
    "add_front_scale": False,
    "bias_init_mode": "neg-uniform-dynamic-2",
    "embedding_size": 6,
    "max_one_hot_cat_size": 18,
    "hidden_sizes": [512, 256, 128],
    "act": "silu",
    "p_drop": 0.05,
    "p_drop_sched": "expm4t",
    "plr_hidden_1": 16,
    "plr_hidden_2": 8,
    "plr_act_name": "gelu",
    "plr_lr_factor": 0.1151,
    "plr_sigma": 2.33,
    "ls_eps": 0.01,
    "ls_eps_sched": "sqrt_cos",
    "tfms": ["one_hot", "median_center", "robust_scale", "smooth_clip", "embedding", "l2_normalize"],
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outer-fold", type=int, required=True, choices=[0, 1])
    parser.add_argument("--n-ens", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    stem = f"realmlp_outer{args.outer_fold}"
    dest = RUNS / f"{stem}.npz"
    result_path = RESULTS / f"{stem}.json"
    if dest.exists() and result_path.exists():
        print(f"CACHED {stem}", flush=True)
        return

    seed = 42
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this screening budget")
    started = time.time()
    raw = pd.read_csv(ROOT / "data" / "train.csv")
    y = raw["is_fraud"].to_numpy(dtype=np.int64)
    x = raw.drop(columns=["id", "is_fraud"])
    for col in x.columns:
        if x[col].dtype == bool:
            x[col] = x[col].astype("int8")
        elif str(x[col].dtype) == "str":
            x[col] = x[col].astype(object)

    outer_train, outer_val = list(StratifiedKFold(5, shuffle=True, random_state=314159).split(x, y))[args.outer_fold]
    inner_train_pos, inner_val_pos = list(StratifiedKFold(4, shuffle=True, random_state=2026).split(
        x.iloc[outer_train], y[outer_train]
    ))[0]
    inner_train = outer_train[inner_train_pos]
    inner_val = outer_train[inner_val_pos]
    print(f"START {stem} fit={len(inner_train)} early_stop={len(inner_val)} outer={len(outer_val)}", flush=True)

    num_cols = x.select_dtypes(include=[np.number]).columns.tolist()
    state = {}
    x_fit, combo_names = feature_engineering(x.iloc[inner_train], fit=True, state=state, num_cols=num_cols)
    x_early, _ = feature_engineering(x.iloc[inner_val], fit=False, state=state, num_cols=num_cols)
    x_outer, _ = feature_engineering(x.iloc[outer_val], fit=False, state=state, num_cols=num_cols)
    encoder = TargetEncoder(target_type="binary", smooth="auto", cv=5, shuffle=True, random_state=seed)
    x_fit[[f"_{c}TE" for c in combo_names]] = encoder.fit_transform(x_fit[combo_names], y[inner_train])
    x_early[[f"_{c}TE" for c in combo_names]] = encoder.transform(x_early[combo_names])
    x_outer[[f"_{c}TE" for c in combo_names]] = encoder.transform(x_outer[combo_names])
    feature_count = x_fit.shape[1]
    print(f"FEATURES {feature_count}; combo_te={len(combo_names)}; preprocessing_fit_rows={len(inner_train)}", flush=True)

    params = dict(PARAMS)
    params.update(random_state=seed, n_ens=args.n_ens, n_epochs=args.epochs, batch_size=256,
                  verbosity=1, device="cuda")
    model = RealMLP_TD_Classifier(**params)
    model.fit(x_fit, y[inner_train], x_early, y[inner_val])
    early_pred = model.predict_proba(x_early)[:, 1]
    outer_pred = model.predict_proba(x_outer)[:, 1]
    assert np.isfinite(early_pred).all() and np.isfinite(outer_pred).all()
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, outer_index=outer_val, outer_val=outer_pred,
                        inner_index=inner_val, inner_val=early_pred)
    tmp.replace(dest)
    result = {
        "outer_fold": args.outer_fold, "fit_rows": len(inner_train),
        "early_stop_rows": len(inner_val), "outer_rows": len(outer_val),
        "outer_seed": 314159, "inner_seed": 2026, "model_seed": seed,
        "device": "cuda", "gpu": torch.cuda.get_device_name(0), "torch_version": torch.__version__,
        "pytabkit_version": "1.7.3", "n_ens": args.n_ens, "n_epochs": args.epochs,
        "batch_size": 256, "feature_count": feature_count, "combo_te_count": len(combo_names),
        "preprocessing": "All KBins, category maps and combo TE fitted only on the inner training partition",
        "early_stopping": "Inner validation only; outer labels unused",
        "inner_auc": roc_auc_score(y[inner_val], early_pred),
        "outer_auc": roc_auc_score(y[outer_val], outer_pred),
        "seconds": time.time() - started, "params": params,
    }
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("RESULT " + json.dumps({k: v for k, v in result.items() if k != "params"}), flush=True)
    del model, x_fit, x_early, x_outer
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
