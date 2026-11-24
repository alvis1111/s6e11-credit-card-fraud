"""Controlled GPU TabM fold-0 review: same architecture/features, only lr=0.0005."""
import argparse
import json
import math
import random
import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import QuantileTransformer

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = Path(__file__).resolve().parents[1]
sys.path.append(str(EXPERIMENT / "vendor"))
import rtdl_num_embeddings
import tabm

RUNS = EXPERIMENT / "runs"
RESULTS = EXPERIMENT / "results"
RUNS.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)
CAT = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]


def auc(y, pred):
    return float(roc_auc_score(y, pred))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs-per-run", type=int, default=5)
    parser.add_argument("--max-epochs", type=int, default=160)
    parser.add_argument("--patience", type=int, default=24)
    args = parser.parse_args()
    result_path = RESULTS / "fold0_result.json"
    if result_path.exists():
        print("CACHED completed fold0", flush=True)
        return
    random.seed(0)
    np.random.seed(1)
    torch.manual_seed(2)
    torch.set_num_threads(8)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("This controlled review requires the verified CUDA environment")
    raw = pd.read_csv(ROOT / "data" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv")
    y = raw["is_fraud"].to_numpy(dtype=np.int64)
    x = raw.drop(columns=["id", "is_fraud"])
    xt = test.drop(columns="id")
    base = np.load(ROOT / "experiments" / "2026-11-02_repeated_cv" / "runs" / "xgb_fold0.npz")
    val_idx = base["index"]
    train_idx = np.setdiff1d(np.arange(len(y)), val_idx)
    cat_cardinalities = []
    for col in CAT:
        codes, unique = pd.factorize(pd.concat([x[col], xt[col]]))
        x[col] = codes[:len(x)]
        xt[col] = codes[len(x):]
        cat_cardinalities.append(len(unique))
    num_cols = [c for c in x.columns if c not in CAT]
    x_num = x[num_cols].to_numpy(dtype=np.float32)
    xt_num = xt[num_cols].to_numpy(dtype=np.float32)
    noise = np.random.default_rng(0).normal(0, 1e-5, x_num[train_idx].shape).astype(np.float32)
    preprocessing = QuantileTransformer(
        n_quantiles=max(min(len(train_idx) // 30, 1000), 10),
        output_distribution="normal", subsample=10**9,
    ).fit(x_num[train_idx] + noise)
    x_num = preprocessing.transform(x_num).astype(np.float32)
    xt_num = preprocessing.transform(xt_num).astype(np.float32)
    tensors = {
        "train_num": torch.from_numpy(x_num[train_idx]).to(device),
        "val_num": torch.from_numpy(x_num[val_idx]).to(device),
        "test_num": torch.from_numpy(xt_num).to(device),
        "train_cat": torch.from_numpy(x[CAT].to_numpy(dtype=np.int64)[train_idx]).to(device),
        "val_cat": torch.from_numpy(x[CAT].to_numpy(dtype=np.int64)[val_idx]).to(device),
        "test_cat": torch.from_numpy(xt[CAT].to_numpy(dtype=np.int64)).to(device),
        "train_y": torch.from_numpy(y[train_idx]).to(device),
    }
    bins = rtdl_num_embeddings.compute_bins(tensors["train_num"], n_bins=48)
    num_embeddings = rtdl_num_embeddings.PiecewiseLinearEmbeddings(
        bins, d_embedding=16, activation=False, version="B",
    )
    model = tabm.TabM.make(
        n_num_features=len(num_cols), cat_cardinalities=cat_cardinalities,
        d_out=2, num_embeddings=num_embeddings, arch_type="tabm",
        k=16, n_blocks=2, d_block=256, dropout=0.1,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=3e-4)
    checkpoint_path = RUNS / "fold0_checkpoint.pt"
    best_path = RUNS / "fold0_best.pt"
    history_path = RESULTS / "fold0_history.json"
    start_epoch = 0
    best_auc = -math.inf
    best_epoch = -1
    remaining_patience = args.patience
    history = []
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = checkpoint["epoch"] + 1
        best_auc = checkpoint["best_auc"]
        best_epoch = checkpoint["best_epoch"]
        remaining_patience = checkpoint["remaining_patience"]
        history = checkpoint["history"]
        torch.set_rng_state(checkpoint["torch_rng"].cpu())
        if checkpoint.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all([state.cpu() for state in checkpoint["cuda_rng"]])
        np.random.set_state(checkpoint["numpy_rng"])
        random.setstate(checkpoint["python_rng"])
        print(f"RESUME epoch={start_epoch} best_epoch={best_epoch} best_auc={best_auc:.9f}", flush=True)
    baseline_oof = np.load(ROOT / "experiments" / "2026-11-02_regularized_stacking" / "results" / "predictions.npz")["oof"]
    baseline = baseline_oof[val_idx]
    y_val = y[val_idx]
    baseline_auc = auc(y_val, baseline)

    @torch.inference_mode()
    def predict(num, cat, batch_size=8192):
        model.eval()
        outputs = []
        for idx in torch.arange(len(num), device=device).split(batch_size):
            logits = model(num[idx], cat[idx]).float()
            outputs.append(torch.softmax(logits, dim=-1)[..., 1].mean(dim=1).cpu())
        return torch.cat(outputs).numpy()

    def save_checkpoint(epoch):
        state = {
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "epoch": epoch, "best_auc": best_auc, "best_epoch": best_epoch,
            "remaining_patience": remaining_patience, "history": history,
            "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
            "numpy_rng": np.random.get_state(), "python_rng": random.getstate(),
        }
        torch.save(state, checkpoint_path)
        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    print(f"DEVICE {device} {torch.cuda.get_device_name(0)}; baseline_auc={baseline_auc:.9f}; start_epoch={start_epoch}", flush=True)
    for epoch in range(start_epoch, min(start_epoch + args.epochs_per_run, args.max_epochs)):
        started = time.time()
        model.train()
        batches = torch.randperm(len(train_idx), device=device).split(1024)
        for batch_idx in batches:
            optimizer.zero_grad()
            logits = model(tensors["train_num"][batch_idx], tensors["train_cat"][batch_idx]).float()
            loss = F.cross_entropy(
                logits.flatten(0, 1),
                tensors["train_y"][batch_idx].repeat_interleave(model.backbone.k),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        val_pred = predict(tensors["val_num"], tensors["val_cat"])
        tabm_auc = auc(y_val, val_pred)
        row = {
            "epoch": epoch, "seconds": time.time() - started,
            "loss": float(loss.item()), "tabm_auc": tabm_auc,
            "baseline_auc": baseline_auc,
            "blend10_auc": auc(y_val, 0.9 * baseline + 0.1 * val_pred),
            "blend20_auc": auc(y_val, 0.8 * baseline + 0.2 * val_pred),
        }
        history.append(row)
        improved = tabm_auc > best_auc
        if improved:
            best_auc = tabm_auc
            best_epoch = epoch
            remaining_patience = args.patience
            torch.save({"model": deepcopy(model.state_dict()), "epoch": epoch, "tabm_auc": best_auc}, best_path)
        else:
            remaining_patience -= 1
        save_checkpoint(epoch)
        print("EPOCH " + json.dumps({**row, "improved": improved, "remaining_patience": remaining_patience}), flush=True)
        if remaining_patience < 0:
            break
    last_epoch = history[-1]["epoch"]
    finished = remaining_patience < 0 or last_epoch + 1 >= args.max_epochs
    if finished:
        best = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(best["model"])
        val_pred = predict(tensors["val_num"], tensors["val_cat"])
        test_pred = predict(tensors["test_num"], tensors["test_cat"])
        blend10 = 0.9 * baseline + 0.1 * val_pred
        blend20 = 0.8 * baseline + 0.2 * val_pred
        blend10_auc = auc(y_val, blend10)
        blend20_auc = auc(y_val, blend20)
        result = {
            "fold": 0, "cv_seed": 2026, "device": str(device),
            "gpu": torch.cuda.get_device_name(0), "torch_version": torch.__version__,
            "learning_rate": 5e-4, "best_epoch": best_epoch, "epochs_run": len(history),
            "tabm_auc": auc(y_val, val_pred), "baseline_auc": baseline_auc,
            "blend10_auc": blend10_auc, "blend20_auc": blend20_auc,
            "blend10_delta": blend10_auc - baseline_auc,
            "blend20_delta": blend20_auc - baseline_auc,
            "model": {"arch_type": "tabm", "k": 16, "n_blocks": 2, "d_block": 256, "dropout": 0.1},
            "embeddings": {"type": "PiecewiseLinearEmbeddings", "version": "B", "n_bins": 48, "d_embedding": 16},
            "second_fold_threshold": 0.00005,
            "selected_for_second_fold": max(blend10_auc, blend20_auc) - baseline_auc >= 0.00005,
            "validation_limit": "One-fold exploratory comparison against precomputed stacking OOF, not fully nested validation",
        }
        np.savez_compressed(RUNS / "tabm_fold0.npz", index=val_idx, val=val_pred, pred=test_pred)
        result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print("RESULT " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
