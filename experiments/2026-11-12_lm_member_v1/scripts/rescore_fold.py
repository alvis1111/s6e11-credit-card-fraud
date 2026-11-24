"""Rescore a finished fold from its checkpoint, without retraining.

Use case: the training loop saves a checkpoint at the end of every epoch and then goes
straight into scoring. If scoring is deferred (machine needed overnight, GPU wanted by
another job), stop the process after the last epoch and run this later: it rebuilds the
architecture, loads the checkpoint weights, and writes the same two arrays the training
script would have written — oof_<fold>.npy (K_OOF column orders) and test_<fold>.npy
(K_TEST orders per row).

usage: NATURAL=1 TAG=nat1 python rescore_fold.py --fold 1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_member as M  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--k-oof", type=int, default=10)
    ap.add_argument("--k-test", type=int, default=4)
    a = ap.parse_args()

    ck = M.CK / f"fold_{a.fold}.pt"
    if not ck.exists():
        raise SystemExit(f"missing checkpoint {ck}")

    g = M.load_data()
    R = M.Rows(g)
    nl, nh, d = M.DIMS[M.MODEL]
    m = M.LM(g["NTOK"], g["V"] + 1, g["T"], nl=nl, nh=nh, d=d).to(M.dev)
    state = torch.load(ck, map_location=M.dev, weights_only=True)
    m.load_state_dict(state["model"])
    m.eval()
    M.log(f"rescore fold {a.fold}: loaded {ck.name} (trained epoch {int(state['epoch']) + 1})")

    ntr, nte = g["ntr"], g["nte"]
    y = g["y"]
    folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(ntr), y[:ntr]))
    idx = folds[a.fold][1]

    oof_path = M.OUT / f"oof_{a.fold}.npy"
    test_path = M.OUT / f"test_{a.fold}.npy"
    n_oof, n_test = len(idx), nte

    def valid(path: Path, rows: int, orders: int) -> bool:
        if not path.exists():
            return False
        try:
            arr = np.load(path, mmap_mode="r")
            return arr.shape == (rows, orders, 2) and bool(np.isfinite(np.asarray(arr[:8])).all())
        except Exception:
            return False

    if valid(oof_path, n_oof, a.k_oof):
        print("oof already present and valid:", oof_path.name)
    else:
        ll = M.score(m, R, idx, a.k_oof, M.SEED + 100 + a.fold, bs=M.SCORE_BS)
        np.save(oof_path, ll)
        z = ll[:, :, 1].astype(np.float64) - ll[:, :, 0].astype(np.float64)
        print(f"fold {a.fold} OOF AUC {roc_auc_score(y[idx], z.mean(1)):.6f} -> {oof_path.name}")

    if valid(test_path, n_test, a.k_test):
        print("test already present and valid:", test_path.name)
    else:
        lt = M.score(m, R, np.arange(ntr, ntr + nte), a.k_test, M.SEED + 200 + a.fold, bs=M.SCORE_BS)
        np.save(test_path, lt)
        print(f"test scored -> {test_path.name} {lt.shape}")


if __name__ == "__main__":
    main()
