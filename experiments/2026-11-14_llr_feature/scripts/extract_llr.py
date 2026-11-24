"""Extract the original-data LM likelihood ratio for every train and test row.

The probe (llr_probe.py) found AUC 0.9268 on a 20k sample from a checkpoint trained only
on the 20k original rows, at 268 rows/s. This script pays for the full pass and writes one
column per split, so the feature can be evaluated against the raw-feature tree and against
Part 12 without re-running inference.

K = 2 random field orders per row (Bayes over orders), the same setting as the probe.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

EXP = Path(__file__).resolve().parents[1]
LM_SCRIPTS = EXP.parent / "2026-11-12_lm_member_v1" / "scripts"
os.environ.update({"NATURAL": "1", "TAG": "nat1", "BOS": "0", "LABEMB": "0", "MODEL": "gpt2"})
sys.path.insert(0, str(LM_SCRIPTS))

import lm_member as M  # noqa: E402

K = int(os.environ.get("K_ORDERS", 2))
SEED = 20261114
CHUNK = 100_000


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    (EXP / "results").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    g = M.load_data()
    ntr, nte = g["ntr"], g["nte"]
    y = g["y"]
    ck = M.CK.parent / f"replica_{M.FMT}.pt"
    assert ck.exists()
    ck_sha = sha256(ck)
    print(f"checkpoint sha256 {ck_sha[:16]} ({ck.stat().st_size / 2**20:.0f} MB)")

    R = M.Rows(g)
    ydev = M.torch.as_tensor(np.maximum(y, 0), device=M.dev)
    m = M.replica(g, R, ydev)
    m.eval()
    prior = float(y[:ntr].mean())

    def extract(start: int, stop: int, seed: int) -> np.ndarray:
        out = np.zeros(stop - start, dtype=np.float64)
        for a in range(start, stop, CHUNK):
            b = min(a + CHUNK, stop)
            rows = np.arange(a, b)
            ll = M.score(m, R, rows, K, seed, bs=M.SCORE_BS)
            out[a - start:b - start] = M.bayes(ll, prior)
            del ll
            print(f"  rows {a}-{b} done, {(time.time() - t0) / 60:.1f} min", flush=True)
        return out

    z_tr = extract(0, ntr, SEED)
    z_te = extract(ntr, ntr + nte, SEED + 1)
    np.savez_compressed(EXP / "results" / "llr_feature.npz", train=z_tr.astype(np.float32),
                        test=z_te.astype(np.float32), prior=prior, k=K, seed=SEED, checkpoint_sha256=ck_sha)
    rec = {"checkpoint": str(ck), "checkpoint_sha256": ck_sha, "k_orders": K, "seed": SEED,
           "prior": prior, "train_rows": int(ntr), "test_rows": int(nte),
           "auc_train_llr": float(roc_auc_score(y[:ntr], z_tr)),
           "llr_sd_train": float(z_tr.std()), "llr_sd_test": float(z_te.std()),
           "seconds": round(time.time() - t0, 1)}
    (EXP / "results" / "extract_llr.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(json.dumps(rec, indent=2))


if __name__ == "__main__":
    main()
