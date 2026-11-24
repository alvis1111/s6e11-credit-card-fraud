"""Build the Kaggle-side input bundle for the amount-rarity screen (2026-11-19).

Outputs a directory to be uploaded as a private Kaggle dataset:
  primary_oof.npy  699,960 float32, logit of the primary pick (K1 + 0.15*(L(v5)-L(v28)))
  folds.npy        699,960 int8, the seed-42 fold id of every row
  manifest.json    SHA-256, sizes, and the AUC the vector must reproduce
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
OUT = EXP / "data" / "kernel_input"
K1 = ROOT / "experiments" / "2026-11-17_cv_replay_audit" / "results" / "K1_O.npy"
V5 = ROOT / "experiments" / "2026-11-18_realmlp_v5_v28_transfer" / "data" / "v5" / "oof_preds.csv"
V28 = ROOT / "experiments" / "2026-11-18_realmlp_v5_v28_transfer" / "data" / "v28" / "oof_preds.csv"


def L(v):
    v = np.asarray(v, dtype=np.float64).ravel()
    return logit(np.clip((rankdata(v) - 0.5) / len(v), 1e-7, 1 - 1e-7))


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    y = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "train.csv", usecols=["id", "is_fraud"])
    ids = y.id.to_numpy()
    yv = y.is_fraud.to_numpy()
    assert np.array_equal(ids, np.arange(len(ids))), "train ids are not 0..n-1"
    k1 = np.load(K1).astype(np.float64)
    v5 = pd.read_csv(V5).set_index("id").loc[ids].iloc[:, -1].to_numpy(np.float64)
    v28 = pd.read_csv(V28).set_index("id").loc[ids].iloc[:, -1].to_numpy(np.float64)
    score = L(k1) + 0.15 * (L(v5) - L(v28))
    auc = float(roc_auc_score(yv, score))
    assert abs(auc - 0.9527175532) < 5e-10, auc

    folds = np.empty(len(yv), dtype=np.int8)
    for f, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(yv)), yv)):
        folds[va] = f

    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "primary_oof.npy", score.astype(np.float32))
    np.save(OUT / "folds.npy", folds)
    meta = {
        "rows": int(len(score)), "primary_auc": auc,
        "recipe": "L(K1) + 0.15*(L(v5) - L(v28)); folds = StratifiedKFold(5, shuffle=True, random_state=42)",
        "files": {p.name: {"bytes": p.stat().st_size, "sha256": sha(p)} for p in (OUT / "primary_oof.npy", OUT / "folds.npy")},
    }
    (OUT / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
