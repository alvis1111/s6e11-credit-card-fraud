"""TabPFN throughput / memory ladder on this laptop GPU (8 GB).

Purpose: can TabPFN hold a 100k-row context here? The plan wants a fixed 100k context
before any C0/C1/C2 input comparison, so the ladder is measured first: 10k, 50k, 100k.

Fixed settings: one estimator (single forward pass, no ensembling), ignore_pretraining_limits
so the context limit does not silently truncate, bf16 inference, 5,000 held-out rows.

Records seconds, peak VRAM and AUC per rung; a rung that raises is reported as OOM rather
than retried with a smaller context.
"""

from __future__ import annotations

import json
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from tabpfn import TabPFNClassifier

EXP = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[3]
CAT = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
RUNGS = [10_000, 50_000, 100_000]
HOLDOUT = 5_000


def main() -> None:
    (EXP / "results").mkdir(parents=True, exist_ok=True)
    tr = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "train.csv")
    te = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "test.csv", usecols=CAT)
    y = tr["is_fraud"].to_numpy(np.int8)
    x = tr.drop(columns=["id", "is_fraud"]).copy()
    for c in CAT:
        codes, _ = pd.factorize(pd.concat([x[c], te[c]]))
        x[c] = codes[: len(x)].astype(np.int32)
    x = x.astype(np.float32)

    rng = np.random.default_rng(0)
    order = rng.permutation(len(x))
    test_rows, pool = order[:HOLDOUT], order[HOLDOUT:]
    Xte, yte = x.iloc[test_rows].to_numpy(), y[test_rows]

    out = {"features": int(x.shape[1]), "holdout": HOLDOUT, "rungs": []}
    for n in RUNGS:
        rec = {"context": n}
        try:
            rows = pool[:n]
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            clf = TabPFNClassifier(device="cuda", n_estimators=1, ignore_pretraining_limits=True)
            clf.fit(x.iloc[rows].to_numpy(), y[rows])
            p = clf.predict_proba(Xte)[:, 1]
            rec.update(seconds=round(time.time() - t0, 1),
                       peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                       auc=float(roc_auc_score(yte, p)), status="ok")
            del clf
        except Exception as exc:                     # OOM or a context-limit refusal
            rec.update(status="failed", error=f"{type(exc).__name__}: {exc}"[:300])
            traceback.print_exc()
        finally:
            torch.cuda.empty_cache()
        out["rungs"].append(rec)
        print(json.dumps(rec), flush=True)

    (EXP / "results" / "throughput_ladder.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
