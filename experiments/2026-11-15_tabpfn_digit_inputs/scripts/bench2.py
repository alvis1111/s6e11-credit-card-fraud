"""TabPFN ladder, corrected: 24 real features, batched prediction, memory-saving mode.

Two errors in the first attempt are fixed here:
  * the feature frame was built from a test-join that left 46 columns in the record although
    the model saw 24 -- the recorded count was wrong;
  * after the CUDA OOM the cleanup call itself raised, so no result file was written. Each
    rung now writes the JSON immediately and cleanup failures are swallowed.

Settings: n_estimators=1, fit_mode='fit_with_cache', memory_saving_mode=True,
ignore_pretraining_limits=True, prediction in 256-row chunks over a 2,000-row holdout.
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
RUNGS = [50_000, 100_000]
HOLDOUT = 2_000
CHUNK = 256
OUT = EXP / "results" / "throughput_ladder.json"


def flush(record: dict) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(record, indent=2), encoding="utf-8")


def safe_empty() -> None:
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass


def main() -> None:
    tr = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "train.csv")
    te = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "test.csv", usecols=CAT)
    y = tr["is_fraud"].to_numpy(np.int8)
    x = tr.drop(columns=["id", "is_fraud"]).copy()
    for c in CAT:
        codes, _ = pd.factorize(pd.concat([x[c], te[c]]))
        x[c] = codes[: len(x)].astype(np.int32)
    x = x.astype(np.float32)
    n_features = x.shape[1]

    rng = np.random.default_rng(0)
    order = rng.permutation(len(x))
    test_rows, pool = order[:HOLDOUT], order[HOLDOUT:]
    Xte, yte = x.iloc[test_rows].to_numpy(), y[test_rows]

    record = {"features": int(n_features), "holdout": HOLDOUT, "chunk": CHUNK,
              "settings": {"n_estimators": 1, "fit_mode": "fit_with_cache",
                           "memory_saving_mode": True, "ignore_pretraining_limits": True},
              "rungs": []}
    flush(record)
    print(f"features {n_features}", flush=True)

    for n in RUNGS:
        rec = {"context": n}
        try:
            rows = pool[:n]
            safe_empty()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            clf = TabPFNClassifier(device="cuda", n_estimators=1, ignore_pretraining_limits=True,
                                   fit_mode="fit_with_cache", memory_saving_mode=True)
            clf.fit(x.iloc[rows].to_numpy(), y[rows])
            t_fit = time.time() - t0
            preds, t_pred = [], 0.0
            for s in range(0, HOLDOUT, CHUNK):
                t1 = time.time()
                preds.append(clf.predict_proba(Xte[s:s + CHUNK])[:, 1])
                t_pred += time.time() - t1
            p = np.concatenate(preds)
            rec.update(status="ok", fit_seconds=round(t_fit, 1), predict_seconds=round(t_pred, 1),
                       per_chunk_seconds=round(t_pred / (HOLDOUT / CHUNK), 1),
                       peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                       auc=float(roc_auc_score(yte, p)))
            del clf, preds
        except Exception as exc:
            rec.update(status="failed", error=f"{type(exc).__name__}: {exc}"[:300])
            traceback.print_exc()
        finally:
            safe_empty()
        record["rungs"].append(rec)
        flush(record)
        print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
