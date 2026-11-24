"""Ladder probe: does TabPFN's in-context batch size trip this laptop's power delivery?

Each step logs time, GPU peak memory and throughput and flushes immediately.
Run ../scripts/monitor_gpu.py alongside; if the box dies, the CSV tail is the evidence.
"""
import json, time
import numpy as np
import torch
from tabpfn import TabPFNClassifier

OUT = __import__("pathlib").Path(__file__).resolve().parents[1] / "runs" / "ladder.jsonl"
STEPS = [(50, 100), (2048, 1024), (2048, 8192), (2048, 32768)]
rng = np.random.default_rng(0)
D = 38


def data(n, pos_frac):
    X = rng.normal(size=(n, D)).astype(np.float32)
    X[:, 0] = X[:, 0] + 2.6 * (rng.random(n) < pos_frac)
    y = (X[:, 0] > 2.2).astype(int)
    return X, y


def log(rec):
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()
    print(json.dumps(rec), flush=True)


log({"event": "start", "torch": torch.__version__, "cuda": torch.cuda.get_device_name(0),
     "total_gb": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2)})
for nctx, nq in STEPS:
    Xc, yc = data(nctx, 64 / max(nctx, 1))
    Xq, _ = data(nq, 0.01)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    clf = TabPFNClassifier(device="cuda", n_estimators=8, ignore_pretraining_limits=True, random_state=42)
    clf.fit(Xc, yc)
    t_fit = time.time() - t
    t2 = time.time()
    p = clf.predict_proba(Xq)[:, 1]
    t_pred = time.time() - t2
    log({"event": "step", "nctx": nctx, "nq": nq, "pos": int(yc.sum()),
         "fit_s": round(t_fit, 2), "pred_s": round(t_pred, 2),
         "rows_per_s": round(nq / max(t_pred, 1e-9), 1),
         "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
         "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2),
         "finite": bool(np.isfinite(p).all())})
    del clf, Xc, yc, Xq, p
    torch.cuda.empty_cache()
log({"event": "done"})
