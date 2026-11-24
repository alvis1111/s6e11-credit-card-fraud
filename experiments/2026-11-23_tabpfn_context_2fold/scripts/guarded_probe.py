"""Guarded TabPFN probe: cap the process at 72% of VRAM so an oversize batch raises
CUDA OOM instead of spilling into WDDM shared memory (the path that took the box down).

Usage: python guarded_probe.py <n_ctx> <n_query>
"""
import json, sys, time
import numpy as np
import torch

FRACTION = 0.72
torch.cuda.set_per_process_memory_fraction(FRACTION, 0)
from tabpfn import TabPFNClassifier

OUT = __import__("pathlib").Path(__file__).resolve().parents[1] / "runs" / "guarded.jsonl"
nctx, nq = int(sys.argv[1]), int(sys.argv[2])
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


Xc, yc = data(nctx, 64 / max(nctx, 1))
Xq, _ = data(nq, 0.01)
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()
rec = {"event": "start", "nctx": nctx, "nq": nq, "pos": int(yc.sum()), "cap_gb": round(7.93 * FRACTION, 2)}
log(rec)
t = time.time()
try:
    clf = TabPFNClassifier(device="cuda", n_estimators=1, fit_mode="low_memory",
                           memory_saving_mode=True, inference_precision="autocast", kv_cache_precision="int8",
                           ignore_pretraining_limits=True, random_state=42, show_progress_bar=False)
    clf.fit(Xc, yc)
    t_fit = time.time() - t
    t2 = time.time()
    p = clf.predict_proba(Xq)[:, 1]
    log({"event": "ok", "nctx": nctx, "nq": nq, "fit_s": round(t_fit, 2),
         "pred_s": round(time.time() - t2, 2), "rows_per_s": round(nq / max(time.time() - t2, 1e-9), 1),
         "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
         "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2),
         "finite": bool(np.isfinite(p).all())})
except torch.cuda.OutOfMemoryError as e:
    log({"event": "oom", "nctx": nctx, "nq": nq, "seconds": round(time.time() - t, 1),
         "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2),
         "msg": str(e).replace(chr(10), " ")[:220]})
