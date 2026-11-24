"""Extract the frozen replica LM's internal representation for every competition train row.

Fixed False prefix, fixed schema order (arange(24)), pool = last non-padding field token,
768-d ln_f output. No labels are read: the model was trained only on the original 20k rows.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

EXP = Path(__file__).resolve().parents[1]
LM = EXP.parent / "2026-11-12_lm_member_v1" / "scripts"
os.environ.update({"NATURAL": "1", "TAG": "nat1", "BOS": "0", "LABEMB": "0", "MODEL": "gpt2"})
sys.path.insert(0, str(LM))

import lm_member as M  # noqa: E402

OUT = Path(os.environ.get("HIDDEN_OUT", EXP / "results" / "hidden"))
BS = int(os.environ.get("HIDDEN_BS", 64))
LIMIT = int(os.environ.get("HIDDEN_ROWS", 0))       # 0 = all train rows
CHUNK = int(os.environ.get("HIDDEN_CHUNK", 8192))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while c := f.read(1 << 22):
            h.update(c)
    return h.hexdigest()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    g = M.load_data()
    ntr, y = g["ntr"], g["y"]
    n = LIMIT or ntr
    R = M.Rows(g)
    m = M.replica(g, R, torch.as_tensor(np.maximum(y, 0), device=M.dev))
    m.eval()
    ck = M.CK.parent / f"replica_{M.FMT}.pt"
    pad = int(g["PAD"])
    perm = torch.arange(g["NC"], device=M.dev)      # fixed schema order
    H = np.zeros((n, 768), np.float16)
    done = 0
    t_train = time.time()
    for a in range(0, n, CHUNK):
        b = min(a + CHUNK, n)
        rows = np.arange(a, b)
        rows = rows[np.argsort(R.lens[rows], kind="stable")]
        for s in range(0, len(rows), BS):
            sub = rows[s:s + BS]
            idx = torch.as_tensor(sub, device=M.dev)
            nb = idx.numel()
            T = int(R.lens[sub].max())
            inp, _ = R.assemble(idx, torch.zeros(nb, dtype=torch.long, device=M.dev),
                                perm[None, :].repeat(nb, 1), T)
            with torch.no_grad():
                h = m.hidden(inp)
            last = (inp != pad).sum(1) - 1
            hv = h[torch.arange(nb, device=M.dev), last].float().cpu().numpy()
            H[sub] = hv.astype(np.float16)
            del h, inp
        done = b
        print(f"{done}/{n}  {(time.time()-t0)/60:.1f} min  "
              f"{done/max(time.time()-t_train,1e-9):.0f} rows/s", flush=True)
        if done % (CHUNK * 8) == 0:
            np.save(OUT / "hidden_train.partial.npy", H[:done])
    np.save(OUT / "hidden_train.npy", H)
    (OUT / "hidden_train.partial.npy").unlink(missing_ok=True)
    rec = {
        "checkpoint": str(ck), "checkpoint_sha256": sha256(ck),
        "rows": int(n), "dim": 768, "dtype": "float16",
        "prefix": "fixed False (labid[0]); target never read",
        "field_order": "arange(24) fixed (never permuted)",
        "pooling": "last non-padding field token of ln_f output",
        "device": M.dev,
        "seconds": round(time.time() - t0, 1),
        "finite": bool(np.isfinite(H[:n]).all()),
        "mean": float(H[:n].astype(np.float32).mean()),
        "sd": float(H[:n].astype(np.float32).std()),
    }
    (OUT / "extract_hidden.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(json.dumps(rec, indent=2))


if __name__ == "__main__":
    main()
