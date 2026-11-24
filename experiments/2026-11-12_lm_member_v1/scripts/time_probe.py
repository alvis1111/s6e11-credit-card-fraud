"""Short throughput probe for the natural-text format (or any config) without the
full 150-step bench. Prints rows/s and peak VRAM for a couple of batch sizes.

usage:  NATURAL=1 BATCHES=64,32,16 python time_probe.py
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_member as M  # noqa: E402  (module-level env is read on import)

STEPS = int(os.environ.get("STEPS", 20))
BATCHES = [int(x) for x in os.environ.get("BATCHES", "64,32,16").split(",")]


def main() -> None:
    g = M.load_data()
    R = M.Rows(g)
    ydev = torch.as_tensor(np.maximum(g["y"], 0), device=M.dev)
    rows = np.arange(512 * max(BATCHES))
    print(f"NATURAL={M.NATURAL} MODEL={M.MODEL} T={g['T']} V={g['V']} NTOK={g['NTOK']} steps={STEPS}")
    for bs in BATCHES:
        m = M.from_gpt2(g)
        opt = torch.optim.AdamW(m.parameters(), lr=M.LR, weight_decay=0.0, fused=True)
        gen = torch.Generator(device=M.dev).manual_seed(0)
        bt, tb = R.batches(rows, bs, np.random.RandomState(0))
        m.train()
        torch.cuda.reset_peak_memory_stats()
        t0 = None
        for s in range(STEPS):
            if s == 2:                      # skip warmup/compile steps
                torch.cuda.synchronize()
                t0 = time.time()
            idx = bt[s]
            inp, tgt = R.assemble(idx, ydev[idx], R.perm(len(idx), gen), tb[s])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = m(inp, R.labid[ydev[idx]] if M.LABEMB else None)
            loss = F.cross_entropy(lg.float().view(-1, lg.shape[-1]), tgt.reshape(-1), ignore_index=-100)
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        rate = (STEPS - 2) * bs / (time.time() - t0)
        print(f"bs={bs}: {rate:.0f} rows/s, peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB, "
              f"loss {loss.item():.4f}")
        del m
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
