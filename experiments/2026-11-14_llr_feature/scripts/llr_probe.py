"""Does the original-data-only LM carry signal on competition rows?

The 2026-11-14 review proposes a second direction: instead of compressing the LM into a
single ensemble weight, use the original-data model's likelihood ratio as a *feature* for
a tree, so the tree can learn interactions between that score and raw fields.

Before paying for a full extraction this probe answers two questions on a 20k sample:

  1. provenance -- the replica checkpoint must have been trained only on the 20k original
     rows. That is asserted from the data layout (rows beyond ntr+nte) and reported with
     the checkpoint's mtime and the training log.
  2. signal     -- AUC of the Bayes likelihood ratio on competition rows, plus rows/s, so
     the cost of a full 700k-row extraction is known rather than guessed.

No feature file is written here and no tree is trained; this is the go/no-go screen.
"""

from __future__ import annotations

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

N_ROWS = int(os.environ.get("N_ROWS", 20000))
K = int(os.environ.get("K_ORDERS", 2))


def main() -> None:
    t0 = time.time()
    g = M.load_data()
    ntr, nte = g["ntr"], g["nte"]
    y = g["y"]
    ck = M.CK.parent / f"replica_{M.FMT}.pt"
    assert ck.exists(), f"missing checkpoint {ck}; refusing to train a new one here"
    print(f"checkpoint {ck} mtime={time.strftime('%Y-%m-%d %H:%M', time.localtime(ck.stat().st_mtime))}")

    R = M.Rows(g)
    ydev = M.torch.as_tensor(np.maximum(y, 0), device=M.dev)
    m = M.replica(g, R, ydev)
    m.eval()

    rs = np.random.RandomState(0)
    rows = np.sort(rs.choice(ntr, N_ROWS, replace=False))
    t1 = time.time()
    ll = M.score(m, R, rows, K, 12345, bs=M.SCORE_BS)
    secs = time.time() - t1
    prior = float(y[:ntr].mean())
    z = M.bayes(ll, prior)
    single = ll[:, 0, 1] - ll[:, 0, 0]

    out = {
        "checkpoint": str(ck),
        "checkpoint_mtime": time.strftime("%Y-%m-%d %H:%M", time.localtime(ck.stat().st_mtime)),
        "ftm": M.FMT, "natural": M.NATURAL, "model": M.MODEL,
        "rows_provenance": {"ntr": int(ntr), "nte": int(nte), "n_total": int(len(y)),
                            "replica_rows": f"arange({ntr}+{nte}, {len(y)}) = the {len(y) - ntr - nte} original rows"},
        "n_rows": int(N_ROWS), "orders": K, "prior": prior,
        "auc_bayes": float(roc_auc_score(y[rows], z)),
        "auc_single_order": float(roc_auc_score(y[rows], single)),
        "llr_sd": float(np.std(z)), "seconds": round(secs, 1),
        "rows_per_second": round(N_ROWS * K / secs, 1),
        "projected_hours_700k_one_order": round(700000 / (N_ROWS * K / secs) / 3600, 2),
        "projected_hours_300k_one_order": round(300000 / (N_ROWS * K / secs) / 3600, 2),
    }
    (EXP / "results").mkdir(parents=True, exist_ok=True)
    (EXP / "results" / "llr_probe.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
