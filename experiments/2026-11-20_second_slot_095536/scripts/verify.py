"""Verify a downloaded board submission: shape, ids, range, hashes, and correlations (2026-11-20).

Reads the first CSV in ../data, checks 299,984 rows with ids 0..299983 and values in [0,1],
prints sha256 and Spearman against the two selected submissions. Writes results/verify.json.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

EXP = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[3]
N = 299984


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while c := f.read(1 << 22):
            h.update(c)
    return h.hexdigest()


def main() -> None:
    import sys
    csvs = sorted((EXP / "data").glob("*.csv"))
    if not csvs:
        raise SystemExit("no CSV in data/ yet")
    p = Path(sys.argv[1]) if len(sys.argv) > 1 else csvs[0]
    d = pd.read_csv(p)
    ref = pd.read_csv(ROOT / "final_selection/submission_cv_0.95385.csv")
    out = {"file": p.name, "rows": len(d), "columns": list(d.columns), "sha256": sha(p)}
    assert len(d) == N, len(d)
    out["ids_ok"] = bool(np.array_equal(d["id"].to_numpy(), ref["id"].to_numpy()))
    v = d.iloc[:, -1].to_numpy(float)
    out.update({"min": float(v.min()), "max": float(v.max()), "nan": int(np.isnan(v).sum())})
    assert out["ids_ok"] and out["min"] >= 0 and out["max"] <= 1 and out["nan"] == 0
    refs = {
        "primary": ROOT / "final_selection/submission_cv_0.95385.csv",
        "step_e": ROOT / "final_selection/submission_public_0.95487.csv",
    }
    out["spearman"] = {}
    for k, rp in refs.items():
        r = pd.read_csv(rp)
        assert np.array_equal(r["id"].to_numpy(), d["id"].to_numpy())
        out["spearman"][k] = float(spearmanr(v, r.iloc[:, -1].to_numpy()).statistic)
    (EXP / "results").mkdir(exist_ok=True)
    (EXP / "results" / "verify.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
