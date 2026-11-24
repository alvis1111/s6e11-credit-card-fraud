"""Pre-flight check for a submission CSV before uploading to Kaggle.

Validates: row count, id set and order against sample_submission.csv, uniqueness, finiteness,
probability range, and prints the SHA-256 so the uploaded file can be matched to the archive.

Usage:  python scripts/preflight_submit.py final_selection/submission_cv_0.95379.csv [...]
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "sample_submission.csv"


def check(path: Path) -> dict:
    sample = pd.read_csv(SAMPLE)
    sub = pd.read_csv(path)
    out = {"file": path.as_posix(), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
           "bytes": path.stat().st_size, "rows": len(sub), "columns": list(sub.columns)}
    out["rows_match_sample"] = len(sub) == len(sample)
    out["ids_match_sample_in_order"] = bool(len(sub) == len(sample) and (sub["id"].to_numpy() == sample["id"].to_numpy()).all())
    out["ids_unique"] = bool(sub["id"].is_unique)
    p = sub["is_fraud"].to_numpy(np.float64)
    out["finite"] = bool(np.isfinite(p).all())
    out["range"] = [float(p.min()), float(p.max())]
    out["in_unit_interval"] = bool((p > 0).all() and (p < 1).all())
    out["ok"] = all(out[k] for k in ("rows_match_sample", "ids_match_sample_in_order",
                                     "ids_unique", "finite", "in_unit_interval"))
    return out


def main() -> None:
    targets = [Path(a) for a in sys.argv[1:]]
    if not targets:
        raise SystemExit(__doc__)
    bad = 0
    for t in targets:
        r = check(t if t.is_absolute() else ROOT / t)
        print(f"{r['file']}\n  sha256 {r['sha256']}\n  {r['rows']} rows, columns {r['columns']}, "
              f"{r['bytes']} bytes\n  ids match sample in order: {r['ids_match_sample_in_order']} | unique: "
              f"{r['ids_unique']} | finite: {r['finite']} | range {r['range'][0]:.3e}..{r['range'][1]:.6f}\n"
              f"  -> {'OK' if r['ok'] else 'FAILED'}")
        bad += 0 if r["ok"] else 1
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
