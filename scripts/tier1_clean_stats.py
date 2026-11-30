"""Recompute the tier-1 CV–LB statistics on the cleaned 12-point set.

The original AUDIT_2026-11-27_tier1.json was written on the unfiltered 15-point set
(n=15, Spearman 0.377, sd 2.0e-3). The review cites the cleaned 12-point numbers,
so this script emits them to a separate file instead of overwriting the original.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "experiments/AUDIT_2026-11-27_cv_lb_clean.csv"
OUT = ROOT / "experiments/AUDIT_2026-11-27_tier1_clean.json"
MAIN_OOF = 0.9527723622
MAIN_PUBLIC = 0.95393


def main():
    d = pd.read_csv(SRC)
    x = d["oof"].astype(float).to_numpy()
    y = d["public"].astype(float).to_numpy()
    g = d["gap"].astype(float).to_numpy()
    rho = float(spearmanr(x, y).statistic)
    r = float(pearsonr(x, y).statistic)

    q25, q50, q75 = (float(np.quantile(g, q)) for q in (0.25, 0.5, 0.75))
    main_gap = MAIN_PUBLIC - MAIN_OOF
    pct = float((g < main_gap).mean())

    order = np.argsort(x)
    lo_n = int(round(0.6 * len(x)))
    lo, hi = order[:lo_n], order[lo_n:]
    slope_lo = float(np.polyfit(x[lo], y[lo], 1)[0])
    slope_hi = float(np.polyfit(x[hi], y[hi], 1)[0])

    out = {
        "source": str(SRC.relative_to(ROOT)).replace("\\", "/"),
        "n_points": int(len(x)),
        "spearman_oof_public": rho,
        "pearson_oof_public": r,
        "gap_mean": float(g.mean()),
        "gap_sd": float(g.std(ddof=1)),
        "gap_q25": q25,
        "gap_median": q50,
        "gap_q75": q75,
        "gap_q75_over_q25": q75 / q25 if q25 > 0 else None,
        "main": {"oof": MAIN_OOF, "public": MAIN_PUBLIC, "gap": main_gap,
                 "gap_percentile_below": pct},
        "slope_low60": slope_lo,
        "slope_high40": slope_hi,
        "note": ("cleaned 12-point set (same file + same OOF only). Supersedes the 15-point "
                 "AUDIT_2026-11-27_tier1.json for the review's claims; quartiles are numpy "
                 "linear interpolation on 12 points."),
    }
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
