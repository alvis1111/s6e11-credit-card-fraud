"""Numerical check for the corrected AUC-objective gradient.

The binned objective is piecewise constant, so a finite difference of it cannot validate a
gradient. Instead this checks the analytic gradient against the exact pairwise loss on a
small sample, where the histogram is fine enough (8192 bins for 2000 rows) that the binned
class sums approximate the exact sums. It also confirms the signs: every positive-row
gradient must be <= 0 and every negative-row gradient >= 0 for loss
mean softplus(-(z+ - z-)/T).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parent))
import auc_stack135 as M  # noqa: E402


def exact_loss(z, y, temp=M.T):
    pos, neg = z[y == 1], z[y == 0]
    d = pos[:, None] - neg[None, :]
    return float(np.mean(np.logaddexp(0.0, -d / temp)))


def exact_dz(z, y, temp=M.T):
    pos, neg = z[y == 1], z[y == 0]
    n = pos.size * neg.size
    g_pos = expit(-(pos[:, None] - neg[None, :]) / temp).sum(1)   # d/dz_i for i in pos
    g_neg = expit((neg[:, None] - pos[None, :]) / temp).sum(1)    # +1/T * sum_pos sigma(+(z_i - z_j)/T)
    dz = np.empty_like(z)
    dz[y == 1] = -g_pos / temp / n
    dz[y == 0] = g_neg / temp / n
    return dz


def main() -> None:
    rng = np.random.default_rng(0)
    n, k = 2000, 6
    X = rng.normal(size=(n, k))
    w = rng.normal(size=k)
    y = np.zeros(n, dtype=np.int64)
    y[rng.choice(n, 60, replace=False)] = 1
    z = X @ w

    lo, width = float(z.min()) - 1.0, 2 * (z.max() - z.min() + 2.0) / (M.NBINS - 1)
    loss_b, dz_b = M.auc_objective(z, y, lo, width)
    dz_e = exact_dz(z, y)
    loss_e = exact_loss(z, y)
    print(f"loss  binned {loss_b:.10f}   exact {loss_e:.10f}   |diff| {abs(loss_b - loss_e):.2e}")
    print(f"dz    max|diff| {np.abs(dz_b - dz_e).max():.3e}  (scale {np.abs(dz_e).max():.3e})")
    print(f"signs pos<=0 {bool((dz_b[y == 1] <= 1e-15).all())}   neg>=0 {bool((dz_b[y == 0] >= -1e-15).all())}")

    g = X.T @ dz_e
    rng2 = np.random.default_rng(1)
    worst = 0.0
    for _ in range(3):
        u = rng2.normal(size=k)
        u /= np.linalg.norm(u)
        eps = 1e-6
        fd = (exact_loss(z + eps * (X @ u), y) - exact_loss(z - eps * (X @ u), y)) / (2 * eps)
        an = float(u @ g)
        worst = max(worst, abs(fd - an))
        print(f"direction check: fd {fd:+.8f}  analytic {an:+.8f}  |diff| {abs(fd - an):.2e}")
    rel_loss = abs(loss_b - loss_e) / abs(loss_e)
    rel_dz = np.abs(dz_b - dz_e).max() / np.abs(dz_e).max()
    print(f"relative: loss {rel_loss:.2e}  dz {rel_dz:.2e}")
    print("PASS" if rel_loss < 1e-3 and rel_dz < 1e-2 and worst < 1e-6 else "FAIL")


if __name__ == "__main__":
    main()
