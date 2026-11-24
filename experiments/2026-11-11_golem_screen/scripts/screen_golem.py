"""Fixed-weight screen of Dariush Afshar's 9-model OOF library against Part 12.

Protocol (same as the Aman screen in experiments/2026-11-11_part9_oof_audit):
  fused = sigmoid( (1-w) * logit_rank(part12_oof) + w * logit_rank(member_oof) )
with the weights fixed in advance at 10% and 5%, no search. A member passes only if
the pooled OOF gain is >= +0.00005 AND at least 4 of the 5 shared folds improve.

Folds are the library's own folds_seed42.npy; it is first checked row for row against
StratifiedKFold(5, shuffle=True, random_state=42) on the competition labels, because
a shifted fold vector would silently invalidate every per-fold number below.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

EXP_DIR = Path(__file__).resolve().parents[1]
ROOT = EXP_DIR.parents[1]
DATA = EXP_DIR / "data"
RESULTS = EXP_DIR / "results"

WEIGHTS = (0.10, 0.05)
GATE_GAIN = 5e-5
GATE_FOLDS = 4


def L(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).ravel()
    return logit((rankdata(v) - 0.5) / len(v))


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)

    y = pd.read_csv(ROOT / "data" / "train.csv", usecols=["is_fraud"])["is_fraud"].to_numpy(np.int8)
    n = len(y)

    folds_file = np.load(DATA / "folds_seed42.npy").astype(np.int8)
    ref_folds = np.zeros(n, dtype=np.int8)
    for k, (_, val) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(n), y)):
        ref_folds[val] = k
    folds_match = bool((folds_file == ref_folds).all())
    split_folds = [(None, np.where(ref_folds == k)[0]) for k in range(5)]
    assert folds_match, "library fold vector differs from StratifiedKFold(seed=42); per-fold numbers would be invalid"

    p12_z = L(np.load(ROOT / "experiments" / "2026-11-11_part12_wide_lm" / "data" / "wide_lm_stack_nested.npy"))
    base_auc = float(roc_auc_score(y, p12_z))
    base_folds = [float(roc_auc_score(y[v], p12_z[v])) for _, v in split_folds]

    out = {
        "library": "dariushafshar/s6e11-golem-oof-library",
        "folds_match_seed42": folds_match,
        "part12_oof_auc": base_auc,
        "part12_per_fold": base_folds,
        "weights_tested": list(WEIGHTS),
        "gate": {"min_gain": GATE_GAIN, "min_folds_improved": GATE_FOLDS},
        "members": {},
    }

    for m in "abcdefghi":
        oof = np.load(DATA / f"oof_{m}.npy").ravel()
        assert len(oof) == n and np.isfinite(oof).all()
        mz = L(oof)
        row = {
            "member_oof_auc": float(roc_auc_score(y, oof)),
            "spearman_with_part12": float(spearmanr(mz, p12_z)[0]),
            "by_weight": {},
        }
        for w in WEIGHTS:
            fused = (1.0 - w) * p12_z + w * mz
            auc = float(roc_auc_score(y, fused))
            per = [float(roc_auc_score(y[v], fused[v])) for _, v in split_folds]
            improved = int(sum(p > b for p, b in zip(per, base_folds)))
            row["by_weight"][f"w={w}"] = {
                "fused_oof_auc": auc,
                "delta": auc - base_auc,
                "per_fold": per,
                "folds_improved": improved,
                "passed": bool(auc - base_auc >= GATE_GAIN and improved >= GATE_FOLDS),
            }
        out["members"][m] = row

    passed = [m for m, r in out["members"].items() if any(v["passed"] for v in r["by_weight"].values())]
    out["passed_members"] = passed
    out["conclusion"] = ("no member passes the fixed gate" if not passed
                         else "gate passed by: " + ", ".join(passed))

    (RESULTS / "golem_screen.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"part12 OOF {base_auc:.9f} | folds match: {folds_match}")
    print(f"{'m':>2} {'own OOF':>9} {'rho12':>7} {'w=10% d':>10} {'folds':>6} {'w=5% d':>10} {'folds':>6}")
    for m, r in out["members"].items():
        a, b = r["by_weight"]["w=0.1"], r["by_weight"]["w=0.05"]
        print(f"{m:>2} {r['member_oof_auc']:.6f} {r['spearman_with_part12']:.4f} "
              f"{a['delta']:+.7f} {a['folds_improved']}/5 {b['delta']:+.7f} {b['folds_improved']}/5")
    print("PASSED:", passed or "none")


if __name__ == "__main__":
    main()
