"""Independent recomputation of the fixed 0.06 difference-direction test on Part 12.

The 2026-11-14 review reports that moving 0.06 from the incumbent LM towards the newly
published seed only nudges Part 12's OOF:
    LM seed 7     - old megayak LM        +1.218e-5, 4/5 folds
    GPT-2 s2026   - old masaya GPT-2      +1.870e-5, 5/5 folds
Both were below the +5e-5 gate, so no candidate. This script recomputes both from the
q17 bundle (which carries every OOF array involved) and checks the bundle's labels and
fold vector against the competition data row for row.

Not a validation of the 0.95388 submission: that file has no matching OOF.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
BUNDLE = EXP / "data" / "bundle" / "rank1_q17_streams.npz"
COEF = 0.06


def L(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).ravel()
    return logit((rankdata(v) - 0.5) / len(v))


def main() -> None:
    y = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "train.csv", usecols=["is_fraud"])["is_fraud"].to_numpy(np.int8)
    ref = np.zeros(len(y), dtype=np.int8)
    for k, (_, v) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y)):
        ref[v] = k

    z = np.load(BUNDLE, allow_pickle=False)
    y_b, folds_b = z["y_train"].astype(np.int8), z["folds"].astype(np.int8)
    checks = {
        "labels_match": bool(np.array_equal(y_b, y)),
        "folds_match_seed42": bool(np.array_equal(folds_b, ref)),
    }
    assert checks["labels_match"] and checks["folds_match_seed42"], checks

    p12 = np.load(ROOT / "experiments" / "2026-11-11_part12_wide_lm" / "data" / "wide_lm_stack_nested.npy")
    base = float(roc_auc_score(y, p12))
    base_folds = [float(roc_auc_score(y[ref == k], p12[ref == k])) for k in range(5)]

    pairs = {
        "lm7_5fold_minus_megayak": ("oof_lm7_5fold", "oof_megayak_5f_lm"),
        "gpt2_s2026_minus_masaya": ("oof_gpt2_seed2026", "oof_masaya_gpt2"),
    }
    out = {"coefficient": COEF, "part12_oof_auc": base, "bundles_checks": checks, "pairs": {}}
    for name, (new_k, old_k) in pairs.items():
        new, old = z[new_k].ravel(), z[old_k].ravel()
        assert len(new) == len(old) == len(y)
        fused = L(p12) + COEF * (L(new) - L(old))
        per_fold = [float(roc_auc_score(y[ref == k], fused[ref == k])) for k in range(5)]
        auc = float(roc_auc_score(y, fused))
        out["pairs"][name] = {
            "new_own_auc": float(roc_auc_score(y, new)),
            "old_own_auc": float(roc_auc_score(y, old)),
            "fused_oof_auc": auc,
            "delta_vs_part12": auc - base,
            "folds_improved": int(sum(f > b for f, b in zip(per_fold, base_folds))),
            "per_fold": per_fold,
            "passed_gate": bool(auc - base >= 5e-5),
        }
        print(f"{name:34s} {base:.9f} -> {auc:.9f}  delta {auc - base:+.9f}  "
              f"folds {out['pairs'][name]['folds_improved']}/5")

    out["review_reported"] = {"lm7_delta": 1.218e-5, "lm7_folds": 4, "gpt2_delta": 1.870e-5, "gpt2_folds": 5}
    (EXP / "results" / "seed_difference.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: out["pairs"][k]["delta_vs_part12"] for k in out["pairs"]}, indent=1))


if __name__ == "__main__":
    main()
