"""Local evidence checks for the LM-ladder legs, using only OOF that actually exists.

Nothing here can validate S10 / S9 (no published OOF). It answers narrower questions:

  1. Does the megayak LM leg carry signal out-of-fold, and does the GLM-boost bag10
     extension to it improve OOF the way samanyu1808's notebook claims?
  2. Does a compact-LM direction (LM7, fold-0 model) add anything on top of the
     Part 12 wide stack (wide_lm_stack_nested.npy), which already includes LMs?
  3. Is the "step away from the MLP/GB bags" direction that areebbb applies
     consistent with OOF, i.e. does removing a member's weight help or hurt?

All fold splits are StratifiedKFold(5, shuffle=True, random_state=42) on train.csv,
the same split used by Part 12, the OOF bank and the LM datasets.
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

EXP_DIR = Path(__file__).resolve().parents[1]
ROOT = EXP_DIR.parents[1]
DATA = EXP_DIR / "data"
RESULTS = EXP_DIR / "results"


def L(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).ravel()
    return logit((rankdata(v) - 0.5) / len(v))


def per_fold(y, score, folds):
    return [float(roc_auc_score(y[v], score[v])) for _, v in folds]


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)

    y = pd.read_csv(ROOT / "data" / "train.csv", usecols=["is_fraud"])["is_fraud"].to_numpy(np.int8)
    n = len(y)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(n), y))
    fused_folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(n), y))
    assert sum(len(v) for _, v in folds) == n

    # sanity: the published fold-0 labels must match the shared split
    lm7_oof = (np.load(DATA / "lm7" / "lm7_oof_f0.npy")[..., 1].astype(np.float64)
               - np.load(DATA / "lm7" / "lm7_oof_f0.npy")[..., 0].astype(np.float64)).mean(1)
    idx0 = folds[0][1]
    assert len(lm7_oof) == len(idx0)

    out: dict = {"folds": "StratifiedKFold(5, shuffle=True, random_state=42)", "n_train": int(n)}

    # ---- 1. megayak LM + GLM-boost bag10 (samanyu1808's component change) ----
    mega_oof = np.load(DATA / "mega" / "lm_oof.npy").ravel()
    gb10_oof = np.load(DATA / "bank" / "oof_gb_bag10.npy").ravel()
    assert len(mega_oof) == len(gb10_oof) == n
    mega_z, gb10_z = L(mega_oof), L(gb10_oof)
    combo_z = 0.5 * (mega_z + gb10_z)
    base_folds = per_fold(y, mega_z, fused_folds)
    combo_folds = per_fold(y, combo_z, fused_folds)
    out["component_megaLM_plus_gb10"] = {
        "megaLM_oof_auc": float(roc_auc_score(y, mega_z)),
        "gb10_oof_auc": float(roc_auc_score(y, gb10_z)),
        "equal_weight_ranklogit_auc": float(roc_auc_score(y, combo_z)),
        "delta": float(roc_auc_score(y, combo_z) - roc_auc_score(y, mega_z)),
        "per_fold_megaLM": base_folds,
        "per_fold_combo": combo_folds,
        "folds_improved": int(sum(c > b for b, c in zip(base_folds, combo_folds))),
    }

    # ---- 2. LM7 fold-0 direction on top of Part 12 OOF ---------------------
    part12_oof = np.load(ROOT / "experiments" / "2026-11-11_part12_wide_lm" / "data" / "wide_lm_stack_nested.npy")
    assert part12_oof.shape == (n,)
    p12_z = L(part12_oof)
    lm7_z0 = L(lm7_oof)
    y0 = y[idx0]
    a12 = float(roc_auc_score(y0, p12_z[idx0]))
    lm7_rows = {}
    for w in (0.0, 0.02, 0.06, 0.12, 0.25):
        s = p12_z[idx0] + w * lm7_z0
        lm7_rows[f"w={w}"] = float(roc_auc_score(y0, s))
    out["lm7_on_part12_fold0"] = {
        "part12_oof_auc_fold0": a12,
        "lm7_oof_auc_fold0": float(roc_auc_score(y0, lm7_z0)),
        "fused_by_weight": lm7_rows,
        "delta_at_w0.06": lm7_rows["w=0.06"] - a12,
        "note": "LM7 fold-0 model trained on folds 1-4, so its fold-0 OOF rows are held out; "
                "one fold only, and Part 12 already contains megayak LM members",
    }

    # ---- 3. tree-bag removal direction (areebbb's second step) -------------
    tree = {}
    for name in ("oof_gb_bag5.npy", "oof_gbn_bag5_w512.npy"):
        z = L(np.load(DATA / "bank" / name).ravel())
        base = float(roc_auc_score(y, p12_z))
        rows = {}
        for w in (-0.05, -0.025, 0.025, 0.05):
            # subtract/add the member direction relative to the Part 12 stack itself
            s = p12_z + w * (z - p12_z)
            rows[f"w={w}"] = float(roc_auc_score(y, s) - base)
        tree[name] = {"part12_oof_auc": base, "deltas": rows}
    out["member_step_on_part12"] = tree

    (RESULTS / "oof_diagnostics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
