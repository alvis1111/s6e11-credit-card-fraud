"""Cheap structural probe: is there a row-level leak behind the +0.004 leaderboard jump?

The public leaderboard moved from 0.95369 to 0.95784 overnight while every public
notebook stayed at 0.9538x. That size of jump usually means either a structural leak or
a different problem formulation, so before spending compute on models it is worth
checking the data itself.

Checks, all label-free except where noted:
  1. exact duplicate rows  train<->test, train<->original, test<->original, and
     duplicates inside test (a duplicate test row means the same answer twice);
  2. near-duplicate rows: numerical columns rounded to 1 and 2 decimals, then hashed;
  3. id structure: are train/test ids contiguous, and does row order carry signal;
  4. for any test row that is an exact duplicate of a train row, compare the labels.

Nothing here mutates data or produces a submission.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def hash_rows(df: pd.DataFrame) -> np.ndarray:
    """One uint64 per row, stable across frames with the same columns."""
    return pd.util.hash_pandas_object(df, index=False).to_numpy(np.uint64)


def main() -> None:
    (EXP / "results").mkdir(exist_ok=True)
    tr = pd.read_csv(DATA / "playground-series-s6e11" / "train.csv")
    te = pd.read_csv(DATA / "playground-series-s6e11" / "test.csv")
    og = pd.read_csv(DATA / "original" / "credit_card_fraud_2026.csv")

    feats = [c for c in tr.columns if c not in ("id", "is_fraud")]
    print(f"train {tr.shape} test {te.shape} original {og.shape} | {len(feats)} features")

    out: dict = {"shapes": {"train": list(tr.shape), "test": list(te.shape), "original": list(og.shape)},
                 "n_features": len(feats)}

    # ---- 1. exact duplicates -------------------------------------------------
    def overlap(a: pd.DataFrame, b: pd.DataFrame, name: str) -> dict:
        ha, hb = hash_rows(a[feats]), hash_rows(b[feats])
        sa, sb = set(ha.tolist()), set(hb.tolist())
        inter = sa & sb
        return {
            "pair": name,
            "rows_a": int(len(a)), "rows_b": int(len(b)),
            "a_rows_matching_b": int(np.isin(ha, list(inter)).sum()),
            "b_rows_matching_a": int(np.isin(hb, list(inter)).sum()),
            "distinct_shared_rows": len(inter),
        }

    exact = [overlap(tr, te, "train<->test"), overlap(tr, og, "train<->original"),
             overlap(te, og, "test<->original")]
    h_te = hash_rows(te[feats])
    out["exact"] = exact
    out["duplicates_inside_test"] = int(len(h_te) - len(set(h_te.tolist())))
    out["duplicates_inside_train"] = int(len(hash_rows(tr[feats])) - len(set(hash_rows(tr[feats]).tolist())))
    for e in exact:
        print(f"  {e['pair']}: {e['distinct_shared_rows']} shared rows "
              f"({e['a_rows_matching_b']} of A, {e['b_rows_matching_a']} of B)")

    # ---- 2. near duplicates (numeric columns rounded), all three pairs ---------
    num = tr[feats].select_dtypes(include=[np.number]).columns.tolist()
    near = {}
    pairs = {"train": tr, "test": te, "original": og}
    for nd in (1, 2):
        hashes = {k: hash_rows(v[num].round(nd)) for k, v in pairs.items()}
        for a, b in (("train", "test"), ("train", "original"), ("test", "original")):
            shared = set(hashes[a].tolist()) & set(hashes[b].tolist())
            near[f"round{nd}:{a}<->{b}"] = {
                "distinct_shared": len(shared),
                f"{a}_rows_matching": int(np.isin(hashes[a], list(shared)).sum()),
                f"{b}_rows_matching": int(np.isin(hashes[b], list(shared)).sum()),
            }
        near[f"round{nd}:test_internal_dups"] = int(len(hashes["test"]) - len(set(hashes["test"].tolist())))
        print(f"  near (round {nd}): "
              + ", ".join(f"{k}={v['distinct_shared']}" for k, v in near.items() if k.endswith("test") and "internal" not in k)
              + f", test internal dup rows {near[f'round{nd}:test_internal_dups']}")
    out["near_duplicates_all_pairs_numeric"] = near
    out["near_duplicates_note"] = "numeric columns only; categorical equality is included in the exact-row check"

    # ---- 3. id structure ----------------------------------------------------
    tr_ids, te_ids = tr["id"].to_numpy(), te["id"].to_numpy()
    out["ids"] = {
        "train_min": int(tr_ids.min()), "train_max": int(tr_ids.max()),
        "test_min": int(te_ids.min()), "test_max": int(te_ids.max()),
        "train_contiguous": bool((np.diff(np.sort(tr_ids)) == 1).all()),
        "test_contiguous": bool((np.diff(np.sort(te_ids)) == 1).all()),
        "gap_between_splits": int(te_ids.min() - tr_ids.max()),
    }
    # linear and non-linear dependence of the label on row position
    tr_pos = np.arange(len(tr))
    corr_pos = float(np.corrcoef(tr_pos, tr["is_fraud"])[0, 1])
    pos_auc = float(roc_auc_score(tr["is_fraud"], tr_pos))
    deciles = pd.qcut(tr_pos, 10, labels=False)
    dec_rates = [float(tr.loc[deciles == d, "is_fraud"].mean()) for d in range(10)]
    out["ids"].update({
        "corr_train_position_with_target": corr_pos,
        "auc_of_position_as_predictor": pos_auc,
        "target_rate_by_position_decile": dec_rates,
        "spread_of_decile_rates": float(max(dec_rates) - min(dec_rates)),
    })
    print(f"  ids: train {tr_ids.min()}..{tr_ids.max()} contiguous={out['ids']['train_contiguous']}, "
          f"test starts {te_ids.min()}; corr(pos,target)={corr_pos:+.5f}, AUC(pos)={pos_auc:.5f}, "
          f"decile rate spread {out['ids']['spread_of_decile_rates']:.4f}")

    # ---- 4. labels on exact train<->test duplicates -------------------------
    ha, hb = hash_rows(tr[feats]), hash_rows(te[feats])
    shared = set(ha.tolist()) & set(hb.tolist())
    if shared:
        mask_tr = np.isin(ha, list(shared))
        lab = tr.loc[mask_tr, "is_fraud"]
        out["labels_on_shared_rows"] = {
            "n_train_rows": int(mask_tr.sum()),
            "positive_rate": float(lab.mean()),
            "train_positive_rate": float(tr["is_fraud"].mean()),
        }
        print(f"  shared train rows: {mask_tr.sum()}, fraud rate {lab.mean():.4f} "
              f"(train {tr['is_fraud'].mean():.4f})")

    (EXP / "results" / "leak_probe.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nno exact or near duplicates across splits" if all(e["distinct_shared_rows"] == 0 for e in exact)
          else "\nOVERLAP FOUND - see json")


if __name__ == "__main__":
    main()
