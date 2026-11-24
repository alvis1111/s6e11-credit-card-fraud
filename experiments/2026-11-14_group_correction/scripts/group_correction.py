"""Group-wise error correction on top of a strong baseline (review priority 2).

Question: is the base ranking systematically too high in some transaction groups and
too low in others? If so, a per-group offset (with strong shrinkage) could improve AUC,
which is a ranking metric — a global monotone calibration cannot.

Pre-registered design, fixed before looking at any result:
  base       z = logit(rank(part12_oof))           (ranks are label-free)
  groups     3 pre-specified combinations:
               channel x is_foreign_transaction
               auth_method x is_new_merchant
               merchant_category x channel
  model      LogisticRegression on [z, one-hot(group)] with C=1e-3 (strong shrinkage)
  protocol   seed-42 five folds; fit on four folds, score the held-out fold; the group
             vocabulary and every coefficient are learned on the training folds only
  control    the same pipeline with [z] alone, to separate "refitting the base" from
             "correcting groups"
  gate       pooled AUC gain >= +5e-5 and at least 4/5 folds better, the project's
             standing threshold for a candidate

Part 12's OOF is used as the base because it is the strongest OOF-backed object we have;
this says nothing about the 0.95388 submission, which has no matching OOF.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
C_GROUP = 1e-3
MIN_LEVEL_ROWS = 500


def L(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).ravel()
    return logit((rankdata(v) - 0.5) / len(v))


def main() -> None:
    (EXP / "results").mkdir(parents=True, exist_ok=True)
    tr = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "train.csv")
    y = tr["is_fraud"].to_numpy(np.int8)
    folds = [v for _, v in StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y)]

    p12 = np.load(ROOT / "experiments" / "2026-11-11_part12_wide_lm" / "data" / "wide_lm_stack_nested.npy")
    z = L(p12)
    base_auc = float(roc_auc_score(y, z))
    base_folds = [float(roc_auc_score(y[v], z[v])) for v in folds]

    combos = {
        "channel_x_foreign": ["channel", "is_foreign_transaction"],
        "auth_x_newmerchant": ["auth_method", "is_new_merchant"],
        "category_x_channel": ["merchant_category", "channel"],
    }

    out = {"base": {"auc": base_auc, "per_fold": base_folds, "settings": {"C_group": C_GROUP,
                                                                          "min_level_rows": MIN_LEVEL_ROWS}},
           "combos": {}}

    def run(cols: list[str] | None) -> tuple[float, list[float], int]:
        pred = np.zeros(len(y))
        for k, va in enumerate(folds):
            tr_idx = np.setdiff1d(np.arange(len(y)), va)
            feats = [z]
            if cols:
                key = tr[cols].astype(str).agg("|".join, axis=1)
                counts = key.iloc[tr_idx].value_counts()
                keep = set(counts[counts >= MIN_LEVEL_ROWS].index)
                # vocabulary from training folds only; unseen levels collapse to "__other__"
                mapped = key.where(key.isin(keep), "__other__")
                dummies = pd.get_dummies(mapped, dtype=np.float32)
                dummies.columns = [f"g:{c}" for c in dummies.columns]
                feats = [z] + [dummies[c].to_numpy() for c in dummies.columns]
            X = np.column_stack(feats).astype(np.float32)
            clf = LogisticRegression(C=C_GROUP, max_iter=1000, solver="lbfgs")
            clf.fit(X[tr_idx], y[tr_idx])
            pred[va] = clf.decision_function(X[va])
        auc = float(roc_auc_score(y, pred))
        per = [float(roc_auc_score(y[v], pred[v])) for v in folds]
        better = int(sum(a > b for a, b in zip(per, base_folds)))
        return auc, per, better

    ctrl_auc, ctrl_per, ctrl_better = run(None)
    out["control_refit_base_only"] = {"auc": ctrl_auc, "delta_vs_base": ctrl_auc - base_auc,
                                      "per_fold": ctrl_per, "folds_better": ctrl_better}
    print(f"control [z] only: {ctrl_auc:.9f}  delta {ctrl_auc - base_auc:+.9f}  folds {ctrl_better}/5")

    for name, cols in combos.items():
        auc, per, better = run(cols)
        out["combos"][name] = {"cols": cols, "auc": auc, "delta_vs_base": auc - base_auc,
                               "delta_vs_control": auc - ctrl_auc, "per_fold": per,
                               "folds_better_than_base": better,
                               "passed_gate": bool(auc - base_auc >= 5e-5 and better >= 4)}
        print(f"{name:22s} {auc:.9f}  delta {auc - base_auc:+.9f} (vs control {auc - ctrl_auc:+.9f})  "
              f"folds {better}/5")

    out["limits"] = [
        "the group vocabulary is learned inside each training fold, but the base ranking comes from public OOF",
        "a per-group offset changes cross-group ordering only; within-group ordering is untouched",
        "this is a meta-level check, not a fully nested validation of a new model",
    ]
    (EXP / "results" / "group_correction.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    best = max(out["combos"].items(), key=lambda kv: kv[1]["delta_vs_base"])
    print(f"\nbest combo: {best[0]} delta {best[1]['delta_vs_base']:+.9f} "
          f"| passed gate: {any(v['passed_gate'] for v in out['combos'].values())}")


if __name__ == "__main__":
    main()
