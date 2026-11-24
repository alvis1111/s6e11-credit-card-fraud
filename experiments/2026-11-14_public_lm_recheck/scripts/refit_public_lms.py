"""Do the newly published public LMs move the refit stack?

Context: the 2026-11-14 review reports that goodpjw2008 now publishes a complete
five-fold compact LM (seed 7, OOF 0.949448) and a five-fold OOF for a second target-
first GPT-2 (seed 2026, OOF 0.950140, test still only from the fold-0 model). Our
watch snapshot was stale, so this had gone unnoticed.

This script (a) verifies the new arrays against their README claims, then (b) adds them
to the same 71-member public stack used before, with the same honest protocol: fit on
one fold, score the other, both directions, C=1e-2 fixed.

Members tested, all as rank-logit columns:
    base      71 = 70-member bank + megayak LM
    +lm7      the new five-fold compact LM
    +gpt2     the new five-fold GPT-2 seed 2026 OOF
    +both
    +both+ours  (our natural-text LM, folds 0/1 only, so only the 0<->1 pair exists)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit, logsumexp
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
BANK = ROOT / "experiments" / "2026-11-13_fusion_layer_ablation" / "data"
OURS = ROOT / "experiments" / "2026-11-12_lm_member_v1" / "results" / "nat1"
C = 1e-2


def L(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).ravel()
    return logit((rankdata(v) - 0.5) / len(v))


def main() -> None:
    (EXP / "results").mkdir(exist_ok=True)
    y = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "train.csv", usecols=["is_fraud"])["is_fraud"].to_numpy(np.int8)
    folds = [v for _, v in StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y)]

    man = pd.read_csv(BANK / "manifest.csv")
    names = man["name"].tolist()
    cols = [L(np.load(BANK / f"oof_{n}.npy").ravel()) for n in names]
    cols.append(L(np.load(ROOT / "experiments" / "2026-11-11_lm_ladder_095346" / "data" / "mega" / "lm_oof.npy").ravel()))

    lm7 = np.load(EXP / "data" / "lm7" / "lm7_oof_5fold.npy").ravel()
    gpt2 = np.load(EXP / "data" / "gpt2s2026" / "gpt2_s2026_oof_5fold.npy").ravel()
    lm7_test = np.load(EXP / "data" / "lm7" / "lm7_test_5fold.npy").ravel()
    gpt2_test = np.load(EXP / "data" / "gpt2s2026" / "gpt2_s2026_test_f0.npy").ravel()
    for nm, a, n in (("lm7_oof", lm7, 699960), ("gpt2_oof", gpt2, 699960),
                     ("lm7_test", lm7_test, 299984), ("gpt2_test", gpt2_test, 299984)):
        assert a.shape == (n,), (nm, a.shape)
        assert np.isfinite(a).all(), nm

    per_fold = {}
    for nm, a in (("lm7", lm7), ("gpt2_s2026", gpt2)):
        per_fold[nm] = {
            "oof_auc": float(roc_auc_score(y, a)),
            "per_fold": [float(roc_auc_score(y[v], a[v])) for v in folds],
        }
    print("published OOF AUC:", {k: round(v["oof_auc"], 6) for k, v in per_fold.items()},
          "(README: 0.949448 / 0.950140)")

    ll0 = np.load(OURS / "oof_0.npy")
    ll1 = np.load(OURS / "oof_1.npy")
    ours0 = logsumexp(ll0[:, :, 1], axis=1) - logsumexp(ll0[:, :, 0], axis=1)
    ours1 = logsumexp(ll1[:, :, 1], axis=1) - logsumexp(ll1[:, :, 0], axis=1)

    variants = {
        "base71": (cols, False),
        "plus_lm7": (cols + [L(lm7)], False),
        "plus_gpt2": (cols + [L(gpt2)], False),
        "plus_both": (cols + [L(lm7), L(gpt2)], False),
        "plus_both_ours": (cols + [L(lm7), L(gpt2)], True),
    }

    results = {}
    for tr, te in ((0, 1), (1, 0)):
        i_tr, i_te = folds[tr], folds[te]
        z_tr = L(ours0) if tr == 0 else L(ours1)
        z_te = L(ours1) if tr == 0 else L(ours0)
        for name, (base_cols, use_ours) in variants.items():
            Xtr = np.column_stack([c[i_tr] for c in base_cols]).astype(np.float32)
            Xte = np.column_stack([c[i_te] for c in base_cols]).astype(np.float32)
            if use_ours:
                Xtr = np.column_stack([Xtr, z_tr]).astype(np.float32)
                Xte = np.column_stack([Xte, z_te]).astype(np.float32)
            clf = LogisticRegression(C=C, max_iter=4000, solver="lbfgs")
            clf.fit(Xtr, y[i_tr])
            pred = clf.decision_function(Xte)
            auc = float(roc_auc_score(y[i_te], pred))
            results.setdefault(name, {})[f"fit{tr}_score{te}"] = {
                "auc": auc,
                "n_features": int(Xtr.shape[1]),
                "coef_last": float(clf.coef_.ravel()[-1]),
            }

    base = results["base71"]
    summary = {}
    for name, d in results.items():
        deltas = {k: d[k]["auc"] - base[k]["auc"] for k in d}
        summary[name] = {
            "n_features": next(iter(d.values()))["n_features"],
            "per_direction": {k: {"auc": d[k]["auc"], "delta_vs_base": deltas[k]} for k in d},
            "mean_delta": float(np.mean(list(deltas.values()))),
        }

    out = {
        "design": "71-member public stack + new public LM columns; fit one fold, score the other, both directions",
        "coefficient": C,
        "published_oof_verification": per_fold,
        "readme_claims": {"lm7_oof_auc": 0.949448, "gpt2_s2026_oof_auc": 0.950140},
        "variants": summary,
        "notes": [
            "lm7 test is a five-model average; gpt2_s2026 test is the fold-0 model only, so its OOF is usable but its test-side use would be asymmetric",
            "a positive delta here is evidence about this 71-member stack, not about Part 12 or the 0.95347 ladder",
        ],
    }
    (EXP / "results" / "refit_public_lms.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    for name, s in summary.items():
        print(f"{name:16s} n={s['n_features']:3d} mean delta {s['mean_delta']:+.7f}  "
              + " ".join(f"{k}:{v['delta_vs_base']:+.7f}" for k, v in s["per_direction"].items()))


if __name__ == "__main__":
    main()
