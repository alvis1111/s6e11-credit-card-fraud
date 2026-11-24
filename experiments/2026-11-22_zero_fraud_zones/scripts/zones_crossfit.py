"""Zero-fraud zone pinning: in-sample vs cross-fit, and the 1..4-rule ladder (2026-11-22).

Reproduces the community's four zero-fraud rectangles on the primary OOF:
  Z1 mrs<13.1; Z2 (vel<=4.1 & mrs<=20); Z3 clean & (vel<=4.1 & mrs<=33.8);
  Z4 clean & (vel<=6 & mrs<=25);  clean = all eight risk flags are 0.
Pinning = ranks - 2*mask (ranks normalised to (0,1), so the mask goes to the bottom).

Two protocols:
  in_sample : the published thresholds applied to all 699,960 rows (thresholds were discovered
              on these same rows, so this number is not an out-of-fold estimate)
  crossfit  : per held-out fold, re-learn 1..4 rectangles on the other four folds only
Reports the number of frauds the held-out mask captures, which is what decides the sign.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
N = 699960
FLAGS = ["cvv_retry_count", "prior_disputes", "is_new_merchant", "is_foreign_transaction",
         "used_vpn", "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]


def R(x):
    return (rankdata(x) - 0.5) / len(x)


def mask(m, v, c, rules):
    out = np.zeros(len(m), bool)
    for only_clean, vel, risk in rules:
        out |= (m < risk) & (v <= vel) & (c if only_clean else True)
    return out


def fit_rules(m, v, c, yy, n):
    rules = [(False, float(v.max()), float(m[yy == 1].min()))]
    cov = mask(m, v, c, rules)
    for only_clean in [False, True, True, True][: n - 1]:
        allow = c if only_clean else np.ones(len(yy), bool)
        best, bs = None, 0
        for vel in np.unique(np.quantile(v[allow], np.arange(1, 11) / 10)):
            under = allow & (v <= vel)
            fr = m[under & (yy == 1)]
            if not len(fr):
                continue
            risk = float(fr.min())
            cnt = int(np.sum(under & (m < risk) & ~cov))
            if cnt > bs:
                bs, best = cnt, (only_clean, float(vel), risk)
        if best is None:
            break
        rules.append(best); cov |= mask(m, v, c, [best])
    return rules


def main() -> None:
    d = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "train.csv")
    m = d.merchant_risk_score.to_numpy(); v = d.velocity_score.to_numpy()
    clean = (d[FLAGS] == 0).all(axis=1).to_numpy(); y = d.is_fraud.to_numpy()
    prim = np.load(ROOT / "experiments/2026-11-19_amount_rarity/data/kernel_input/primary_oof.npy").astype(float)
    folds = np.empty(N, np.int8)
    for f, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(N), y)):
        folds[va] = f
    base = roc_auc_score(y, prim)

    zones = {"Z1": m < 13.1, "Z2": (v <= 4.1) & (m <= 20),
             "Z3": clean & ((v <= 4.1) & (m <= 33.8)), "Z4": clean & ((v <= 6) & (m <= 25))}
    insample, acc = {}, np.zeros(N, bool)
    for k, z in zones.items():
        acc |= z
        insample[k] = {"rows": int(z.sum()), "frauds": int(y[z].sum()),
                       "cum_rows": int(acc.sum()), "cum_frauds": int(y[acc].sum()),
                       "cum_delta": float(roc_auc_score(y, R(prim) - 2.0 * acc) - base)}
    insample["ALL"] = {"rows": int(acc.sum()), "frauds": int(y[acc].sum()),
                       "cum_delta": float(roc_auc_score(y, R(prim) - 2.0 * acc) - base)}

    ladder = {}
    for n in (1, 2, 3, 4):
        per, fr, thrs = [], [], []
        for f in range(5):
            tr, te = folds != f, folds == f
            rules = fit_rules(m[tr], v[tr], clean[tr], y[tr], n)
            mk = mask(m, v, clean, rules)
            a0 = roc_auc_score(y[te], prim[te]); a1 = roc_auc_score(y[te], (R(prim) - 2.0 * mk)[te])
            per.append(float(a1 - a0)); fr.append(int(y[te & mk].sum()))
            thrs.append([[int(oc), vel, risk] for oc, vel, risk in rules])
        ladder[str(n)] = {"mean": float(np.mean(per)), "wins": int(sum(x > 0 for x in per)),
                          "per_fold": per, "frauds_in_holdout": fr, "rules_per_fold": thrs}

    out = {"primary_auc": base, "in_sample": insample, "crossfit_ladder": ladder,
           "verdict": "only the first rectangle (mrs<13.1) survives cross-fit; every extra learned "
                      "rectangle eventually captures held-out frauds and the gain collapses"}
    (EXP / "results").mkdir(exist_ok=True)
    (EXP / "results" / "zones.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({"in_sample": insample, "ladder": {k: {kk: vv for kk, vv in v.items() if kk != "rules_per_fold"}
                                                       for k, v in ladder.items()}}, indent=2))


if __name__ == "__main__":
    main()
