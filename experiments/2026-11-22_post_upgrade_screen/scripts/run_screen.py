"""Post-upgrade negative screen on NEW PRIMARY (58705235, OOF 0.9527724, public 0.95393).

Standalone reproducible check (uses project files only):
1. megayak/s6e11-realmlp-member :: mlp4_oof.npy (added 2026-11-20) on new primary.
2. mojjeed/gpt-2-storyteller-on-a-tpu-v5e-8 (seed 42, mean & LSE) + davut seed 2027
   extra weight + two-seed Storyteller average on new primary.
3. Platt-calibrated offset = new primary + L2-regularized 24 per-field LLR residual
   (mojjeed gpt2tffields_f0..4).
4. mayankraaz/s6e11-fraud-lab-reproducible-predictions on new primary.
5. 1D hard tail cliff scan across all numeric columns (train vs original 20k).

Pre-registered gate: nested pooled fold-rank delta >= +5e-5 and >= 4/5 folds improved.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

EXP = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[3]
E = ROOT / "experiments"
DATA = EXP / "data"

GATE_DELTA = 5e-5
GATE_FOLDS = 4
GRID = [0.0, 0.01, 0.02, 0.03, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25]


def L(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).ravel()
    return logit(np.clip((rankdata(v) - 0.5) / len(v), 1e-7, 1 - 1e-7))


def fold_rank(score: np.ndarray, folds: np.ndarray) -> np.ndarray:
    out = np.empty(len(score), dtype=np.float64)
    for f in range(5):
        m = folds == f
        out[m] = (rankdata(score[m]) - 0.5) / m.sum()
    return out


def fit_platt(z_tr: np.ndarray, y_tr: np.ndarray) -> tuple[float, float]:
    m = LogisticRegression(C=1e6, max_iter=1000).fit(z_tr[:, None], y_tr)
    return float(m.coef_[0, 0]), float(m.intercept_[0])


def fit_offset_l2(off_tr: np.ndarray, X_tr: np.ndarray, y_tr: np.ndarray, lam: float) -> np.ndarray:
    def obj(w: np.ndarray):
        z = off_tr + X_tr @ w
        loss = np.mean(np.logaddexp(0.0, z) - y_tr * z) + 0.5 * lam * np.dot(w, w)
        p = expit(z)
        grad = (X_tr.T @ (p - y_tr)) / len(y_tr) + lam * w
        return float(loss), grad

    return minimize(obj, np.zeros(X_tr.shape[1]), jac=True, method="L-BFGS-B").x


def main() -> None:
    df = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "train.csv")
    orig = pd.read_csv(ROOT / "data" / "original" / "credit_card_fraud_2026.csv")
    assert (df["id"].to_numpy() == np.arange(len(df))).all()
    y = df["is_fraud"].to_numpy(np.int8)
    yo = orig["is_fraud"].to_numpy(np.int8)
    n = len(y)

    folds = np.empty(n, dtype=int)
    for f, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(n), y)):
        folds[va] = f

    # Rebuild NEW PRIMARY (58705235)
    k1 = np.load(E / "2026-11-17_cv_replay_audit" / "results" / "K1_O.npy").astype(np.float64)
    v5 = pd.read_csv(E / "2026-11-18_realmlp_v5_v28_transfer" / "data" / "v5" / "oof_preds.csv").sort_values("id")
    v28 = pd.read_csv(E / "2026-11-18_realmlp_v5_v28_transfer" / "data" / "v28" / "oof_preds.csv").sort_values("id")
    old_prim = L(k1) + 0.15 * (L(v5.iloc[:, -1].to_numpy()) - L(v28.iloc[:, -1].to_numpy()))
    wdf = pd.read_csv(E / "2026-11-22_davut_wall_stack_blend" / "data" / "davut_wall" / "oof_wall_stack.csv").sort_values("id")
    new_prim = 0.65 * L(old_prim) + 0.35 * L(wdf["stack_all"].to_numpy())
    Lp = L(new_prim)
    base_global = float(roc_auc_score(y, Lp))
    base_fr_auc = float(roc_auc_score(y, fold_rank(Lp, folds)))
    assert abs(base_global - 0.9527723622444482) < 1e-9, base_global

    def nested_blend(name: str, vec: np.ndarray) -> dict:
        vec = np.asarray(vec, dtype=np.float64).ravel()
        assert len(vec) == n and np.isfinite(vec).all()
        Lv = L(vec)
        oof = np.empty(n)
        ws, per = [], []
        for f in range(5):
            tr, va = folds != f, folds == f
            best_w, best_a = 0.0, -1.0
            for w in GRID:
                a = roc_auc_score(y[tr], (1.0 - w) * Lp[tr] + w * Lv[tr])
                if a > best_a:
                    best_a, best_w = a, w
            ws.append(best_w)
            s_va = (1.0 - best_w) * Lp[va] + best_w * Lv[va]
            oof[va] = (rankdata(s_va) - 0.5) / va.sum()
            per.append(float(roc_auc_score(y[va], s_va) - roc_auc_score(y[va], Lp[va])))
        delta = float(roc_auc_score(y, oof) - base_fr_auc)
        up = int(sum(d > 0 for d in per))
        return {
            "name": name,
            "self_auc": float(roc_auc_score(y, vec)),
            "spearman_vs_new_primary": float(spearmanr(vec, new_prim)[0]),
            "chosen_w": ws,
            "nested_foldrank_delta": delta,
            "folds_better": up,
            "per_fold_delta": per,
            "passed": bool(delta >= GATE_DELTA and up >= GATE_FOLDS),
        }

    mlp4 = np.load(DATA / "megayak" / "mlp4_oof.npy")
    mlp2 = np.load(DATA / "megayak" / "mlp_oof.npy")
    moj_mean = np.load(DATA / "mojjeed" / "oof_mean.npy")
    moj_lse = np.load(DATA / "mojjeed" / "oof_lse.npy")
    moj_fields = np.load(DATA / "mojjeed" / "oof_fields.npy").astype(np.float64)
    d2027 = np.load(DATA / "davut_log" / "lm_gpt2_seed2027_oof.npy")
    mayank = np.load(DATA / "mayank" / "oof_prediction.npy")

    blends = [
        nested_blend("megayak::mlp4", mlp4),
        nested_blend("megayak::mlp4_minus_mlp2", L(mlp4) - L(mlp2)),
        nested_blend("mojjeed::storyteller_seed42_mean", moj_mean),
        nested_blend("mojjeed::storyteller_seed42_lse", moj_lse),
        nested_blend("davut::storyteller_seed2027_direct", d2027),
        nested_blend("storyteller::two_seed_avg_42_2027", 0.5 * L(moj_mean) + 0.5 * L(d2027)),
        nested_blend("mojjeed::fields_sum", moj_fields.sum(axis=1)),
        nested_blend("mayank::independent_prediction", mayank),
    ]

    # 24 per-field LLR Platt-offset L2 residual
    lams = [1e-4, 1e-3, 1e-2, 1e-1]
    field_oof = np.empty(n)
    field_lams, field_per = [], []
    for f in range(5):
        tr, va = folds != f, folds == f
        mu = moj_fields[tr].mean(axis=0)
        sd = np.maximum(moj_fields[tr].std(axis=0), 1e-6)
        Xtr = (moj_fields[tr] - mu) / sd
        Xva = (moj_fields[va] - mu) / sd
        in_f = folds[tr]
        uniq = np.unique(in_f)
        best_lam, best_in = lams[-1], -1.0
        for lam in lams:
            in_p = np.empty(tr.sum())
            for inf in uniq:
                itr, iva = in_f != inf, in_f == inf
                a, b = fit_platt(Lp[tr][itr], y[tr][itr])
                w = fit_offset_l2(a * Lp[tr][itr] + b, Xtr[itr], y[tr][itr], lam)
                in_p[iva] = (rankdata((a * Lp[tr][iva] + b) + Xtr[iva] @ w) - 0.5) / iva.sum()
            sc = roc_auc_score(y[tr], in_p)
            if sc > best_in:
                best_in, best_lam = sc, lam
        field_lams.append(best_lam)
        a, b = fit_platt(Lp[tr], y[tr])
        w = fit_offset_l2(a * Lp[tr] + b, Xtr, y[tr], best_lam)
        s_va = (a * Lp[va] + b) + Xva @ w
        field_oof[va] = (rankdata(s_va) - 0.5) / va.sum()
        field_per.append(float(roc_auc_score(y[va], s_va) - roc_auc_score(y[va], Lp[va])))

    field_delta = float(roc_auc_score(y, field_oof) - base_fr_auc)
    field_up = int(sum(d > 0 for d in field_per))
    field_res = {
        "name": "offset_new_primary_plus_24_mojjeed_fields",
        "chosen_lam": field_lams,
        "nested_foldrank_delta": field_delta,
        "folds_better": field_up,
        "per_fold_delta": field_per,
        "passed": bool(field_delta >= GATE_DELTA and field_up >= GATE_FOLDS),
    }

    # 1D hard tail cliffs scan
    num_cols = [c for c in df.columns if c not in ("id", "is_fraud") and pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
    cliffs = []
    for c in num_cols:
        v, vo = df[c].to_numpy(), orig[c].to_numpy()
        min_f, max_f = v[y == 1].min(), v[y == 1].max()
        min_fo, max_fo = vo[yo == 1].min(), vo[yo == 1].max()
        nb, na = int((v < min_f).sum()), int((v > max_f).sum())
        if nb >= 100 or na >= 100:
            cliffs.append({
                "col": c,
                "train_fraud_range": [float(min_f), float(max_f)],
                "orig_fraud_range": [float(min_fo), float(max_fo)],
                "zero_fraud_below": nb,
                "zero_fraud_above": na,
            })

    report = {
        "baseline": {"ref": 58705235, "global_auc": base_global, "foldrank_auc": base_fr_auc},
        "gate": {"min_delta": GATE_DELTA, "min_folds": GATE_FOLDS},
        "mojjeed_vs_davut2027_spearman": float(spearmanr(moj_mean, d2027)[0]),
        "blends": blends,
        "mojjeed_24_fields_offset": field_res,
        "cliffs_1d": cliffs,
        "any_passed": bool(any(b["passed"] for b in blends) or field_res["passed"]),
    }
    (EXP / "results" / "screen.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for b in blends:
        print(f"{b['name']:40s} auc={b['self_auc']:.6f} rho={b['spearman_vs_new_primary']:.4f} delta={b['nested_foldrank_delta']:+.2e} folds={b['folds_better']}/5 passed={b['passed']}")
    print(f"{field_res['name']:40s} delta={field_res['nested_foldrank_delta']:+.2e} folds={field_res['folds_better']}/5 passed={field_res['passed']}")
    print("any_passed:", report["any_passed"])


if __name__ == "__main__":
    main()
