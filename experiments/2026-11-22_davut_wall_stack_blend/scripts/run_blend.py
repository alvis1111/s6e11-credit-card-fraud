"""Formal evaluation and candidate build: PRIMARY + 35% DavutKursun 92-member nested wall stack (2026-11-22).

Pre-registered gate (project standard):
  - Strictly nested 4-fold selection of alpha in {0.00, 0.05, ..., 0.60} on
    (1 - alpha) * L(primary) + alpha * L(stack_all) must achieve pooled delta >= +5e-5
    and >= 4/5 folds improved.
  - Production candidate uses the nested median alpha (0.35), evaluated on both global
    pooled AUC and fold-ranked pooled AUC, plus leave-one-fold-out and paired bootstrap CI.
  - Z1 (merchant_risk_score < 13.1) is logged as a diagnostic only and NOT bundled into
    the candidate file so this remains a clean single-factor test.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

EXP = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[3]
WALL = EXP / "data" / "davut_wall"

PRIMARY_TEST = ROOT / "final_selection" / "submission_cv_0.95385.csv"
PUBLIC_TEST = ROOT / "final_selection" / "submission_public_0.95536.csv"
SAMPLE_SUB = ROOT / "data" / "sample_submission.csv"
TRAIN_CSV = ROOT / "data" / "playground-series-s6e11" / "train.csv"
K1_OOF = ROOT / "experiments" / "2026-11-17_cv_replay_audit" / "results" / "K1_O.npy"
V5_OOF = ROOT / "experiments" / "2026-11-18_realmlp_v5_v28_transfer" / "data" / "v5" / "oof_preds.csv"
V28_OOF = ROOT / "experiments" / "2026-11-18_realmlp_v5_v28_transfer" / "data" / "v28" / "oof_preds.csv"

EXPECTED_SHAS = {
    "primary_test": ("a75a4fb2717d453e811c378da4ce5735c8148f2c4ab4e824ab8491f1cf274e80", PRIMARY_TEST),
    "v5_oof": ("763a02adcfde258035bff0c9499328b1674651d3b507cd9eb999d91514667844", V5_OOF),
    "v28_oof": ("0e6f163836ad6c1ec93b284fd51ffeefe34995ad7879bc6240730bc1000e3245", V28_OOF),
}

GATE_DELTA = 5e-5
GATE_FOLDS = 4
ALPHA_GRID = [round(0.05 * k, 2) for k in range(13)]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def L(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).ravel()
    return logit(np.clip((rankdata(v) - 0.5) / len(v), 1e-7, 1 - 1e-7))


def fold_rank_concat(score: np.ndarray, folds: np.ndarray) -> np.ndarray:
    out = np.empty(len(score), dtype=np.float64)
    for f in range(5):
        m = folds == f
        out[m] = (rankdata(score[m]) - 0.5) / m.sum()
    return out


def main() -> None:
    inputs_log: dict[str, dict] = {}
    for tag, (exp_sha, path) in EXPECTED_SHAS.items():
        got = sha256(path)
        assert got == exp_sha, f"SHA mismatch for {tag}: {got} != {exp_sha}"
        inputs_log[tag] = {"path": str(path.relative_to(ROOT)).replace("\\", "/"), "sha256": got, "bytes": path.stat().st_size}

    for tag, path in (
        ("davut_oof_wall_stack", WALL / "oof_wall_stack.csv"),
        ("davut_test_wall_stack", WALL / "test_wall_stack.csv"),
        ("davut_submission", WALL / "submission.csv"),
        ("davut_members", WALL / "members.csv"),
    ):
        inputs_log[tag] = {"path": str(path.relative_to(ROOT)).replace("\\", "/"), "sha256": sha256(path), "bytes": path.stat().st_size}

    train = pd.read_csv(TRAIN_CSV, usecols=["id", "merchant_risk_score", "is_fraud"])
    assert (train["id"].to_numpy() == np.arange(len(train))).all()
    y = train["is_fraud"].to_numpy(np.int8)
    n = len(y)

    folds = np.empty(n, dtype=int)
    for f, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(n), y)):
        folds[va] = f

    k1 = np.load(K1_OOF).astype(np.float64)
    v5 = pd.read_csv(V5_OOF).sort_values("id")
    v28 = pd.read_csv(V28_OOF).sort_values("id")
    assert (v5["id"].to_numpy() == np.arange(n)).all() and (v28["id"].to_numpy() == np.arange(n)).all()
    primary = L(k1) + 0.15 * (L(v5.iloc[:, -1].to_numpy()) - L(v28.iloc[:, -1].to_numpy()))
    Lp = L(primary)
    primary_global = float(roc_auc_score(y, Lp))
    assert abs(primary_global - 0.9527175531638284) < 1e-9, primary_global

    wdf = pd.read_csv(WALL / "oof_wall_stack.csv").sort_values("id")
    assert (wdf["id"].to_numpy() == np.arange(n)).all(), "davut oof id mismatch"
    assert (wdf["fold"].to_numpy() == folds).all(), "davut fold vector differs from seed-42 SKF"
    sa = wdf["stack_all"].to_numpy(np.float64)
    assert np.isfinite(sa).all()
    Ls = L(sa)

    # 1. Strictly nested 4-fold selection of alpha
    base_fr = fold_rank_concat(Lp, folds)
    base_fr_auc = float(roc_auc_score(y, base_fr))
    nested_raw = np.empty(n, dtype=np.float64)
    chosen_alphas: list[float] = []
    nested_per_fold: list[float] = []
    for f in range(5):
        tr, va = folds != f, folds == f
        best_a, best_s = 0.0, -1.0
        for a in ALPHA_GRID:
            sc = roc_auc_score(y[tr], (1.0 - a) * Lp[tr] + a * Ls[tr])
            if sc > best_s:
                best_s, best_a = sc, a
        chosen_alphas.append(best_a)
        nested_raw[va] = (1.0 - best_a) * Lp[va] + best_a * Ls[va]
        nested_per_fold.append(float(roc_auc_score(y[va], nested_raw[va]) - roc_auc_score(y[va], Lp[va])))

    nested_fr = fold_rank_concat(nested_raw, folds)
    nested_fr_auc = float(roc_auc_score(y, nested_fr))
    nested_delta = nested_fr_auc - base_fr_auc
    nested_folds_up = int(sum(d > 0 for d in nested_per_fold))
    passed = bool(nested_delta >= GATE_DELTA and nested_folds_up >= GATE_FOLDS)

    # 2. Fixed median alpha production recipe
    alpha_prod = float(np.median(chosen_alphas))
    prod_oof = (1.0 - alpha_prod) * Lp + alpha_prod * Ls
    prod_global = float(roc_auc_score(y, prod_oof))
    prod_delta_global = prod_global - primary_global
    prod_fr_auc = float(roc_auc_score(y, fold_rank_concat(prod_oof, folds)))
    prod_delta_fr = prod_fr_auc - base_fr_auc
    prod_per_fold = [
        float(roc_auc_score(y[folds == f], prod_oof[folds == f]) - roc_auc_score(y[folds == f], Lp[folds == f]))
        for f in range(5)
    ]
    prod_folds_up = int(sum(d > 0 for d in prod_per_fold))
    lofo_deltas = [
        float(roc_auc_score(y[folds != f], prod_oof[folds != f]) - roc_auc_score(y[folds != f], Lp[folds != f]))
        for f in range(5)
    ]

    # Paired bootstrap 95% CI on full OOF rows (200 draws)
    rng = np.random.default_rng(20261122)
    boot_deltas = np.empty(200, dtype=np.float64)
    for b in range(200):
        idx = rng.integers(0, n, n)
        yy = y[idx]
        boot_deltas[b] = roc_auc_score(yy, prod_oof[idx]) - roc_auc_score(yy, Lp[idx])
    ci95 = [float(np.quantile(boot_deltas, 0.025)), float(np.quantile(boot_deltas, 0.975))]

    # Diagnostic only: Z1 on top of prod_oof
    z1 = train["merchant_risk_score"].to_numpy() < 13.1
    z1_oof = (rankdata(prod_oof) - 0.5) / n - 2.0 * z1
    z1_extra = float(roc_auc_score(y, z1_oof) - prod_global)

    # 3. Test-side build & verification
    sample = pd.read_csv(SAMPLE_SUB)
    prim_t = pd.read_csv(PRIMARY_TEST)
    pub_t = pd.read_csv(PUBLIC_TEST)
    tw = pd.read_csv(WALL / "test_wall_stack.csv")
    dsub = pd.read_csv(WALL / "submission.csv")
    for name, frame in (("primary_test", prim_t), ("davut_test", tw), ("davut_sub", dsub)):
        assert (frame["id"].to_numpy() == sample["id"].to_numpy()).all(), f"{name} id mismatch"
    assert np.array_equal(tw["stack_all"].to_numpy(), dsub["is_fraud"].to_numpy()), "test_wall_stack != submission.csv"

    pt = prim_t["is_fraud"].to_numpy(np.float64)
    dt = tw["stack_all"].to_numpy(np.float64)
    assert np.isfinite(pt).all() and np.isfinite(dt).all()

    cand_logit = (1.0 - alpha_prod) * L(pt) + alpha_prod * L(dt)
    cand_prob = expit(cand_logit)
    assert np.isfinite(cand_prob).all() and cand_prob.min() > 0.0 and cand_prob.max() < 1.0

    cand_name = "submission_candidate_primary_davut_wall35_oof_0.952772.csv"
    cand_exp_path = EXP / "results" / cand_name
    cand_sub_path = ROOT / "submissions" / cand_name

    out_df = pd.DataFrame({"id": sample["id"], "is_fraud": cand_prob})
    out_df.to_csv(cand_exp_path, index=False, lineterminator="\n")
    shutil.copyfile(cand_exp_path, cand_sub_path)
    cand_sha = sha256(cand_exp_path)
    assert cand_sha == sha256(cand_sub_path)

    report = {
        "gate": {"min_delta": GATE_DELTA, "min_folds": GATE_FOLDS, "passed": passed},
        "inputs": inputs_log,
        "oof": {
            "primary_global_auc": primary_global,
            "primary_foldrank_auc": base_fr_auc,
            "davut_stack_all_auc": float(roc_auc_score(y, sa)),
            "spearman_oof_primary_vs_davut": float(spearmanr(primary, sa)[0]),
            "nested": {
                "alpha_grid": ALPHA_GRID,
                "chosen_alpha_per_fold": chosen_alphas,
                "pooled_foldrank_auc": nested_fr_auc,
                "pooled_foldrank_delta": nested_delta,
                "per_fold_delta": nested_per_fold,
                "folds_better": nested_folds_up,
            },
            "production_fixed": {
                "alpha": alpha_prod,
                "global_auc": prod_global,
                "global_delta": prod_delta_global,
                "foldrank_auc": prod_fr_auc,
                "foldrank_delta": prod_delta_fr,
                "per_fold_delta": prod_per_fold,
                "folds_better": prod_folds_up,
                "lofo_deltas": lofo_deltas,
                "lofo_min": float(min(lofo_deltas)),
                "lofo_max": float(max(lofo_deltas)),
                "paired_bootstrap_95ci": ci95,
                "paired_bootstrap_draws": 200,
            },
            "diagnostic_z1_extra_not_bundled": {
                "auc_with_z1": float(roc_auc_score(y, z1_oof)),
                "extra_delta_over_prod": z1_extra,
                "total_delta_over_primary": float(roc_auc_score(y, z1_oof) - primary_global),
            },
        },
        "test": {
            "rows": int(len(out_df)),
            "min": float(cand_prob.min()),
            "max": float(cand_prob.max()),
            "spearman_cand_vs_primary": float(spearmanr(cand_prob, pt)[0]),
            "spearman_cand_vs_davut": float(spearmanr(cand_prob, dt)[0]),
            "spearman_cand_vs_public_095536": float(spearmanr(cand_prob, pub_t["is_fraud"].to_numpy())[0]),
            "candidate_exp_path": str(cand_exp_path.relative_to(ROOT)).replace("\\", "/"),
            "candidate_sub_path": str(cand_sub_path.relative_to(ROOT)).replace("\\", "/"),
            "sha256": cand_sha,
            "bytes": cand_exp_path.stat().st_size,
        },
    }
    (EXP / "results" / "blend_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "passed": passed,
        "alpha_prod": alpha_prod,
        "nested_delta": nested_delta,
        "nested_folds": nested_folds_up,
        "prod_global_auc": prod_global,
        "prod_delta_global": prod_delta_global,
        "prod_folds": prod_folds_up,
        "lofo_min": float(min(lofo_deltas)),
        "ci95": ci95,
        "cand_sha": cand_sha,
    }, indent=2))


if __name__ == "__main__":
    main()
