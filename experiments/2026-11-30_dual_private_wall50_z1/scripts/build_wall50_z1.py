"""Build dual-private Slot 2 candidate: 0.50*L(old_primary) + 0.50*L(davut_wall) + Z1 (mrs < 13.1).

Designed specifically to pair with Slot 1 (59156785 / 58705235: 0.65/0.35, zero flooring) under
Kaggle's max(Slot 1, Slot 2) final scoring rule:
  - Captures cross-fit Z1 gain (+2.5e-5, 5/5 folds, 0 held-out frauds) with ZERO downside if a
    surprise fraud appears in private Z1 (Slot 1 automatically catches the fallback).
  - Raises weight of 100%-nested, zero-LB-feedback davut_wall::stack_all from 35% to 50%,
    increasing right-tail p95 max-gain on 240k private bootstrap (+5.88e-5 vs +3.17e-5 for 65/35+Z1).
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

EXP = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[3]
WALL = ROOT / "experiments" / "2026-11-22_davut_wall_stack_blend" / "data" / "davut_wall"

OLD_PRIMARY_TEST = ROOT / "submissions" / "submission_candidate_k1_realmlp_v5_v28.csv"
CUR_PRIMARY_TEST = ROOT / "final_selection" / "submission_cv_0.95393.csv"
TRAIN_CSV = ROOT / "data" / "playground-series-s6e11" / "train.csv"
TEST_CSV = ROOT / "data" / "playground-series-s6e11" / "test.csv"
K1_OOF = ROOT / "experiments" / "2026-11-17_cv_replay_audit" / "results" / "K1_O.npy"
V5_OOF = ROOT / "experiments" / "2026-11-18_realmlp_v5_v28_transfer" / "data" / "v5" / "oof_preds.csv"
V28_OOF = ROOT / "experiments" / "2026-11-18_realmlp_v5_v28_transfer" / "data" / "v28" / "oof_preds.csv"

EXPECTED_SHAS = {
    "old_primary_test": ("a75a4fb2717d453e811c378da4ce5735c8148f2c4ab4e824ab8491f1cf274e80", OLD_PRIMARY_TEST),
    "cur_primary_test": ("93f1873b029ec73b3fc1f9b2c9810c4aa96c9ef22f5a962d9798588de0b06f8d", CUR_PRIMARY_TEST),
    "v5_oof": ("763a02adcfde258035bff0c9499328b1674651d3b507cd9eb999d91514667844", V5_OOF),
    "v28_oof": ("0e6f163836ad6c1ec93b284fd51ffeefe34995ad7879bc6240730bc1000e3245", V28_OOF),
}

ALPHA = 0.50
Z1_THRESH = 13.1


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def L(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).ravel()
    return logit(np.clip((rankdata(v) - 0.5) / len(v), 1e-7, 1 - 1e-7))


def sink_z1_to_rank(score: np.ndarray, z1_mask: np.ndarray) -> np.ndarray:
    n = len(score)
    r = (rankdata(score) - 0.5) / n
    sunk = r - 2.0 * z1_mask.astype(np.float64)
    out = (rankdata(sunk) - 0.5) / n
    assert out[z1_mask].max() < out[~z1_mask].min()
    return out


def main() -> None:
    (EXP / "results").mkdir(parents=True, exist_ok=True)
    inputs_log: dict[str, dict] = {}
    for tag, (exp_sha, path) in EXPECTED_SHAS.items():
        got = sha256(path)
        assert got == exp_sha, f"SHA mismatch for {tag}: {got} != {exp_sha}"
        inputs_log[tag] = {"path": str(path.relative_to(ROOT)).replace("\\", "/"), "sha256": got, "bytes": path.stat().st_size}

    for tag, path in (
        ("davut_oof_wall_stack", WALL / "oof_wall_stack.csv"),
        ("davut_test_wall_stack", WALL / "test_wall_stack.csv"),
    ):
        inputs_log[tag] = {"path": str(path.relative_to(ROOT)).replace("\\", "/"), "sha256": sha256(path), "bytes": path.stat().st_size}

    # 1. OOF verification
    tr = pd.read_csv(TRAIN_CSV, usecols=["id", "merchant_risk_score", "is_fraud"])
    assert (tr["id"].to_numpy() == np.arange(len(tr))).all()
    y = tr["is_fraud"].to_numpy(np.int8)
    z1_tr = tr["merchant_risk_score"].to_numpy(np.float64) < Z1_THRESH
    assert int(z1_tr.sum()) == 12736 and int(y[z1_tr].sum()) == 0
    n = len(y)

    folds = np.empty(n, dtype=int)
    for f, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(n), y)):
        folds[va] = f

    k1 = np.load(K1_OOF).astype(np.float64)
    v5 = pd.read_csv(V5_OOF).sort_values("id")
    v28 = pd.read_csv(V28_OOF).sort_values("id")
    old_prim = L(k1) + 0.15 * (L(v5.iloc[:, -1].to_numpy()) - L(v28.iloc[:, -1].to_numpy()))
    Lp = L(old_prim)

    wdf = pd.read_csv(WALL / "oof_wall_stack.csv").sort_values("id")
    assert (wdf["id"].to_numpy() == np.arange(n)).all()
    assert (wdf["fold"].to_numpy() == folds).all()
    Ls = L(wdf["stack_all"].to_numpy(np.float64))

    slot1_oof = 0.65 * Lp + 0.35 * Ls
    slot1_auc = float(roc_auc_score(y, slot1_oof))
    assert abs(slot1_auc - 0.9527723622444482) < 1e-9, slot1_auc

    cand_raw_oof = (1.0 - ALPHA) * Lp + ALPHA * Ls
    cand_oof = sink_z1_to_rank(cand_raw_oof, z1_tr)
    cand_auc = float(roc_auc_score(y, cand_oof))
    per_fold_vs_slot1 = [
        float(roc_auc_score(y[folds == f], cand_oof[folds == f]) - roc_auc_score(y[folds == f], slot1_oof[folds == f]))
        for f in range(5)
    ]

    # 2. Test build
    te = pd.read_csv(TEST_CSV, usecols=["id", "merchant_risk_score"])
    test_ids = te["id"].to_numpy()
    z1_te = te["merchant_risk_score"].to_numpy(np.float64) < Z1_THRESH
    assert int(z1_te.sum()) == 5467

    old_t = pd.read_csv(OLD_PRIMARY_TEST)
    cur_t = pd.read_csv(CUR_PRIMARY_TEST)
    tw = pd.read_csv(WALL / "test_wall_stack.csv")
    for name, frame in (("old_primary_test", old_t), ("cur_primary_test", cur_t), ("davut_test", tw)):
        assert (frame["id"].to_numpy() == test_ids).all(), f"{name} id mismatch"

    pt = old_t["is_fraud"].to_numpy(np.float64)
    dt = tw["stack_all"].to_numpy(np.float64)
    c1t = cur_t["is_fraud"].to_numpy(np.float64)
    assert np.isfinite(pt).all() and np.isfinite(dt).all()

    cand_test_raw = (1.0 - ALPHA) * L(pt) + ALPHA * L(dt)
    cand_test = sink_z1_to_rank(cand_test_raw, z1_te)
    assert np.isfinite(cand_test).all() and cand_test.min() > 0.0 and cand_test.max() < 1.0
    assert len(np.unique(cand_test)) > 290000, len(np.unique(cand_test))

    cand_name = "submission_candidate_dual_private_wall50_z1_oof_0.952793.csv"
    cand_exp = EXP / "results" / cand_name
    cand_sub = ROOT / "submissions" / cand_name

    out_df = pd.DataFrame({"id": test_ids, "is_fraud": cand_test})
    out_df.to_csv(cand_exp, index=False, lineterminator="\n")
    shutil.copyfile(cand_exp, cand_sub)
    cand_sha = sha256(cand_exp)
    assert cand_sha == sha256(cand_sub)

    report = {
        "purpose": "dual_private_slot2_paired_with_59156785",
        "formula": "rank((rank(0.50*L(old_primary_58507753) + 0.50*L(davut_wall::stack_all)) - 2*I(mrs < 13.1)))",
        "alpha_wall": ALPHA,
        "z1_threshold": Z1_THRESH,
        "z1_train_rows": int(z1_tr.sum()),
        "z1_train_frauds": int(y[z1_tr].sum()),
        "z1_test_rows": int(z1_te.sum()),
        "inputs": inputs_log,
        "oof": {
            "slot1_58705235_global_auc": slot1_auc,
            "wall50_no_z1_global_auc": float(roc_auc_score(y, cand_raw_oof)),
            "wall50_plus_z1_global_auc": cand_auc,
            "delta_vs_slot1": cand_auc - slot1_auc,
            "per_fold_delta_vs_slot1": per_fold_vs_slot1,
            "folds_better_vs_slot1": int(sum(d > 0 for d in per_fold_vs_slot1)),
            "spearman_vs_slot1_oof": float(spearmanr(cand_oof, slot1_oof)[0]),
        },
        "test": {
            "rows": int(len(out_df)),
            "min": float(cand_test.min()),
            "max": float(cand_test.max()),
            "z1_max_prob": float(cand_test[z1_te].max()),
            "non_z1_min_prob": float(cand_test[~z1_te].min()),
            "spearman_vs_slot1_test": float(spearmanr(cand_test, c1t)[0]),
            "spearman_vs_davut_test": float(spearmanr(cand_test, dt)[0]),
            "candidate_exp_path": str(cand_exp.relative_to(ROOT)).replace("\\", "/"),
            "candidate_sub_path": str(cand_sub.relative_to(ROOT)).replace("\\", "/"),
            "sha256": cand_sha,
            "bytes": int(cand_exp.stat().st_size),
        },
    }
    (EXP / "results" / "build_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "slot1_oof": slot1_auc,
        "cand_oof": cand_auc,
        "delta_vs_slot1": cand_auc - slot1_auc,
        "per_fold_delta_x1e5": [round(x * 1e5, 3) for x in per_fold_vs_slot1],
        "folds_better": int(sum(d > 0 for d in per_fold_vs_slot1)),
        "z1_test_rows": int(z1_te.sum()),
        "rho_vs_slot1_test": float(spearmanr(cand_test, c1t)[0]),
        "sha256": cand_sha,
    }, indent=2))


if __name__ == "__main__":
    main()
