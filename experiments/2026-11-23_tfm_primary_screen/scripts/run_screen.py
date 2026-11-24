"""One-shot TabPFN-3.5 increment screen on primary ref 58705235.

Pre-registered before reading the primary-blend result:
- Only Davut's published TabPFN-3.5 OOF/test arrays are tested; TabICLv2 is excluded.
- Rebuild primary 58705235 exactly and require OOF AUC 0.9527723622444482 +/- 1e-9.
- Require published fold_id to equal StratifiedKFold(5, shuffle=True, random_state=42).
- For each held-out fold, choose alpha on the other four folds from
  {0.00, 0.05, ..., 0.60} for (1-alpha)*L(primary) + alpha*L(TabPFN).
- Gate: nested pooled fold-rank delta >= +5e-5 and >=4/5 folds improve.
- Production alpha is only the median of the five nested choices; no test/LB tuning.
- Generate a candidate only if both nested and fixed-production results pass
  +5e-5 with >=4/5 improving folds. Otherwise report a negative screen and stop.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
E = ROOT / "experiments"
TFM = EXP / "data" / "davut_tfm" / "oof_full"
RESULTS = EXP / "results"
RESULTS.mkdir(exist_ok=True)

GATE_DELTA = 5e-5
GATE_FOLDS = 4
ALPHA_GRID = [round(0.05 * k, 2) for k in range(13)]
EXPECTED_PRIMARY = 0.9527723622444482
EXPECTED_TABPFN = 0.9485306796645355


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def L(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).ravel()
    r = (rankdata(v) - 0.5) / len(v)
    return logit(np.clip(r, 1e-7, 1 - 1e-7))


def fold_rank(score: np.ndarray, folds: np.ndarray) -> np.ndarray:
    out = np.empty(len(score), dtype=np.float64)
    for f in range(5):
        mask = folds == f
        out[mask] = (rankdata(score[mask]) - 0.5) / mask.sum()
    return out


def main() -> None:
    input_paths = {
        "train": ROOT / "data" / "playground-series-s6e11" / "train.csv",
        "sample_submission": ROOT / "data" / "sample_submission.csv",
        "primary_test": ROOT / "final_selection" / "submission_cv_0.95393.csv",
        "k1_oof": E / "2026-11-17_cv_replay_audit" / "results" / "K1_O.npy",
        "v5_oof": E / "2026-11-18_realmlp_v5_v28_transfer" / "data" / "v5" / "oof_preds.csv",
        "v28_oof": E / "2026-11-18_realmlp_v5_v28_transfer" / "data" / "v28" / "oof_preds.csv",
        "wall_oof": E / "2026-11-22_davut_wall_stack_blend" / "data" / "davut_wall" / "oof_wall_stack.csv",
        "tabpfn_oof": TFM / "oof_tabpfn_3.5.npy",
        "tabpfn_test": TFM / "test_tabpfn_3.5.npy",
        "tabpfn_fold_id": TFM / "fold_id.npy",
    }
    inputs = {
        name: {"sha256": sha256(path), "bytes": path.stat().st_size}
        for name, path in input_paths.items()
    }

    train = pd.read_csv(input_paths["train"], usecols=["id", "is_fraud"])
    assert (train["id"].to_numpy() == np.arange(len(train))).all()
    y = train["is_fraud"].to_numpy(np.int8)
    n = len(y)
    folds = np.empty(n, dtype=np.int8)
    for f, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(n), y)):
        folds[va] = f

    published_fold = np.load(input_paths["tabpfn_fold_id"])
    assert published_fold.shape == (n,)
    assert np.array_equal(published_fold, folds), "Published fold_id differs from local seed-42 folds"
    tabpfn = np.load(input_paths["tabpfn_oof"]).astype(np.float64)
    tabpfn_test = np.load(input_paths["tabpfn_test"]).astype(np.float64)
    assert tabpfn.shape == (n,) and tabpfn_test.shape == (299984,)
    assert np.isfinite(tabpfn).all() and np.isfinite(tabpfn_test).all()
    tabpfn_auc = float(roc_auc_score(y, tabpfn))
    assert abs(tabpfn_auc - EXPECTED_TABPFN) < 1e-9, tabpfn_auc

    k1 = np.load(input_paths["k1_oof"]).astype(np.float64)
    v5 = pd.read_csv(input_paths["v5_oof"]).sort_values("id")
    v28 = pd.read_csv(input_paths["v28_oof"]).sort_values("id")
    assert (v5["id"].to_numpy() == np.arange(n)).all()
    assert (v28["id"].to_numpy() == np.arange(n)).all()
    old_primary = L(k1) + 0.15 * (L(v5.iloc[:, -1].to_numpy()) - L(v28.iloc[:, -1].to_numpy()))
    wall = pd.read_csv(input_paths["wall_oof"]).sort_values("id")
    assert (wall["id"].to_numpy() == np.arange(n)).all()
    assert (wall["fold"].to_numpy() == folds).all()
    primary_raw = 0.65 * L(old_primary) + 0.35 * L(wall["stack_all"].to_numpy())
    Lp = L(primary_raw)
    Lt = L(tabpfn)
    primary_global = float(roc_auc_score(y, Lp))
    assert abs(primary_global - EXPECTED_PRIMARY) < 1e-9, primary_global
    base_fr_auc = float(roc_auc_score(y, fold_rank(Lp, folds)))

    nested_raw = np.empty(n, dtype=np.float64)
    chosen: list[float] = []
    nested_per_fold: list[float] = []
    for f in range(5):
        tr, va = folds != f, folds == f
        best_alpha, best_auc = 0.0, -1.0
        for alpha in ALPHA_GRID:
            score = (1.0 - alpha) * Lp[tr] + alpha * Lt[tr]
            value = roc_auc_score(y[tr], score)
            if value > best_auc:
                best_auc, best_alpha = value, alpha
        chosen.append(best_alpha)
        nested_raw[va] = (1.0 - best_alpha) * Lp[va] + best_alpha * Lt[va]
        nested_per_fold.append(float(
            roc_auc_score(y[va], nested_raw[va]) - roc_auc_score(y[va], Lp[va])
        ))

    nested_fr_auc = float(roc_auc_score(y, fold_rank(nested_raw, folds)))
    nested_delta = nested_fr_auc - base_fr_auc
    nested_up = int(sum(d > 0 for d in nested_per_fold))
    nested_passed = bool(nested_delta >= GATE_DELTA and nested_up >= GATE_FOLDS)

    alpha_prod = float(np.median(chosen))
    prod = (1.0 - alpha_prod) * Lp + alpha_prod * Lt
    prod_global = float(roc_auc_score(y, prod))
    prod_global_delta = prod_global - primary_global
    prod_fr_auc = float(roc_auc_score(y, fold_rank(prod, folds)))
    prod_fr_delta = prod_fr_auc - base_fr_auc
    prod_per_fold = [float(
        roc_auc_score(y[folds == f], prod[folds == f]) -
        roc_auc_score(y[folds == f], Lp[folds == f])
    ) for f in range(5)]
    prod_up = int(sum(d > 0 for d in prod_per_fold))
    prod_passed = bool(prod_global_delta >= GATE_DELTA and prod_up >= GATE_FOLDS)
    candidate_ready = bool(nested_passed and prod_passed)

    report = {
        "source": "davutkursun/s6e11-tfms-on-2xt4-do-they-add-to-the-stack",
        "protocol": {
            "alpha_grid": ALPHA_GRID,
            "selection": "four-fold pooled AUC; held-out fold untouched",
            "production": "median nested alpha only; no production-weight sweep",
            "gate": {"min_delta": GATE_DELTA, "min_folds": GATE_FOLDS},
        },
        "inputs": inputs,
        "alignment": {
            "train_rows": n,
            "test_rows": int(len(tabpfn_test)),
            "fold_id_exact_match": True,
            "tabpfn_auc_reproduced": tabpfn_auc,
        },
        "baseline": {
            "ref": 58705235,
            "global_auc": primary_global,
            "foldrank_auc": base_fr_auc,
        },
        "tabpfn": {
            "oof_auc": tabpfn_auc,
            "spearman_vs_primary": float(spearmanr(tabpfn, primary_raw)[0]),
        },
        "nested": {
            "chosen_alpha": chosen,
            "foldrank_auc": nested_fr_auc,
            "foldrank_delta": nested_delta,
            "per_fold_delta": nested_per_fold,
            "folds_better": nested_up,
            "passed": nested_passed,
        },
        "production_fixed": {
            "alpha": alpha_prod,
            "global_auc": prod_global,
            "global_delta": prod_global_delta,
            "foldrank_auc": prod_fr_auc,
            "foldrank_delta": prod_fr_delta,
            "per_fold_delta": prod_per_fold,
            "folds_better": prod_up,
            "passed": prod_passed,
        },
        "candidate_ready": candidate_ready,
        "candidate": None,
    }

    if candidate_ready:
        sample = pd.read_csv(input_paths["sample_submission"])
        primary_test = pd.read_csv(input_paths["primary_test"])
        assert (primary_test["id"].to_numpy() == sample["id"].to_numpy()).all()
        assert len(tabpfn_test) == len(sample)
        candidate_score = ((1.0 - alpha_prod) * L(primary_test["is_fraud"].to_numpy()) + alpha_prod * L(tabpfn_test))
        candidate = pd.DataFrame({"id": sample["id"], "is_fraud": expit(candidate_score)})
        assert np.isfinite(candidate["is_fraud"]).all()
        path = RESULTS / f"submission_candidate_tabpfn_alpha{alpha_prod:.2f}_oof_{prod_global:.6f}.csv"
        candidate.to_csv(path, index=False, lineterminator="\n")
        report["candidate"] = {
            "path": str(path),
            "rows": len(candidate),
            "sha256": sha256(path),
            "public_lb": "not submitted",
        }

    (RESULTS / "screen.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "primary_auc": primary_global,
        "tabpfn_auc": tabpfn_auc,
        "chosen_alpha": chosen,
        "nested_delta": nested_delta,
        "nested_folds_better": nested_up,
        "nested_passed": nested_passed,
        "production_alpha": alpha_prod,
        "production_global_delta": prod_global_delta,
        "production_foldrank_delta": prod_fr_delta,
        "production_folds_better": prod_up,
        "production_passed": prod_passed,
        "candidate_ready": candidate_ready,
    }, indent=2))


if __name__ == "__main__":
    main()
