"""Fixed-recipe variant C: the 0.95346 ladder with its one OOF-supported upgrade.

Starting point is goodpjw2008's fixed 0.95346 formula. The only change is the
megaLM leg, replaced by the equal-weight rank-logit average of the *current*
megayak LM and GLM-boost bag10, the change samanyu1808 proposes and backs with
5-fold OOF:

    OOF (seed-42 folds), recomputed locally in oof_diagnostics.py:
        megayak LM 0.950428 -> 0.5*(LM + gb_bag10) 0.951853, +0.001425, 5/5 folds.

    score = S10 + 0.6*(S10 - S9) + 0.12*(0.5*(LM_current + GB10) - S9) + 0.06*(LM7 - S9)

Ladder coefficients are kept exactly as published; no weight search. Test-only:
S10/S9 publish no OOF, so the blend itself has no matching OOF (AUC=None). The
OOF evidence covers the LM component, not the full S10/S9 ladder.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata, spearmanr

EXP_DIR = Path(__file__).resolve().parents[1]
ROOT = EXP_DIR.parents[1]
DATA = EXP_DIR / "data"
RESULTS = EXP_DIR / "results"

EXPECTED = {
    "strike10/submission_095340.csv": "12b525b84f29e32d6511e9d6105f6dc5eac79ae41b10140eed3353ea57afc159",
    "strike9/submission_095330.csv": "f4a7a4f8636c99fabd82945c7d81956c5559c609dcb55cde6d4e03f80b0ea105",
    "mega/lm_test.npy": "3168779be644a530c6bdc4c141cae168bfc2feb01ac21090c917cc978a7687d3",
    "bank/test_gb_bag10.npy": "37e563bd18c9c996e205e943ca46b6d38aa7f12082e63677d266842436d8bd4f",
    "lm7/lm7_test_f0.npy": "78af7498ee398b300556a8afc9d661fdfd2b42d8d632e6af9cd412aa3430a369",
    "lm7/megalm_test_v_nov08.npy": "578c22082533fde3c02d255902ffc196aba34f56213aadc7f43bd39b69c03a4d",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def L(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).ravel()
    return logit((rankdata(v) - 0.5) / len(v))


def rank01(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).ravel()
    return (rankdata(v) - 0.5) / len(v)


def topk_overlap(a: np.ndarray, b: np.ndarray, k: int) -> float:
    ta = set(np.argsort(-a)[:k].tolist())
    tb = set(np.argsort(-b)[:k].tolist())
    return len(ta & tb) / k


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for rel, expected in EXPECTED.items():
        got = sha256(DATA / rel)
        assert got == expected, f"hash mismatch {rel}: {got} != {expected}"
        hashes[rel] = got

    sample = pd.read_csv(ROOT / "data" / "sample_submission.csv")
    s10 = pd.read_csv(DATA / "strike10" / "submission_095340.csv")
    s9 = pd.read_csv(DATA / "strike9" / "submission_095330.csv")
    assert s10["id"].equals(sample["id"]) and s9["id"].equals(sample["id"])

    A, F = L(s10["is_fraud"]), L(s9["is_fraud"])
    LM = L(np.load(DATA / "mega" / "lm_test.npy"))
    GB10 = L(np.load(DATA / "bank" / "test_gb_bag10.npy"))
    a7 = np.load(DATA / "lm7" / "lm7_test_f0.npy")
    L7 = L((a7[..., 1].astype(np.float64) - a7[..., 0].astype(np.float64)).mean(1))
    LM_old = L(np.load(DATA / "lm7" / "megalm_test_v_nov08.npy"))

    lm_leg = 0.5 * (LM + GB10)
    score = A + 0.6 * (A - F) + 0.12 * (lm_leg - F) + 0.06 * (L7 - F)

    out = sample[["id"]].copy()
    out["is_fraud"] = rank01(score)
    cand = RESULTS / "submission_candidate_lm_ladder_gb10_095346_basis_test_only.csv"
    out.to_csv(cand, index=False, lineterminator="\n")
    cand_sha = sha256(cand)

    # references for diagnostics (not written)
    score_46 = A + 0.6 * (A - F) + 0.12 * (LM_old - F) + 0.06 * (L7 - F)
    score_47 = (A + 0.6 * (A - F) + 0.12 * (LM - F) + 0.06 * (L7 - F)
                - 0.05 * (L(np.load(DATA / "bank" / "test_gbn_bag5_w512.npy")) - F)
                - 0.025 * (L(np.load(DATA / "bank" / "test_gb_bag5.npy")) - F))
    # variant without the LM7 leg, to isolate how much that leg moves the file
    score_no7 = A + 0.6 * (A - F) + 0.12 * (lm_leg - F)
    curr = pd.read_csv(ROOT / "submission.csv")["is_fraud"].values
    base46 = pd.read_csv(RESULTS / "submission_candidate_lm_ladder_095346_test_only.csv")["is_fraud"].values
    cand47 = pd.read_csv(RESULTS / "submission_candidate_three_ladders_095347_test_only.csv")["is_fraud"].values

    chk = pd.read_csv(cand)
    assert len(chk) == 299_984 and chk["id"].is_unique and chk["id"].equals(sample["id"])
    assert chk["is_fraud"].between(0, 1).all() and np.isfinite(chk["is_fraud"]).all()

    refs = {"current_0.95300": curr, "recipe_0.95346": base46, "recipe_0.95347": cand47,
            "same_recipe_without_lm7_leg": score_no7}
    metrics = {
        "recipe": "S10 + 0.6(S10-S9) + 0.12*(0.5*(LM_current+GB10) - S9) + 0.06(LM7-S9) [logit-rank]",
        "basis": "goodpjw2008 fixed 0.95346 ladder; only the LM leg is upgraded, coefficients unchanged",
        "oof_auc": None,
        "oof_note": "full blend has no OOF (S10/S9 publish none). OOF evidence covers only the LM component: "
                    "megayak LM 0.950428 -> 0.5*(LM+gb_bag10) 0.951853, +0.001425, 5/5 folds (component_megaLM_plus_gb10)",
        "inputs_sha256": hashes,
        "candidate": {
            "path": str(cand.relative_to(ROOT)).replace("\\", "/"),
            "rows": int(len(chk)),
            "sha256": cand_sha,
            "finite_in_unit_interval": True,
            "min": float(chk["is_fraud"].min()),
            "max": float(chk["is_fraud"].max()),
        },
        "spearman_vs": {k: float(spearmanr(chk["is_fraud"], v)[0]) for k, v in refs.items()},
        "topk_overlap_vs_current": {str(k): topk_overlap(chk["is_fraud"].values, curr, k)
                                    for k in (500, 2000, 10000, 50000)},
        "topk_overlap_vs_095347": {str(k): topk_overlap(chk["is_fraud"].values, cand47, k)
                                   for k in (500, 2000, 10000, 50000)},
    }
    (RESULTS / "metrics_variant_gb10.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
