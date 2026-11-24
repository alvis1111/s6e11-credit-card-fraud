"""Reproduce areebbb's public fixed recipe "S6E11 | Three Ladders, Two Steps | LB 0.95347".

Source notebook: areebbb/s6e11-three-ladders-two-steps-lb-0-95347 (v17)
Underlying ladder: goodpjw2008's LM Ladder Part 1 (0.95346), with two extra moves:

    B     = S10 + 0.6*(S10 - S9) + 0.12*(LM_current - S9) + 0.06*(LM7 - S9)
    score = B - 0.05*(MLP - S9) - 0.025*(GB - S9)

All terms in logit-rank space with r = (rankdata(x) - 0.5)/n. The author publishes
the SHA-256 of the resulting submission, so a byte match is a strict reproduction
check that the 0.95346 reproduction alone cannot provide (no output hash given there).

Fixed public formula: no weight search, no retraining. Test-only: S10/S9 publish no
OOF, so the final blend has no matching OOF (AUC=None).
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

AUTHOR_OUT_SHA = "ae59376b63430546477c957f1caf1c39670409d346bdcb2936671a18f5082992"

EXPECTED = {
    "strike10/submission_095340.csv": "12b525b84f29e32d6511e9d6105f6dc5eac79ae41b10140eed3353ea57afc159",
    "strike9/submission_095330.csv": "f4a7a4f8636c99fabd82945c7d81956c5559c609dcb55cde6d4e03f80b0ea105",
    "mega/lm_test.npy": "3168779be644a530c6bdc4c141cae168bfc2feb01ac21090c917cc978a7687d3",
    "lm7/lm7_test_f0.npy": "78af7498ee398b300556a8afc9d661fdfd2b42d8d632e6af9cd412aa3430a369",
    "bank/test_gbn_bag5_w512.npy": "035d6544d7c03108fc42ee296a8660a45825e3b1b19b7cabce1c3f42cac4e7cb",
    "bank/test_gb_bag5.npy": "7d54e5f17e0707d88fec1a2cccb05885978ae6cc2a595c5f4575c7b7d45a9bb8",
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

    A = L(s10["is_fraud"])
    F = L(s9["is_fraud"])
    LM = L(np.load(DATA / "mega" / "lm_test.npy"))
    a7 = np.load(DATA / "lm7" / "lm7_test_f0.npy")
    L7 = L((a7[..., 1].astype(np.float64) - a7[..., 0].astype(np.float64)).mean(1))
    MLP = L(np.load(DATA / "bank" / "test_gbn_bag5_w512.npy"))
    GB = L(np.load(DATA / "bank" / "test_gb_bag5.npy"))
    assert len(A) == len(F) == len(LM) == len(L7) == len(MLP) == len(GB) == len(sample)

    B = A + 0.6 * (A - F) + 0.12 * (LM - F) + 0.06 * (L7 - F)
    score = B - 0.05 * (MLP - F) - 0.025 * (GB - F)

    out = sample[["id"]].copy()
    out["is_fraud"] = rank01(score)

    cand = RESULTS / "submission_candidate_three_ladders_095347_test_only.csv"
    out.to_csv(cand, index=False, lineterminator="\n")
    cand_sha = sha256(cand)

    # same file without the LM7 leg, to see how much the LM step actually moves
    score_no_lm7 = B - 0.06 * (L7 - F) - 0.05 * (MLP - F) - 0.025 * (GB - F)
    # and the 0.95346 formula itself for a like-for-like comparison
    score_46 = A + 0.6 * (A - F) + 0.12 * (L(np.load(DATA / "lm7" / "megalm_test_v_nov08.npy")) - F) + 0.06 * (L7 - F)

    chk = pd.read_csv(cand)
    assert len(chk) == 299_984 and chk["id"].is_unique
    assert chk["id"].equals(sample["id"]) and chk["is_fraud"].between(0, 1).all()

    curr = pd.read_csv(ROOT / "submission.csv")
    metrics = {
        "recipe": "S10 + 0.6(S10-S9) + 0.12(LM_current-S9) + 0.06(LM7-S9) - 0.05(MLP-S9) - 0.025(GB-S9) [logit-rank]",
        "source_notebook": "areebbb/s6e11-three-ladders-two-steps-lb-0-95347",
        "public_lb_reported_by_author": 0.95347,
        "oof_auc": None,
        "oof_note": "S10/S9 are frozen submissions without published OOF; the final blend has no matching OOF",
        "verification": "author publishes the submission SHA-256; reproduction checked against it",
        "inputs_sha256": hashes,
        "candidate": {
            "path": str(cand.relative_to(ROOT)).replace("\\", "/"),
            "rows": int(len(chk)),
            "sha256": cand_sha,
            "author_sha256": AUTHOR_OUT_SHA,
            "byte_identical_to_author": cand_sha == AUTHOR_OUT_SHA,
        },
        "spearman_vs_current": float(spearmanr(score, curr["is_fraud"])[0]),
        "spearman_vs_095346_recipe": float(spearmanr(score, score_46)[0]),
        "spearman_vs_same_recipe_without_lm7_leg": float(spearmanr(score, score_no_lm7)[0]),
    }
    (RESULTS / "metrics_095347.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
