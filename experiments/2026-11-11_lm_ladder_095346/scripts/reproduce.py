"""Reproduce the public fixed recipe "S6E11 LM Ladder Part 1 | Own LM Step | LB 0.95346".

Source notebook: goodpjw2008/s6e11-lm-ladder-part-1-own-lm-step-lb-0-95346
Recipe (cell 0 / cell 2), all terms in logit-rank space:

    score = S10 + 0.6*(S10 - S9) + 0.12*(megaLM - S9) + 0.06*(LM7 - S9)

This is a FIXED public formula: no weight search, no retraining.
It is test-only in the sense that S10 and S9 publish no OOF, so the final
blend has no matching OOF (AUC=None). Only the ordering of the written file
is meaningful; sigmoid(score) is a monotone transform kept for readability.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import rankdata, spearmanr

EXP_DIR = Path(__file__).resolve().parents[1]
ROOT = EXP_DIR.parents[1]
DATA = EXP_DIR / "data"
RESULTS = EXP_DIR / "results"

EXPECTED_SHA256 = {
    "strike10/submission_095340.csv": "12b525b84f29e32d6511e9d6105f6dc5eac79ae41b10140eed3353ea57afc159",
    "strike9/submission_095330.csv": "f4a7a4f8636c99fabd82945c7d81956c5559c609dcb55cde6d4e03f80b0ea105",
    "lm7/megalm_test_v_nov08.npy": "578c22082533fde3c02d255902ffc196aba34f56213aadc7f43bd39b69c03a4d",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def L(v: np.ndarray) -> np.ndarray:
    """Logit of the public implementation's rank convention: (rank - 0.5) / n."""
    v = np.asarray(v, dtype=np.float64)
    return logit((rankdata(v) - 0.5) / len(v))


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)

    # ---- 1. input integrity -------------------------------------------------
    hashes = {}
    for rel, expected in EXPECTED_SHA256.items():
        got = sha256(DATA / rel)
        assert got == expected, f"hash mismatch for {rel}: {got} != {expected}"
        hashes[rel] = got
    lm7_path = DATA / "lm7" / "lm7_test_f0.npy"
    hashes["lm7/lm7_test_f0.npy"] = sha256(lm7_path)  # no public reference hash

    sample = pd.read_csv(ROOT / "data" / "sample_submission.csv")
    s10 = pd.read_csv(DATA / "strike10" / "submission_095340.csv")
    s9 = pd.read_csv(DATA / "strike9" / "submission_095330.csv")
    assert (s10["id"].values == sample["id"].values).all()
    assert (s9["id"].values == sample["id"].values).all()

    a7 = np.load(lm7_path)                 # (rows, 4 orderings, [loglik False, True])
    mega = np.load(DATA / "lm7" / "megalm_test_v_nov08.npy")
    assert a7.shape[0] == len(sample) and mega.shape == (len(sample),)

    # ---- 2. fixed public formula -------------------------------------------
    A = L(s10["is_fraud"].values)
    F = L(s9["is_fraud"].values)
    LMm = L(mega)
    LM7 = L((a7[..., 1].astype(np.float64) - a7[..., 0].astype(np.float64)).mean(1))

    score = A + 0.6 * (A - F) + 0.12 * (LMm - F) + 0.06 * (LM7 - F)
    pred = expit(score)                    # monotone; ordering is what matters

    # ---- 3. diagnostics ----------------------------------------------------
    curr = pd.read_csv(ROOT / "submission.csv")["is_fraud"].values
    extras = {
        "part12_wide_lm": np.load(ROOT / "experiments" / "2026-11-11_part12_wide_lm" / "data" / "wide_lm_stack_test.npy"),
        "part9_test": np.load(ROOT / "experiments" / "2026-11-11_part9_65_35" / "data" / "part9_test.npy"),
    }
    for name, arr in extras.items():
        assert arr.shape == (len(sample),), name

    members = {"S10": A, "S9": F, "megaLM": LMm, "LM7": LM7, "current_65_35": L(curr)}
    members.update({k: L(v) for k, v in extras.items()})

    corr = pd.DataFrame(
        [[spearmanr(members[a], members[b])[0] for b in members] for a in members],
        index=list(members),
        columns=list(members),
    ).round(6)

    rank_new = rankdata(score)
    rank_cur = rankdata(curr)
    rank_absdiff = np.abs(rank_new - rank_cur)

    metrics = {
        "recipe": "score = S10 + 0.6*(S10-S9) + 0.12*(megaLM-S9) + 0.06*(LM7-S9)  [logit-rank]",
        "source_notebook": "goodpjw2008/s6e11-lm-ladder-part-1-own-lm-step-lb-0-95346",
        "public_lb_reported_by_author": 0.95346,
        "verification": "fixed public formula reproduction, test-only inputs; S10/S9 publish no OOF",
        "oof_auc": None,
        "oof_note": "no matching OOF exists: S10 and S9 are frozen submissions without published OOF; "
                    "LM7 only has fold-0 OOF (139,992 rows), which cannot score the final blend",
        "inputs_sha256": hashes,
        "input_shapes": {
            "lm7_test_f0": list(a7.shape),
            "megalm_test_v_nov08": list(mega.shape),
            "n_rows": int(len(sample)),
        },
        "spearman_matrix": json.loads(corr.to_json()),
        "spearman_vs_current": {
            "S10": float(spearmanr(A, L(curr))[0]),
            "S9": float(spearmanr(F, L(curr))[0]),
            "megaLM": float(spearmanr(LMm, L(curr))[0]),
            "LM7": float(spearmanr(LM7, L(curr))[0]),
            "new_vs_current": float(spearmanr(score, curr)[0]),
        },
        "rank_diff_vs_current": {
            "mean_abs": float(rank_absdiff.mean()),
            "median_abs": float(np.median(rank_absdiff)),
            "max_abs": float(rank_absdiff.max()),
            "frac_moved_gt_1pct_of_n": float((rank_absdiff > 0.01 * len(score)).mean()),
        },
        "member_self_rank_corr": {
            "LM7_vs_megaLM": float(spearmanr(LM7, LMm)[0]),
            "LM7_vs_S10": float(spearmanr(LM7, A)[0]),
            "megaLM_vs_S10": float(spearmanr(LMm, A)[0]),
        },
    }

    # ---- 4. candidate file -------------------------------------------------
    out = pd.DataFrame({"id": sample["id"].values, "is_fraud": pred})
    cand = RESULTS / "submission_candidate_lm_ladder_095346_test_only.csv"
    out.to_csv(cand, index=False, lineterminator="\n")

    # ---- 5. verification ---------------------------------------------------
    chk = pd.read_csv(cand)
    assert list(chk.columns) == ["id", "is_fraud"]
    assert len(chk) == 299_984
    assert (chk["id"].values == sample["id"].values).all()
    assert chk["id"].is_unique
    assert np.isfinite(chk["is_fraud"]).all()
    assert chk["is_fraud"].between(0, 1).all()

    cand_sha = sha256(cand)
    metrics["candidate"] = {
        "path": str(cand.relative_to(ROOT)).replace("\\", "/"),
        "rows": int(len(chk)),
        "sha256": cand_sha,
        "id_matches_sample": True,
        "finite_in_unit_interval": True,
        "min": float(chk["is_fraud"].min()),
        "max": float(chk["is_fraud"].max()),
    }
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (RESULTS / "spearman_matrix.csv").write_text(corr.to_csv(), encoding="utf-8")

    print(json.dumps({k: metrics[k] for k in
                      ["oof_auc", "spearman_vs_current", "rank_diff_vs_current",
                       "member_self_rank_corr", "candidate"]}, indent=2))
    print("\nspearman matrix:\n", corr.to_string())


if __name__ == "__main__":
    main()
