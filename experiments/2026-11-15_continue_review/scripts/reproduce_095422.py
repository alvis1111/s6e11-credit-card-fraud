"""Reproduce Sriram's fixed public 0.95422 blend and verify its published hash."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "experiments" / "2026-11-15_continue_review"
DATA = EXP / "data" / "pinned_095422"
OUT = EXP / "results" / "submission_candidate_sriram_095422_test_only.csv"
EXPECTED = {
    "reference": "d143a60b14b4a8cc1ed963f846f5b0ebe6a28989e92b363d7e7c06595299ac15",
    "new_neural": "9530c26e606d4cf9eede41c011496469275f48837a014c20ffe7d65ea246ce1f",
    "old_neural": "c8ff11aeedb8e7a6268a1617ae14133f2dc7fa347a581f3cceed0ac6d44bfc98",
}
FINAL_SHA256 = "89a8ac8b963b54465c57c0b34b7cbce58ecb8a93d3f19b9ce254eb889cd6f7c2"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rank_logit(v: np.ndarray) -> np.ndarray:
    return logit((rankdata(v, method="average") - 0.5) / len(v))


def main() -> None:
    sample = pd.read_csv(ROOT / "data" / "sample_submission.csv")
    raw = {}
    hashes = {}
    for name, expected in EXPECTED.items():
        path = DATA / f"{name}.csv"
        got = sha256(path)
        assert got == expected, (name, got, expected)
        frame = pd.read_csv(path)
        assert frame["id"].equals(sample["id"])
        values = frame["is_fraud"].to_numpy(np.float64)
        assert len(values) == 299_984 and np.isfinite(values).all()
        assert ((values >= 0) & (values <= 1)).all()
        raw[name] = values
        hashes[name] = got

    z = {name: rank_logit(values) for name, values in raw.items()}
    score = z["reference"] + 0.15 * (z["new_neural"] - z["old_neural"])
    submission = sample[["id"]].assign(is_fraud=(rankdata(score) - 0.5) / len(score))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(OUT, index=False, lineterminator="\n")
    got = sha256(OUT)
    assert got == FINAL_SHA256, (got, FINAL_SHA256)

    current_path = EXP / "results" / "submission_candidate_aman_sat_b4_095390_test_only.csv"
    current = pd.read_csv(current_path)["is_fraud"].to_numpy(np.float64)
    result = {
        "source_notebook": "sriram00777/s6e11-top-10-cpu-blend-eda-lb-0-95422",
        "source_dataset": "sriram00777/s6e11-pinned-inputs-095422",
        "formula": "rank_fraction(L(reference)+0.15*(L(new_neural)-L(old_neural)))",
        "input_sha256": hashes,
        "output_sha256": got,
        "published_output_sha256": FINAL_SHA256,
        "byte_identical": True,
        "author_reported_public_lb": 0.95422,
        "matched_independent_oof": None,
        "validation_limit": "Public-feedback-informed blend; no fully independent CV or private-score claim.",
        "rows": len(submission),
        "ids_match": True,
        "rank_corr_with_aman_095390": float(np.corrcoef(rankdata(score), rankdata(current))[0, 1]),
        "candidate": str(OUT.relative_to(ROOT)).replace("\\", "/"),
        "public_lb_locally_confirmed": None,
    }
    (EXP / "results" / "reproduce_095422.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
