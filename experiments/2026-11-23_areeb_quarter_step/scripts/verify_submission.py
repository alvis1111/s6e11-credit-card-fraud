"""Read-only verification of Areeb quarter-step source, archive and final pick."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
NAME = "submission_candidate_areeb_v43_quarter_step_author_public_0.95567.csv"
SOURCE = EXP / "data" / "submission.csv"
ARCHIVE = ROOT / "submissions" / NAME
FINAL = ROOT / "final_selection" / "submission_public_0.95567.csv"
SAMPLE = ROOT / "data" / "sample_submission.csv"
RESULT = EXP / "results" / "verification.json"
EXPECTED_SHA = "60ec5bd11eca0445c3b0b222a2715d3ffeee9594968cbce56061db16d87f5c62"
PRIMARY_SHA = "93f1873b029ec73b3fc1f9b2c9810c4aa96c9ef22f5a962d9798588de0b06f8d"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    paths = {"source": SOURCE, "archive": ARCHIVE, "final": FINAL}
    hashes = {name: sha256(path) for name, path in paths.items()}
    assert set(hashes.values()) == {EXPECTED_SHA}, hashes
    assert sha256(ROOT / "submission.csv") == PRIMARY_SHA

    candidate = pd.read_csv(FINAL)
    sample = pd.read_csv(SAMPLE)
    assert list(candidate.columns) == ["id", "is_fraud"]
    assert len(candidate) == len(sample) == 299984
    assert candidate["id"].is_unique
    assert candidate["id"].equals(sample["id"])
    probabilities = candidate["is_fraud"].to_numpy(np.float64)
    assert np.isfinite(probabilities).all()
    assert ((probabilities > 0.0) & (probabilities < 1.0)).all()

    report = {
        "source_kernel": "areebbb/s6e11-which-signals-rank-fraud-lb-0-95567",
        "recipe": "V43 + 0.25 * (V43 - V42) in logit-rank space outside protected zones",
        "author_reported_public_auc": 0.95567,
        "user_measured_public_auc": 0.95567,
        "submitted_ref": 58780904,
        "submitted_at_utc": "2026-11-23 13:46:05.063000",
        "submission_status": "SubmissionStatus.COMPLETE",
        "private_auc": None,
        "matched_oof_available": False,
        "intended_use": "public_backup; primary_private_pick remains 58705235",
        "rows": len(candidate),
        "columns": list(candidate.columns),
        "id_exact_match_sample": True,
        "id_unique": True,
        "probability_min": float(probabilities.min()),
        "probability_max": float(probabilities.max()),
        "expected_author_sha256": EXPECTED_SHA,
        "verified_sha256_by_copy": hashes,
        "primary_root_sha256_unchanged": PRIMARY_SHA,
        "current_public_gain_over_095555": 0.00012,
        "recommended_final_selection": [58705235, 58780904],
        "selection_status": "recommended; UI selection still needs user confirmation",
    }
    RESULT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
