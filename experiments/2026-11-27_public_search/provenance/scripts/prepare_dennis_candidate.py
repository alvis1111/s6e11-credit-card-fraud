from pathlib import Path
import hashlib
import json
import shutil

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "dennis" / "submission.csv"
CANDIDATE = ROOT / "candidates" / "submission_dennis_v54_author_report_0.95748.csv"
SAMPLE = ROOT.parents[2] / "s6e11-credit-card-fraud" / "data" / "sample_submission.csv"
EXPECTED_HASH = "00a6cececb73bced64066c5bb23e185e0ea00d2508b6eb31ed1027aa4fad98e7"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


source_hash = sha256(SOURCE)
assert source_hash == EXPECTED_HASH, (source_hash, EXPECTED_HASH)
submission = pd.read_csv(SOURCE)
sample = pd.read_csv(SAMPLE)
assert list(submission.columns) == ["id", "is_fraud"]
assert len(submission) == 299_984
assert submission["id"].equals(sample["id"])
assert submission["id"].is_unique
assert np.isfinite(submission["is_fraud"].to_numpy()).all()

CANDIDATE.parent.mkdir(parents=True, exist_ok=True)
shutil.copyfile(SOURCE, CANDIDATE)
assert sha256(CANDIDATE) == EXPECTED_HASH

comparisons = {}
for name, relative_path in {
    "rishabh_v18": ROOT / "candidates" / "submission_rishabh_v18_public_0.95740.csv",
    "monya_v10": ROOT / "monya" / "submission.csv",
}.items():
    other = pd.read_csv(relative_path)
    assert other["id"].equals(submission["id"])
    comparisons[name] = {
        "sha256": sha256(relative_path),
        "identical_file": sha256(relative_path) == EXPECTED_HASH,
        "spearman_with_dennis": float(submission["is_fraud"].rank().corr(other["is_fraud"].rank())),
    }

result = {
    "candidate": str(CANDIDATE),
    "source": str(SOURCE),
    "sha256": source_hash,
    "rows": len(submission),
    "columns": list(submission.columns),
    "id_order_matches_sample_submission": True,
    "all_predictions_finite": True,
    "prediction_min": float(submission["is_fraud"].min()),
    "prediction_max": float(submission["is_fraud"].max()),
    "public_score_status": "author_reported_0.95748_not_verified_by_GEM",
    "comparisons": comparisons,
}
(ROOT / "dennis_candidate_validation.json").write_text(
    json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
)
print(json.dumps(result, ensure_ascii=False, indent=2))
