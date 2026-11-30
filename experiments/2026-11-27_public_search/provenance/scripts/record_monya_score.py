from pathlib import Path
import hashlib
import json
import shutil

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "monya" / "submission.csv"
VERIFIED = ROOT / "candidates" / "submission_monya_v10_public_0.95748.csv"
SAMPLE = ROOT.parents[2] / "s6e11-credit-card-fraud" / "data" / "sample_submission.csv"
EXPECTED_HASH = "9500a2e69ca981652bdbc5a257e18410ca72b5a9084e2a2dbab303b4332a6b5e"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


assert sha256(SOURCE) == EXPECTED_HASH
submission = pd.read_csv(SOURCE)
sample = pd.read_csv(SAMPLE)
assert list(submission.columns) == ["id", "is_fraud"]
assert len(submission) == 299_984
assert submission["id"].equals(sample["id"])
assert np.isfinite(submission["is_fraud"].to_numpy()).all()
shutil.copyfile(SOURCE, VERIFIED)
assert sha256(VERIFIED) == EXPECTED_HASH

scores_path = ROOT / "verified_scores.json"
scores = json.loads(scores_path.read_text(encoding="utf-8"))
scores.update({
    "monya_v10": 0.95748,
    "monya_evidence": "GEM owner message, 2026-11-27 19:30",
    "current_best": "dennis_v54",
    "current_best_score": 0.95748,
})
scores_path.write_text(json.dumps(scores, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

manifest_path = ROOT / "historical_candidates_manifest.json"
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
manifest["results"]["monya_v10"] = {
    "path": str(SOURCE),
    "sha256": EXPECTED_HASH,
    "rows": 299984,
    "min": float(submission["is_fraud"].min()),
    "max": float(submission["is_fraud"].max()),
    "score_status": "GEM Kaggle public LB 0.95748",
    "matched_oof": False,
    "owner_public_lb": 0.95748,
    "owner_verified": True,
    "owner_verified_at": "2026-11-27",
    "verification_evidence": "GEM owner message, 2026-11-27 19:30",
    "verified_path": str(VERIFIED),
    "verified_sha256": EXPECTED_HASH,
}
manifest.update({
    "new_owner_public_best": 0.95748,
    "new_best_version": "dennis_v54",
    "public_improvement": 0.00181,
    "private_selection_changed": False,
})
manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(str(VERIFIED))
print(EXPECTED_HASH)
