from pathlib import Path
import hashlib
import json
import shutil

ROOT = Path(__file__).resolve().parent
CANDIDATES = ROOT / "candidates"
SOURCE = CANDIDATES / "submission_dennis_v54_author_report_0.95748.csv"
VERIFIED = CANDIDATES / "submission_dennis_v54_public_0.95748.csv"
EXPECTED_HASH = "00a6cececb73bced64066c5bb23e185e0ea00d2508b6eb31ed1027aa4fad98e7"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


assert sha256(SOURCE) == EXPECTED_HASH
shutil.copyfile(SOURCE, VERIFIED)
assert sha256(VERIFIED) == EXPECTED_HASH

scores_path = ROOT / "verified_scores.json"
scores = json.loads(scores_path.read_text(encoding="utf-8"))
scores.update({
    "dennis_v54": 0.95748,
    "current_best": "dennis_v54",
    "improvement_over_v18": 0.00008,
    "improvement": 0.00181,
    "dennis_evidence": "GEM owner message, 2026-11-27 19:23",
})
scores_path.write_text(json.dumps(scores, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

manifest_path = ROOT / "historical_candidates_manifest.json"
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
manifest["results"]["dennis_v54"] = {
    "path": str(SOURCE),
    "sha256": EXPECTED_HASH,
    "rows": 299984,
    "min": 1.6667555602965492e-06,
    "max": 0.9999983332444397,
    "score_status": "GEM Kaggle public LB 0.95748",
    "matched_oof": False,
    "owner_public_lb": 0.95748,
    "owner_verified": True,
    "owner_verified_at": "2026-11-27",
    "verification_evidence": "GEM owner message, 2026-11-27 19:23",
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
