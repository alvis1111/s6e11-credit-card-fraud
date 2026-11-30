"""Record GEM's Kaggle public scores from the supplied submission screenshot."""
from pathlib import Path
import hashlib
import json
import shutil

HERE = Path(__file__).resolve().parent
manifest_path = HERE / "historical_candidates_manifest.json"
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
verified = {
    "v16": (0.95727, "submission_rishabh_v16_public_0.95727.csv"),
    "v17": (0.95726, "submission_rishabh_v17_public_0.95726.csv"),
    "v18": (0.95740, "submission_rishabh_v18_public_0.95740.csv"),
}
for version, (score, filename) in verified.items():
    result = manifest["results"][version]
    source = Path(result["path"])
    target = HERE / "candidates" / filename
    shutil.copyfile(source, target)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    assert digest == result["sha256"]
    result.update({
        "owner_public_lb": score,
        "owner_verified": True,
        "owner_verified_at": "2026-11-27",
        "verification_evidence": "submission_result.png",
        "score_status": f"GEM Kaggle public LB {score:.5f}",
        "verified_path": str(target),
        "verified_sha256": digest,
    })
manifest["previous_owner_public_best"] = 0.95567
manifest["new_owner_public_best"] = 0.95740
manifest["new_best_version"] = "v18"
manifest["public_improvement"] = 0.00173
manifest["private_selection_changed"] = False
manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
(HERE / "verified_scores.json").write_text(json.dumps({
    "v16": 0.95727, "v17": 0.95726, "v18": 0.95740,
    "previous_best": 0.95567, "improvement": 0.00173,
    "evidence": "submission_result.png",
}, indent=2), encoding="utf-8")
print(json.dumps(manifest, indent=2))
