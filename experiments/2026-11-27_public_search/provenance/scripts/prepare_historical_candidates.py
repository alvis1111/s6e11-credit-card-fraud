"""Validate and organize Rishabh's exact Kaggle historical outputs."""
from pathlib import Path
import hashlib
import json
import shutil
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[2]
SAMPLE = WORKSPACE / "work" / "2026-11-23_review" / "local" / "data" / "sample_submission.csv"
OUT = HERE / "candidates"
OUT.mkdir(exist_ok=True)
sample = pd.read_csv(SAMPLE)
items = [
    ("v16", HERE / "history" / "rishabh16" / "submission.csv", "8da95ef8227f717c254befa1218d4f734cae90981972bc4cd64454780a4267ca", "submission_rishabh_v16_author_report_0.95727.csv", "Author reports V16 public LB 0.95727; not owner-verified."),
    ("v17", HERE / "history" / "rishabh17" / "submission.csv", "658e2d8ae588ddce8302160d724dd144cc02336c9bdf31fd7d6fc7d43693aa3a", "submission_rishabh_v17_original_output_unverified.csv", "Exact V17 historical output; source target 0.95729+ is not a verified score."),
    ("v18", HERE / "author_output" / "submission.csv", "04c90efb29839b9b87b97563f8246764234aa9064372c2c9d4f51e4211167da8", "submission_rishabh_v18_latest_author_output_unverified.csv", "Latest author output; log claims 0.9574+, not owner-verified."),
]
results = {}
for version, source, expected_hash, filename, note in items:
    actual_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    assert actual_hash == expected_hash, (version, actual_hash)
    frame = pd.read_csv(source)
    assert list(frame.columns) == ["id", "is_fraud"]
    assert len(frame) == len(sample) == 299984
    assert frame.id.is_unique and np.array_equal(frame.id, sample.id)
    assert np.isfinite(frame.is_fraud).all()
    target = OUT / filename
    shutil.copyfile(source, target)
    assert hashlib.sha256(target.read_bytes()).hexdigest() == expected_hash
    results[version] = {
        "path": str(target), "sha256": expected_hash, "rows": len(frame),
        "min": float(frame.is_fraud.min()), "max": float(frame.is_fraud.max()),
        "score_status": note, "matched_oof": False,
    }
manifest = {
    "method": "Exact Kaggle historical output retrieval and local format/hash validation; not a local numerical recomputation.",
    "source": "rishabhbafnaiiitd/s6e11-beginner-to-sota-guide-lb-0-95727",
    "results": results,
}
(HERE / "historical_candidates_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print(json.dumps(manifest, indent=2))
