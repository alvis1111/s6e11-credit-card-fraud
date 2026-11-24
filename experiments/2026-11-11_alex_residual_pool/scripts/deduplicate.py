"""Compare Alex manifest fingerprints with the Part 12 member list."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = Path(__file__).resolve().parents[1]
manifest = json.loads((EXPERIMENT / "data" / "oof_manifest.json").read_text(encoding="utf-8"))
members = pd.read_csv(ROOT / "experiments" / "2026-11-11_part12_wide_lm" / "data" / "wide_lm_stack_members.csv")
part12_alex = {
    value.split(":", 1)[1]
    for value in members["member"]
    if value.startswith("alexchilton:")
}
present = sorted(key for key in manifest if key in part12_alex)
missing = sorted(key for key in manifest if key not in part12_alex)
legacy = sorted(part12_alex - set(manifest))
result = {
    "alex_manifest_members": len(manifest),
    "part12_alex_members": len(part12_alex),
    "current_manifest_intersection_count": len(present),
    "part12_legacy_alex_not_in_current_manifest": legacy,
    "present_in_part12": present,
    "absent_from_part12": [
        {"key": key, **manifest[key]}
        for key in missing
    ],
}
(EXPERIMENT / "results").mkdir(parents=True, exist_ok=True)
(EXPERIMENT / "results" / "dedup.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result, indent=2))
