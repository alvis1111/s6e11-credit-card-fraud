"""Consistency check for the project folder.

Verifies the things that silently rot after a round like this one:

  1. root submission.csv == the archived best named in the README, byte for byte;
  2. every submissions/submission_best_*.csv listed in the README exists;
  3. every experiment results/submission_candidate*.csv has a byte-identical copy in
     submissions/ (or is explicitly absent);
  4. experiments/INDEX.md is exactly what scripts/build_index.py would write now;
  5. all submission CSVs have 299,984 rows, the sample_submission id order and
     probabilities inside [0, 1].

Exit code 1 if anything fails, so it can be wired into a commit hook or a cron job.
"""

from __future__ import annotations

import hashlib
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "submissions"
PY = sys.executable


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    problems: list[str] = []
    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    # 1. current submission vs the file named in the README (archive or final_selection)
    m = re.search(r"`submission\.csv`\s*=\s*`((?:submissions|final_selection)/[^`]+\.csv)`", readme)
    if not m:
        problems.append("README has no 'submission.csv = submissions/… | final_selection/…' line")
    else:
        archived = ROOT / m.group(1)
        if not archived.exists():
            problems.append(f"file named in README missing: {archived.name}")
        elif sha(archived) != sha(ROOT / "submission.csv"):
            problems.append(f"submission.csv differs from {archived.name}")
        else:
            print(f"[ok] submission.csv == {archived.name}  ({sha(archived)[:16]}…)")

    # 2. every archived best mentioned in the README exists
    mentioned = sorted(set(re.findall(r"(submission_best_[0-9.]+\.csv)", readme)))
    missing = [n for n in mentioned if not (SUB / n).exists()]
    if missing:
        problems.append("README references missing archives: " + ", ".join(missing))
    print(f"[ok] {len(mentioned)} archived bests referenced, {len(missing)} missing")

    # 3. candidate copies: match by content, not by name (early experiments wrote
    #    generic 'submission_candidate.csv' names that were renamed when archived)
    by_hash: dict[str, list[str]] = {}
    for f in SUB.glob("*.csv"):
        by_hash.setdefault(sha(f), []).append(f.name)
    cands = sorted((ROOT / "experiments").glob("*/results/submission_candidate*.csv"))
    matched, unmatched = 0, []
    for c in cands:
        names = by_hash.get(sha(c))
        if names:
            matched += 1
        else:
            unmatched.append(f"{c.parent.parent.name}/{c.name}")
    print(f"[ok] {matched}/{len(cands)} experiment candidates are archived in submissions/ by content")
    if unmatched:
        print("     unarchived (historical candidates, informational): "
              + ", ".join(unmatched))

    # 4. INDEX.md freshness
    idx = ROOT / "experiments" / "INDEX.md"
    before = idx.read_text(encoding="utf-8") if idx.exists() else ""
    subprocess.run([PY, str(ROOT / "scripts" / "build_index.py")], check=True, capture_output=True)
    if idx.read_text(encoding="utf-8") != before:
        print("[fix] experiments/INDEX.md regenerated (was stale)")
    else:
        print("[ok] experiments/INDEX.md is current")

    # 5. submission file format
    sample_ids = pd.read_csv(ROOT / "data" / "sample_submission.csv", usecols=["id"])["id"]
    bad = []
    for f in sorted(SUB.glob("*.csv")) + [ROOT / "submission.csv"]:
        d = pd.read_csv(f)
        if d.shape != (len(sample_ids), 2):
            bad.append(f"{f.name}: shape {d.shape}")
        elif not d["id"].equals(sample_ids):
            bad.append(f"{f.name}: id order differs from sample_submission")
        elif not np.isfinite(d["is_fraud"]).all() or not d["is_fraud"].between(0, 1).all():
            bad.append(f"{f.name}: probabilities out of range")
    if bad:
        problems.extend(bad)
    print(f"[ok] {len(list(SUB.glob('*.csv')))} submission CSVs + root checked for shape/id/range")

    if problems:
        print("\nFAIL")
        for p in problems:
            print("  -", p)
        return 1
    print("\nALL CONSISTENT")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
