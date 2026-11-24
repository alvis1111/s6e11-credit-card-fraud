"""Verify every experiments/*/MANIFEST.json against the files on disk (tidy audit)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()


def main() -> int:
    dirs = sorted(d for d in (ROOT / "experiments").iterdir() if d.is_dir())
    total_files = total_bad = 0
    problems = []
    for d in dirs:
        mpath = d / "MANIFEST.json"
        if not mpath.exists():
            problems.append(f"{d.name}: no MANIFEST")
            continue
        m = json.loads(mpath.read_text(encoding="utf-8"))
        bad = 0
        for f in m.get("files", []):
            total_files += 1
            p = d / f["path"]
            if not p.exists() or sha(p) != f["sha256"]:
                bad += 1
                problems.append(f"{d.name}/{f['path']}")
        total_bad += bad
    print(json.dumps({"dirs": len(dirs), "files": total_files, "mismatches": total_bad,
                      "problems": problems[:40]}, indent=2, ensure_ascii=False))
    return 0 if total_bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
