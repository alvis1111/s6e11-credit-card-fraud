"""Full project audit: manifests, hashes, index, duplicates, stray files (2026-11-18).

Reads every file listed in every MANIFEST.json and re-hashes it, reports entries that no
longer match, files on disk that no manifest covers, duplicate submission files, and whether
the index row count matches the directory count.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHUNK = 1 << 22


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while c := f.read(CHUNK):
            h.update(c)
    return h.hexdigest()


def main() -> None:
    problems, checked, bytes_checked = [], 0, 0
    dirs = sorted(d for d in (ROOT / "experiments").iterdir() if d.is_dir())
    ex_path = ROOT / "experiments" / "EXCLUSIONS.json"
    exclusions = json.loads(ex_path.read_text(encoding="utf-8")) if ex_path.exists() else {}
    excluded = 0
    manifested = 0
    for d in dirs:
        mp = d / "MANIFEST.json"
        if not mp.exists():
            problems.append(f"no MANIFEST: {d.name}")
            continue
        manifested += 1
        data = json.loads(mp.read_text(encoding="utf-8"))
        listed = set()
        for f in data["files"]:
            p = d / f["path"]
            listed.add(p.resolve())
            if not p.exists():
                problems.append(f"missing file: {d.name}/{f['path']}")
                continue
            got = sha(p)
            checked += 1
            bytes_checked += p.stat().st_size
            if got != f["sha256"]:
                problems.append(f"hash mismatch: {d.name}/{f['path']}")
        skip = exclusions.get(d.name, [])
        for p in d.rglob("*"):
            if p.is_dir() or "__pycache__" in p.parts:
                continue
            if p.name in {"MANIFEST.json", "manifest.json"} and p.parent == d:
                continue
            rel = p.relative_to(d).as_posix()
            if any(rel == s.rstrip("/") or rel.startswith(s.rstrip("/") + "/") for s in skip):
                excluded += 1
                continue
            if p.resolve() not in listed:
                problems.append(f"unlisted file: {d.name}/{rel}")

    # final_selection manifest
    fs = json.loads((ROOT / "final_selection" / "manifest.json").read_text(encoding="utf-8"))
    for f in fs["files"]:
        p = ROOT / f["path"]
        if not p.exists():
            problems.append(f"missing final_selection file: {f['path']}")
            continue
        checked += 1
        bytes_checked += p.stat().st_size
        if sha(p) != f["sha256"]:
            problems.append(f"final_selection hash mismatch: {f['path']}")
    for r in fs.get("retired", []):
        p = ROOT / r["path"]
        if not p.exists():
            problems.append(f"missing retired file: {r['path']}")
        elif sha(p) != r["sha256"]:
            problems.append(f"retired hash mismatch: {r['path']}")

    # duplicate submission files
    by_hash = defaultdict(list)
    for p in sorted((ROOT / "submissions").glob("*.csv")):
        by_hash[sha(p)].append(p.name)
        checked += 1
        bytes_checked += p.stat().st_size
    dups = {h: names for h, names in by_hash.items() if len(names) > 1}

    # index rows
    idx = (ROOT / "experiments" / "INDEX.md").read_text(encoding="utf-8")
    rows = [ln for ln in idx.splitlines() if ln.strip().startswith("| [")]

    print(f"experiment dirs: {len(dirs)}, manifested: {manifested}")
    print(f"files re-hashed: {checked}, bytes: {bytes_checked/2**30:.2f} GB")
    print(f"index rows: {len(rows)}")
    print(f"duplicate submission groups: {len(dups)}")
    for h, names in list(dups.items())[:5]:
        print("   dup:", names[:3])
    print(f"problems: {len(problems)}")
    for p in problems[:40]:
        print("  -", p)
    stamp = __import__("datetime").date.today().isoformat()
    (ROOT / "experiments" / f"AUDIT_{stamp}.json").write_text(json.dumps({
        "dirs": len(dirs), "manifested": manifested, "files_checked": checked,
        "bytes_checked": bytes_checked, "index_rows": len(rows),
        "duplicate_groups": {h: v for h, v in dups.items()}, "excluded_files": excluded,
        "problems": problems}, indent=2), encoding="utf-8")
    raise SystemExit(1 if problems else 0)


if __name__ == "__main__":
    main()
