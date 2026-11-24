"""Regenerate MANIFEST.json for one or more experiment directories.

For every regular file under the directory (skipping __pycache__ and dot dirs) records
the relative path, size, SHA-256, and a coarse role guessed from the path:

    script  .py/.sh            data  .npy/.npz/.csv/.parquet/.joblib
    result  results/*.json     doc   .md
    other   everything else

Usage:  python scripts/build_manifest.py experiments/<tag> [more tags ...]
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {"__pycache__", ".ipynb_checkpoints"}
CHUNK = 1 << 22


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def role_of(rel: Path) -> str:
    suffix = rel.suffix.lower()
    if suffix in {".py", ".sh"}:
        return "script"
    if suffix in {".npy", ".npz", ".csv", ".parquet", ".joblib", ".pt"}:
        return "data"
    if suffix in {".md", ".txt"}:
        return "doc"
    if suffix in {".json"}:
        return "result" if rel.parts[0] == "results" else "doc"
    return "other"


def build(tag: str, exclude: tuple[str, ...] = ()) -> dict:
    base = (ROOT / tag).resolve()
    if not base.is_dir():
        raise SystemExit(f"not a directory: {base}")
    files = []
    for p in sorted(base.rglob("*")):
        if p.is_dir() or any(part in SKIP_DIRS for part in p.parts):
            continue
        if exclude and any(part in exclude for part in p.relative_to(base).parts):
            continue
        rel = p.relative_to(base)
        if rel.name in {"MANIFEST.json", "manifest.json"} and len(rel.parts) == 1:
            continue  # never hash the manifest into itself
        files.append({"path": rel.as_posix(), "bytes": p.stat().st_size,
                      "sha256": sha256(p), "role": role_of(rel)})
    manifest = {
        "experiment": base.name,
        "files": files,
        "excluded": list(exclude),
        "totals": {
            "files": len(files),
            "bytes": sum(f["bytes"] for f in files),
            "by_role": {r: sum(1 for f in files if f["role"] == r)
                        for r in ("script", "data", "result", "doc", "other")},
        },
    }
    (base / "MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"{base.name}: {len(files)} files, {manifest['totals']['bytes'] / 1048576:.1f} MB")
    return manifest


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        raise SystemExit(__doc__)
    exclude: tuple[str, ...] = ()
    if "--exclude" in args:
        i = args.index("--exclude")
        exclude = tuple(args[i + 1:])
        args = args[:i]
    for t in args:
        build(t, exclude)
