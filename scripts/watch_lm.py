"""Watch the two LM sources that could still add a full five-fold member.

Checks, on every run:
  * goodpjw2008/s6e11-compact-lm-seed7   -- does it have more than fold 0?
  * megayak/s6e11-target-first-lm        -- has the LM prediction file been replaced?
  * goodpjw2008's s6e11 kernels          -- any new part (e.g. a larger GPT-2 run)?

State is compared against reference/lm_watch_snapshot.json. The first run only writes
the snapshot; later runs print what appeared and exit 0 either way, so it is cron-safe.
Nothing is downloaded: only the file listing (name, size, creation time) is compared,
which is enough to know whether a complete five-fold member exists yet.
"""

from __future__ import annotations

import csv
import io
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SNAP = ROOT / "reference" / "lm_watch_snapshot.json"

DATASETS = [
    "goodpjw2008/s6e11-compact-lm-seed7",
    "goodpjw2008/s6e11-target-first-gpt2-seed-2026",
    "megayak/s6e11-target-first-lm",
]


def cli(*args: str) -> str:
    res = subprocess.run(["kaggle", *args], capture_output=True, text=True, timeout=180)
    if res.returncode != 0:
        raise RuntimeError(f"kaggle {' '.join(args)} failed: {res.stderr.strip()[:300]}")
    return res.stdout


def csv_after_header(text: str, header_prefix: str) -> list[dict]:
    """kaggle CLI prints a version warning on stdout before the CSV; skip it."""
    lines = text.splitlines()
    start = next((i for i, ln in enumerate(lines) if ln.startswith(header_prefix)), None)
    if start is None:
        raise RuntimeError(f"no '{header_prefix}' header in kaggle output: {text[:200]!r}")
    return list(csv.DictReader(io.StringIO("\n".join(lines[start:]))))


def dataset_files(ref: str) -> dict[str, dict]:
    rows = csv_after_header(cli("datasets", "files", ref, "--csv"), "name,")
    return {r["name"]: {"size": int(r["size"]), "created": r["creationDate"]} for r in rows}


def s6e11_kernels() -> dict[str, dict]:
    rows = csv_after_header(cli("kernels", "list", "--user", "goodpjw2008", "--csv"), "ref,")
    out = {}
    for r in rows:
        ref = r.get("ref", "")
        if "s6e11" in ref:
            out[ref] = {"title": r.get("title", ""), "lastRun": r.get("lastRunTime", "")}
    return out


def fold_count(files: dict[str, dict]) -> int:
    """How many folds the published files cover: per-fold arrays oof_fN.npy, or a
    single complete array named *5fold*."""
    if any("5fold" in n for n in files):
        return 5
    return len({re.match(r".*oof_f(\d+)\.npy", n).group(1) for n in files if re.match(r".*oof_f(\d+)\.npy", n)})


def dataset_last_updated() -> dict[str, str]:
    """Second, independent signal: the dataset-level lastUpdated from a different endpoint.
    The per-file listing once returned a stale set of files while the dataset really had
    been updated, so one signal alone is not enough."""
    rows = csv_after_header(cli("datasets", "list", "-s", "s6e11", "--csv"), "ref,")
    return {r["ref"]: r["lastUpdated"] for r in rows if r["ref"] in DATASETS}


def main() -> None:
    current = {
        "datasets": {d: dataset_files(d) for d in DATASETS},
        "last_updated": dataset_last_updated(),
        "kernels": s6e11_kernels(),
    }

    if not SNAP.exists():
        SNAP.write_text(json.dumps(current, indent=2), encoding="utf-8")
        print("baseline written to", SNAP.relative_to(ROOT))
        for d in DATASETS:
            print(f"  {d}: {len(current['datasets'][d])} files, folds present = {fold_count(current['datasets'][d])}, "
                  f"lastUpdated {current['last_updated'].get(d, '?')}")
        print(f"  goodpjw2008 s6e11 kernels: {len(current['kernels'])}")
        return 0

    old = json.loads(SNAP.read_text(encoding="utf-8"))
    changes: list[str] = []

    for d, ts in current["last_updated"].items():
        prev = old.get("last_updated", {}).get(d)
        if prev != ts:
            changes.append(f"{d}: lastUpdated {prev} -> {ts}")

    for d in DATASETS:
        o, n = old["datasets"].get(d, {}), current["datasets"][d]
        added = sorted(set(n) - set(o))
        removed = sorted(set(o) - set(n))
        replaced = sorted(k for k in set(o).intersection(n) if o[k] != n[k])
        if added:
            changes.append(f"{d}: NEW files {added}")
        if removed:
            changes.append(f"{d}: removed files {removed}")
        if replaced:
            changes.append(f"{d}: replaced files {replaced}")
        folds = fold_count(n)
        print(f"  {d}: {len(n)} files, folds present = {folds}/5")
        if folds >= 5 and fold_count(o) < 5:
            changes.append(f"{d}: five-fold member is now complete -> run the fixed 10% screen on Part 12")

    o, n = old["kernels"], current["kernels"]
    for ref in sorted(set(n) - set(o)):
        changes.append(f"new kernel: {ref} ({n[ref]['title']})")
    for ref in sorted(set(n).intersection(o)):
        if n[ref] != o[ref]:
            changes.append(f"kernel re-run: {ref} lastRun {o[ref]['lastRun']} -> {n[ref]['lastRun']}")
    print(f"  goodpjw2008 s6e11 kernels: {len(n)} (was {len(o)})")

    if changes:
        print("\nCHANGED")
        for c in changes:
            print("  -", c)
    else:
        print("\nNO CHANGE since", SNAP.relative_to(ROOT), "(compared with the last run's view)")
    # always rewrite: a listing that arrives stale once must not become a permanent baseline
    SNAP.write_text(json.dumps(current, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # network/CLI failure must not look like "no change"
        print("watch failed:", exc, file=sys.stderr)
        raise SystemExit(2)
